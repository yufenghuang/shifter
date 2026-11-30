// SPDX-License-Identifier: Apache-2.0
// CUTLASS handles the packed S4 mainloop. The SHI fold stays in this CTA.
namespace compact_mainloop {

template<int M,int N,int K,int WM,int WN,int Stages>
using Mainloop = typename cutlass::gemm::device::Gemm<
    cutlass::int4b_t,cutlass::layout::RowMajor,cutlass::int4b_t,cutlass::layout::ColumnMajor,
    int,cutlass::layout::RowMajor,int,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<M,N,K>,cutlass::gemm::GemmShape<WM,WN,K>,cutlass::gemm::GemmShape<16,8,64>,
    cutlass::epilogue::thread::LinearCombination<int,4,int,int,cutlass::epilogue::thread::ScaleType::Nothing>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>,Stages,32,32,false,
    cutlass::arch::OpMultiplyAddSaturate>::GemmKernel::Mma;

template<class Baseline, int C, int TileColumns, bool Correction, bool Async, bool G4, bool RetainG4>
struct CompactIterator {
    using ThreadMap = typename Baseline::ThreadMap;
    using AccessType = typename Baseline::AccessType;
    using Element = typename Baseline::Element;
    static constexpr int kAccessesPerVector = Baseline::kAccessesPerVector;
    static_assert(kAccessesPerVector == 1 && AccessType::kElements == 32);
    const unsigned char* packed;
    int row, column, width, iteration = 0;
    bool masked = false;

    __device__ CompactIterator(const unsigned char* packed_, int base_row, int width_, int thread)
        : packed(packed_), width(width_) {
        const auto offset = ThreadMap::initial_offset(thread);
        row = base_row + offset.strided();
        column = offset.contiguous();
    }
    __device__ void set_iteration_index(int value) { iteration = value; }
    __device__ void clear_mask(bool enable = true) { masked |= enable; }
    __device__ void operator++() { ++iteration; }
    __device__ void add_tile_offset(cutlass::MatrixCoord tile) { column += tile.row() * TileColumns; }
    __device__ void load_compact(AccessType* destination) const {
        const auto r = row + iteration / ThreadMap::Iterations::kContiguous * ThreadMap::Delta::kStrided;
        const auto c = column + iteration % ThreadMap::Iterations::kContiguous * ThreadMap::Delta::kContiguous;
        if constexpr (Async) {
            auto* slot = reinterpret_cast<unsigned char*>(destination);
            const int block = c / 32;
            const auto* panel = packed + size_t(r / 128) * (128 * C * 5 / 16);
            if constexpr (Correction) {
                const auto* state = panel + 128 * C / 4 + (block * 128 + r % 128) * 16;
                common::cp_async_zfill<16,Cache::ca>(slot, state, !masked && c < width ? 16 : 0);
            } else {
                const int index = block / 8 * 128 + r % 128;
                const auto* q = panel + index * 64 + block % 8 * 8;
                const auto* state = panel + 128 * C / 4 + index * 16 + (block % 8 & ~1) * 2;
                const bool valid = !masked && c < width;
                if constexpr (RetainG4) {
                    static_assert(G4);
                    const auto policy = common::l2_retained_policy();
                    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                        :: "r"(common::smem_addr(slot)), "l"(q), "r"(valid ? 8 : 0), "l"(policy));
                    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2, %3;"
                        :: "r"(common::smem_addr(slot + 8)), "l"(state), "r"(valid ? 4 : 0), "l"(policy));
                } else {
                    common::cp_async_zfill<8,Cache::ca>(slot, q, valid ? 8 : 0);
                    common::cp_async_zfill<4,Cache::ca>(slot + 8, state, valid ? 4 : 0);
                }
            }
            return;
        }
        uint4 codes{};
        if (!masked && c < width) {
            if constexpr (G4) codes = compact_products::load_interleaved_g4<C>(packed,r,c/32);
            else if constexpr (Correction) codes = compact_products::load_interleaved_correction<C>(packed,r,c/32);
            else codes = compact_products::load_interleaved_main<C>(packed,r,c/32);
        }
        *reinterpret_cast<uint4*>(destination) = codes;
    }
    __device__ void unpack_async(AccessType* destination, int i) const requires(Async) {
        auto* slot = reinterpret_cast<unsigned*>(destination);
        if constexpr (Correction) {
            const auto states = *reinterpret_cast<const uint4*>(slot);
            *reinterpret_cast<uint4*>(slot) = make_uint4(
                compact_products::interleaved_correction8(states.x), compact_products::interleaved_correction8(states.y),
                compact_products::interleaved_correction8(states.z), compact_products::interleaved_correction8(states.w));
        } else {
            const auto q = *reinterpret_cast<const uint2*>(slot);
            const int vector = (column + i % ThreadMap::Iterations::kContiguous * ThreadMap::Delta::kContiguous) / 32;
            const unsigned state = slot[2] >> (16 * (vector & 1));
            if constexpr (G4) {
                *reinterpret_cast<uint4*>(slot) = compact_products::unpack_interleaved_g4(q, state);
                return;
            }
            *reinterpret_cast<uint4*>(slot) = make_uint4(
                compact_products::interleaved_main8(q.x, state), compact_products::interleaved_main8(q.x>>2, state>>4),
                compact_products::interleaved_main8(q.y, state>>8), compact_products::interleaved_main8(q.y>>2, state>>12));
        }
    }

};

template<class Baseline, int C, bool Correction, bool Async, bool G4 = false, bool RetainG4 = false>
using MainloopCompact = cutlass::gemm::threadblock::MmaMultistage<
    typename Baseline::Shape, typename Baseline::IteratorA, typename Baseline::SmemIteratorA,
    Baseline::kCacheOpA, CompactIterator<typename Baseline::IteratorB, C, Baseline::Shape::kK, Correction, Async, G4, RetainG4>,
    typename Baseline::SmemIteratorB, Baseline::kCacheOpB, typename Baseline::ElementC,
    typename Baseline::LayoutC, typename Baseline::Policy, Baseline::kStages,
    cutlass::gemm::SharedMemoryClearOption::kZfill>;

template<class Mma>
__device__ __forceinline__ void multiply(
        typename Mma::FragmentC& dot, unsigned char* shared, const unsigned char* a,
        const unsigned char* w, int a_stride, int row, int token, int width, int tokens) {
    typename Mma::IteratorA::Params pa{cutlass::layout::RowMajor(a_stride)};
    typename Mma::IteratorA a_iter(pa, reinterpret_cast<cutlass::int4b_t*>(const_cast<unsigned char*>(a)), {tokens,width},
                                    threadIdx.x,{token,0},nullptr);
    typename Mma::IteratorB b_iter(w,row,width,threadIdx.x);
    auto& storage = *reinterpret_cast<typename Mma::SharedStorage*>(shared);
    Mma mma(storage,threadIdx.x,cutlass::canonical_warp_idx_sync(),threadIdx.x % 32);
    dot.clear();
    mma((width + Mma::Shape::kK - 1) / Mma::Shape::kK, dot, a_iter, b_iter, dot);
}

template<int C,int Terms,int M,int N,int WM,int WN,int K,int Stages,int CK,int CS,int Group,bool RegisterFold,int Mode,int Async=0>
struct ProblemSchedule {
    using Main = MainloopCompact<Mainloop<M,N,K,WM,WN,Stages>,C,false,(Async & 1) != 0,Terms == 1>;
    using Correction = MainloopCompact<Mainloop<M,N,CK,WM,WN,CS>,C,true,(Async & 2) != 0>;
    static constexpr int threads=(M/WM)*(N/WN)*32;
    static constexpr int alignment=128;
    static constexpr int scratch_offset=(sizeof(typename Correction::SharedStorage)+alignment-1)/alignment*alignment;
    static constexpr int corrections_bytes=scratch_offset+(RegisterFold ? 0 : M*N*4);
    static constexpr int main_bytes = sizeof(typename Main::SharedStorage);
    static constexpr int shared_bytes = Terms == 1 || main_bytes > corrections_bytes ? main_bytes : corrections_bytes;
};

template<int Mode>
__device__ __forceinline__ void store(const ProductProblem& p, int t, int n, float v0, float v1) {
    const int channel = p.begin + n;
    const auto offset = size_t(t) * p.stride;
    if constexpr (Mode == 2) {
        auto* gate = p.pair + offset + channel;
        gate[0] = v0 / (1.f + expf(-v0));
        gate[1] = v1 / (1.f + expf(-v1));
    } else if constexpr (Mode == 3) {
        const int branch_column = channel - p.stride / 2;
        const auto* gate = p.pair + offset + branch_column;
        auto* output = reinterpret_cast<__nv_bfloat162*>(
            p.output + size_t(t) * (p.stride / 2) + branch_column);
        *output = __floats2bfloat162_rn(v0 * gate[0], v1 * gate[1]);
    } else {
        const size_t dest = size_t(t)*p.stride+channel;
        auto* output = reinterpret_cast<__nv_bfloat162*>(p.output+dest);
        static_assert(Mode == 0 || Mode == 1);
        if constexpr (Mode == 1) {
            const auto residual = __bfloat1622float2(*output);
            v0 = __fadd_rn(v0, residual.x);
            v1 = __fadd_rn(v1, residual.y);
        }
        *output = __floats2bfloat162_rn(v0,v1);
    }
}

template<int C,int Terms,int M,int N,int WM,int WN,int K,int Stages,int CK,int CS,int Group,bool RegisterFold,int Mode,int Async=0>
__global__ __launch_bounds__((M/WM)*(N/WN)*32)
void product(ProductProblem p, const bf* sc) {
    using S = ProblemSchedule<C,Terms,M,N,WM,WN,K,Stages,CK,CS,Group,RegisterFold,Mode,Async>;
    extern __shared__ __align__(128) unsigned char shared[];
    const int row = blockIdx.x / Group * N;
    const int token = (blockIdx.y * Group + blockIdx.x % Group) * M;
    if (token >= p.tokens) return;
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    const int warp_m=warp%(M/WM)*WM, warp_n=warp/(M/WM)*WN;
    const int c_stride=(Terms-1)*p.correction_columns, a_stride=C+c_stride;
    const int elements=WM*WN/32;
    float folded_regs[RegisterFold ? elements : 1];
    auto* folded=reinterpret_cast<float*>(shared+S::scratch_offset);
    const auto retained = [&](int i) -> float& {
        if constexpr (RegisterFold) return folded_regs[i];
        else return folded[i*S::threads+threadIdx.x];
    };
    const auto for_fragment = [&](auto operation) {
        #pragma unroll
        for (int ni=0;ni<WN/8;++ni) {
            #pragma unroll
            for (int mi=0;mi<WM/16;++mi) {
                #pragma unroll
                for (int c=0;c<4;c+=2) {
                    const int t=token+warp_m+mi*16+lane/4+(c/2)*8;
                    const int n=row+warp_n+ni*8+2*(lane%4)+c%2;
                    const int index=(ni*(WM/16)+mi)*4+c;
                    operation(index,t,n);
                }
            }
        }
    };
    {
        typename S::Main::FragmentC dot;
        multiply<typename S::Main>(dot, shared, p.a, p.w, a_stride, row, token, C, p.tokens);
        for_fragment([&](int j,int t,int n) {
            const float ratio=p.sa[t];
            if constexpr (Terms == 1) {
                const auto weights = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                    sc + size_t(n / 128) * (128 + C) + n % 128));
                store<Mode>(p, t, n, __fmul_rn(float(dot[j]), ratio * weights.x),
                            __fmul_rn(float(dot[j+1]), ratio * weights.y));
            } else {
                retained(j)=__fmul_rn(float(dot[j]),ratio);
                retained(j+1)=__fmul_rn(float(dot[j+1]),ratio);
            }
        });
    }
    static_assert(Terms == 1 || Terms == 2);
    #pragma unroll
    for (int term=1;term<Terms;++term) {
        const int corr=(term-1)*p.correction_columns/2;
        typename S::Correction::FragmentC dot;
        multiply<typename S::Correction>(dot, shared, p.a+C/2+corr, p.w, a_stride,row,token,C/8,p.tokens);
        for_fragment([&](int j,int t,int n) {
            const float activation_scale = p.sa[term*p.tokens+t];
            const auto weights = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
              sc + size_t(n / 128) * (128 + C) + n % 128));
            auto& low = retained(j);
            auto& high = retained(j+1);
            float v0 = __fmul_rn(__fadd_rn(low, float(dot[j])), activation_scale*weights.x);
            float v1 = __fmul_rn(__fadd_rn(high, float(dot[j+1])), activation_scale*weights.y);
            if (term+1<Terms) {
                low = v0;
                high = v1;
                return;
            }
            store<Mode>(p, t, n, v0, v1);
        });
    }
}

template<int C,int Terms,int M,int N,int WM,int WN,int K,int Stages,int CK,int CS,int Group,bool RegisterFold,int Mode,int Async=0>
void launch(const ProductProblem& p,const bf* sc,cudaStream_t stream) {
    using S=ProblemSchedule<C,Terms,M,N,WM,WN,K,Stages,CK,CS,Group,RegisterFold,Mode,Async>;
    constexpr auto fn=product<C,Terms,M,N,WM,WN,K,Stages,CK,CS,Group,RegisterFold,Mode,Async>;
    if constexpr (S::shared_bytes>48*1024) {
        {
            static unsigned long long prepared_devices = 0;
            int prepared_ordinal = 0;
            CUDA_CHECK(cudaGetDevice(&prepared_ordinal));
            const unsigned long long prepared_bit = 1ull << (prepared_ordinal & 63);
            if (!(prepared_devices & prepared_bit)) {
                CUDA_CHECK(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,S::shared_bytes));
                prepared_devices |= prepared_bit;
            }
        }
    }
    const int tokens=p.tokens/M;
    const dim3 grid(p.rows/N*Group,(tokens+Group-1)/Group);
    fn<<<grid,S::threads,S::shared_bytes,stream>>>(p,sc);
}
}
