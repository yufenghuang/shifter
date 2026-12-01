// SPDX-License-Identifier: Apache-2.0
// CUTLASS handles the packed S4 mainloop. The SHI fold stays in this CTA.
namespace cutlass_product {

template<int M,int N,int K,int WM,int WN,int Stages>
using Mainloop = typename cutlass::gemm::device::Gemm<
    cutlass::int4b_t,cutlass::layout::RowMajor,cutlass::int4b_t,cutlass::layout::ColumnMajor,
    int,cutlass::layout::RowMajor,int,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<M,N,K>,cutlass::gemm::GemmShape<WM,WN,K>,cutlass::gemm::GemmShape<16,8,64>,
    cutlass::epilogue::thread::LinearCombination<int,4,int,int,cutlass::epilogue::thread::ScaleType::Nothing>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>,Stages,32,32,false,
    cutlass::arch::OpMultiplyAddSaturate>::GemmKernel::Mma;

template<class Mma>
__device__ __forceinline__ void multiply(
        typename Mma::FragmentC& dot, unsigned char* shared, const unsigned char* a,
        const unsigned char* w, int a_stride, int w_stride, int row, int token, int width, int rows, int tokens) {
    typename Mma::IteratorA::Params pa{cutlass::layout::RowMajor(a_stride)};
    typename Mma::IteratorB::Params pb{cutlass::layout::ColumnMajor(w_stride)};
    typename Mma::IteratorA a_iter(pa, reinterpret_cast<cutlass::int4b_t*>(const_cast<unsigned char*>(a)), {tokens,width},
                                    threadIdx.x,{token,0},nullptr);
    typename Mma::IteratorB b_iter(pb, reinterpret_cast<cutlass::int4b_t*>(const_cast<unsigned char*>(w)), {width,rows},
                                    threadIdx.x,{0,row},nullptr);
    auto& storage = *reinterpret_cast<typename Mma::SharedStorage*>(shared);
    Mma mma(storage,threadIdx.x,cutlass::canonical_warp_idx_sync(),threadIdx.x % 32);
    dot.clear();
    mma((width + Mma::Shape::kK - 1) / Mma::Shape::kK, dot, a_iter, b_iter, dot);
    if constexpr (Mma::kStages == 2) __syncthreads();
}

template<int C,int Terms,int M,int N,int WM,int WN,int K,int Stages,int CK,int CS,int Group,bool RegisterFold,int Mode>
struct ProblemSchedule {
    using Main = Mainloop<M,N,K,WM,WN,Stages>;
    using Correction = Mainloop<M,N,CK,WM,WN,CS>;
    static constexpr int threads=(M/WM)*(N/WN)*32;
    static constexpr int alignment=128;
    static constexpr int scratch_offset=(sizeof(typename Correction::SharedStorage)+alignment-1)/alignment*alignment;
    static constexpr int corrections_bytes=scratch_offset+(RegisterFold ? 0 : M*N*4);
    static constexpr int shared_bytes=sizeof(typename Main::SharedStorage)>corrections_bytes ?
                                     sizeof(typename Main::SharedStorage):corrections_bytes;
};

template<int C,int Terms,int M,int N,int WM,int WN,int K,int Stages,int CK,int CS,int Group,bool RegisterFold,int Mode>
__global__ __launch_bounds__((M/WM)*(N/WN)*32)
void product(ProductProblem p) {
    using S = ProblemSchedule<C,Terms,M,N,WM,WN,K,Stages,CK,CS,Group,RegisterFold,Mode>;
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
        multiply<typename S::Main>(dot, shared, p.a, p.w, a_stride, C, row, token, C, p.rows, p.tokens);
        for_fragment([&](int j,int t,int n) {
            const float ratio=p.sa[t];
            retained(j)=__fmul_rn(float(dot[j]),ratio);
            retained(j+1)=__fmul_rn(float(dot[j+1]),ratio);
        });
    }
    const auto* weights=p.w+size_t(p.rows)*C/2;
    #pragma unroll
    for (int term=1;term<Terms;++term) {
        const int corr=(term-1)*p.correction_columns/2;
        typename S::Correction::FragmentC dot;
        multiply<typename S::Correction>(dot, shared, p.a+C/2+corr, weights+corr,
                                         a_stride,c_stride,row,token,C/8,p.rows,p.tokens);
        for_fragment([&](int j,int t,int n) {
            const float activation_scale = p.sa[term*p.tokens+t];
            const auto weights = *reinterpret_cast<const float2*>(p.sw+term*p.rows+n);
            auto& low = retained(j);
            auto& high = retained(j+1);
            float v0 = __fmul_rn(__fadd_rn(low, float(dot[j])), activation_scale*weights.x);
            float v1 = __fmul_rn(__fadd_rn(high, float(dot[j+1])), activation_scale*weights.y);
            if (term+1<Terms) {
                low = v0;
                high = v1;
                return;
            }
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
        });
    }
}

template<int C,int Terms,int M,int N,int WM,int WN,int K,int Stages,int CK,int CS,int Group,bool RegisterFold,int Mode>
void launch(const ProductProblem& p,cudaStream_t stream) {
    using S=ProblemSchedule<C,Terms,M,N,WM,WN,K,Stages,CK,CS,Group,RegisterFold,Mode>;
    constexpr auto fn=product<C,Terms,M,N,WM,WN,K,Stages,CK,CS,Group,RegisterFold,Mode>;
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
    fn<<<grid,S::threads,S::shared_bytes,stream>>>(p);
}
}
