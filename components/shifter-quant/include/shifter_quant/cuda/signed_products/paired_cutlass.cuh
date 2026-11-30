// SPDX-License-Identifier: Apache-2.0
namespace cutlass_pair {
struct PackedProduct {
    const unsigned char* activation;
    const unsigned char* weights;
    const float* activation_scales;
    const float* weight_scales;
    const bf* compact_scales;
    bf* output;
    int rows, tokens, correction_columns;
};

using compact_mainloop::ProblemSchedule;
using compact_mainloop::multiply;

template<int Columns, int M, int N, int WM, int WN, int K, int Stages, int Group, int Async, int UpTerms, int GateTerms = 2, bool CompactUp2 = true, bool RetainG4 = false>
struct PairSchedule {
    using Core = ProblemSchedule<Columns,2,M,N,WM,WN,K,Stages,128,3,Group,true,0,Async>;
    static constexpr int tile_storage = Core::shared_bytes;
    static constexpr int shared_bytes = tile_storage;
};

template<int Columns, int M, int N, int WM, int WN, int K, int Stages, int Group, int Async, int UpTerms, int GateTerms = 2, bool CompactUp2 = true, bool RetainG4 = false>
__global__ __launch_bounds__((M/WM)*(N/WN)*32)
void product(PackedProduct gate, PackedProduct up) {
    constexpr int C = Columns;
    using S = PairSchedule<Columns,M,N,WM,WN,K,Stages,Group,Async,UpTerms,GateTerms,CompactUp2,RetainG4>;
    using Core = typename S::Core;
    extern __shared__ __align__(128) unsigned char shared[];
    const int row = blockIdx.x / Group * N;
    const int token = (blockIdx.y * Group + blockIdx.x % Group) * M;
    if (token >= up.tokens) return;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int warp_m=warp%(M/WM)*WM, warp_n=warp/(M/WM)*WN;
    constexpr int elements = WM*WN/32;
    float retained[elements];
    const auto for_fragment = [&](auto action) {
        #pragma unroll
        for (int ni=0;ni<WN/8;++ni) {
            #pragma unroll
            for (int mi=0;mi<WM/16;++mi) {
                #pragma unroll
                for (int c=0;c<4;c+=2) {
                    const int t=token+warp_m+mi*16+lane/4+(c/2)*8;
                    const int n=row+warp_n+ni*8+2*(lane%4);
                    action((ni*(WM/16)+mi)*4+c,t,n);
                }
            }
        }
    };
    const auto compute = [&]<bool First>(const PackedProduct& p) {
        constexpr int Terms = First ? GateTerms : UpTerms;
        constexpr bool Compact = Terms == 2 && (First || CompactUp2);
        const int correction_stride = (Terms - 1) * p.correction_columns;
        const int stride = C + correction_stride;
        const auto store = [&](int i, int t, int n, float low, float high) {
            if constexpr (First) {
                retained[i] = low / (1.f + expf(-low));
                retained[i+1] = high / (1.f + expf(-high));
            } else {
                *reinterpret_cast<__nv_bfloat162*>(up.output + size_t(t) * up.rows + n) =
                    __floats2bfloat162_rn(retained[i] * low, retained[i+1] * high);
            }
        };
        float main_fold[elements];
        {
            typename Core::Main::FragmentC dot;
            if constexpr (Terms == 1) {
                using G4Main = compact_mainloop::MainloopCompact<
                    compact_mainloop::Mainloop<M,N,K,WM,WN,Stages>, C, false, (Async & 1) != 0, true, RetainG4>;
                static_assert(sizeof(typename G4Main::SharedStorage) <= S::shared_bytes);
                multiply<G4Main>(dot, shared, p.activation, p.weights, stride, row, token, C, p.tokens);
            } else if constexpr (Compact) {
                multiply<typename Core::Main>(dot, shared, p.activation, p.weights, stride, row, token, C, p.tokens);
            } else {
                using Main = compact_mainloop::Mainloop<M,N,K,WM,WN,Stages>;
                cutlass_product::multiply<Main>(dot, shared, p.activation, p.weights, stride, C,
                                               row, token, C, p.rows, p.tokens);
            }
            for_fragment([&](int i,int t,int n) {
                const float scale = p.activation_scales[t];
                if constexpr (Terms == 1) {
                    const auto ws = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                        p.compact_scales + size_t(n / 128) * (128 + C) + n % 128));
                    store(i, t, n, __fmul_rn(float(dot[i]), scale * ws.x),
                          __fmul_rn(float(dot[i+1]), scale * ws.y));
                } else {
                    main_fold[i] = __fmul_rn(float(dot[i]), scale);
                    main_fold[i+1] = __fmul_rn(float(dot[i+1]), scale);
                }
            });
        }
        #pragma unroll
        for (int phase=1; phase<Terms; ++phase) {
            typename Core::Correction::FragmentC dot;
            if constexpr (Compact) {
                multiply<typename Core::Correction>(dot, shared, p.activation+C/2, p.weights,
                                                     stride, row, token, C/8, p.tokens);
            } else {
                using Correction = compact_mainloop::Mainloop<M,N,128,WM,WN,3>;
                const int offset = (phase-1) * p.correction_columns / 2;
                const auto* weights = p.weights + size_t(p.rows)*C/2 + offset;
                cutlass_product::multiply<Correction>(dot, shared, p.activation+C/2+offset, weights,
                                          stride, correction_stride, row, token, C/8, p.rows, p.tokens);
            }
            for_fragment([&](int i,int t,int n) {
                const float as = p.activation_scales[phase*p.tokens+t];
                const auto ws = [&] {
                    if constexpr (Compact) return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                        p.compact_scales+size_t(n/128)*(128+C)+n%128));
                    else return *reinterpret_cast<const float2*>(p.weight_scales+phase*p.rows+n);
                }();
                const float low = __fmul_rn(__fadd_rn(main_fold[i],float(dot[i])),as*ws.x);
                const float high = __fmul_rn(__fadd_rn(main_fold[i+1],float(dot[i+1])),as*ws.y);
                if (phase+1<Terms) {
                    main_fold[i]=low;
                    main_fold[i+1]=high;
                    return;
                }
                store(i,t,n,low,high);
            });
        }
    };
    compute.template operator()<true>(gate);
    compute.template operator()<false>(up);
}

template<int Columns, int M, int N, int WM, int WN, int K, int Stages, int Group, int Async, int UpTerms, int GateTerms = 2, bool CompactUp2 = true, bool RetainG4 = false>
void launch(PackedProduct gate, PackedProduct up, cudaStream_t stream) {
    using S = PairSchedule<Columns,M,N,WM,WN,K,Stages,Group,Async,UpTerms,GateTerms,CompactUp2,RetainG4>;
    constexpr auto fn = product<Columns,M,N,WM,WN,K,Stages,Group,Async,UpTerms,GateTerms,CompactUp2,RetainG4>;
    if constexpr (S::shared_bytes > 48*1024) {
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
    const int tiles=up.tokens/M;
    const dim3 grid(up.rows/N*Group,(tiles+Group-1)/Group);
    fn<<<grid,S::Core::threads,S::shared_bytes,stream>>>(gate,up);
    CUDA_CHECK(cudaGetLastError());
}
}
