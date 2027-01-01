// Single-card counterpart of Radiance's fused ar_gather_hc_write.
#include <hip/hip_runtime.h>
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "r4d_ar_hc.h"
#include "r4d_chain.h"
#include "r4d_emit.h"

namespace {
constexpr int Width = 2048, Routes = 8, Words = Width / 8, MaxRows = 8;
constexpr char Op[] = "shifter_moe_gather_hc", WriteOp[] = "shifter_hc_write";

template<class Chain, int Lanes = 32, int FixedStreams = 0>
__global__ __launch_bounds__(32) void routed_gather_hc(
    R4dArGather gather, const unsigned short* inj, unsigned short* residual, int streams, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait();
    if constexpr (FixedStreams != 0) {
        streams = FixedStreams;
        gather.ye_ld = gather.sh_ld = Width;
        gather.ew_ld = gather.top_k = gather.T = Routes;
        gather.sg_ld = gather.sig = 1;
    }
    __shared__ int inverse[Routes];
    __shared__ float weights[Routes], gate;
    const int lane = threadIdx.x;
    if (lane < Routes) {
        int at = -1;
        for (int route = 0; route < Routes; ++route)
            if (gather.sorted[route] == lane) at = route;
        inverse[lane] = at;
        weights[lane] = bf2f(gather.ew[lane]);
    }
    if (lane == 0) gate = 1.f / (1.f + __expf(-bf2f(*gather.sg)));
    __syncthreads();
    const int col = (blockIdx.x * Lanes + lane) * 8;
    const int4 word = r4d_ar_gather_word<false>(gather, nullptr, inverse, weights, &gate, 0, 0, col);
    r4d_ar_hc_write_word(inj, residual, 0, col, Width, streams, streams, Width * streams,
                         reinterpret_cast<const unsigned short*>(&word));
    if constexpr (Chain::on) r4d_chain_done();
}

// 2..8 tokens: one block of Lanes lanes for each (word group, token). A token's eight slots are found in the sorted
// list (its entries are token * 8 + slot, in the experts' order), the same table the width-one kernel builds from its
// eight entries; the gather and the write are the same per-word routines, so each row is bit-identical to the
// width-one kernel on that row alone.
template<class Chain, int Lanes = 32>
__global__ __launch_bounds__(Lanes) void routed_gather_hc_rows(
    R4dArGather gather, const unsigned short* inj, unsigned short* residual, int streams, int rows, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait();
    __shared__ int inverse[Routes];
    __shared__ float weights[Routes], gate;
    const int lane = threadIdx.x, row = blockIdx.y;
    if (lane < Routes) inverse[lane] = -1;
    __syncthreads();
    for (int s = lane; s < rows * Routes; s += Lanes) {
        const int v = gather.sorted[s];
        if (v >= 0 && (v >> 3) == row) inverse[v & 7] = s;
    }
    if (lane < Routes) weights[lane] = bf2f(gather.ew[row * Routes + lane]);
    if (lane == 0) gate = 1.f / (1.f + __expf(-bf2f(gather.sg[row])));
    __syncthreads();
    const int col = (blockIdx.x * Lanes + lane) * 8;
    const int4 word = r4d_ar_gather_word<false>(gather, nullptr, inverse, weights, &gate, row, 0, col);
    r4d_ar_hc_write_word(inj, residual, row, col, Width, streams, streams, Width * streams,
                         reinterpret_cast<const unsigned short*>(&word));
    if constexpr (Chain::on) r4d_chain_done();
}

// The gated residual's write on its own, chained: h[row][c][i] += inj[row][c] * y[row][i] (hc_write's arithmetic), for
// the block outputs that are not a gather (the mixer halves). The stock kernel is a plain launch, which costs an
// ordered launch on either side of it.
template<class Chain, int Lanes = 32>
__global__ __launch_bounds__(Lanes) void hc_write_rows(
    const unsigned short* y, const unsigned short* inj, unsigned short* residual, int streams, R4dTail) {
    if constexpr (Chain::on) r4d_chain_wait();
    const int row = blockIdx.y;
    const int col = (blockIdx.x * Lanes + threadIdx.x) * 8;
    const int4 word = *reinterpret_cast<const int4*>(y + static_cast<long>(row) * Width + col);
    r4d_ar_hc_write_word(inj, residual, row, col, Width, streams, streams, Width * streams,
                         reinterpret_cast<const unsigned short*>(&word));
    if constexpr (Chain::on) r4d_chain_done();
}

bool plane(const RadTensor& v, int rows, int cols) {
    return v.data && v.dtype == RAD_BF16 && v.rank == 2 && v.shape[0] == rows && v.shape[1] == cols &&
        rad_tensor_is_contiguous(&v);
}

int launch(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t != 7) return RAD_E_INVAL;
    long long streams = 0, chain = 0;
    if (!rad_args_geti(a, "hc", &streams) || streams < 1 || streams > R4D_ARHC_MAX)
        return RAD_E_SHAPE;
    rad_args_geti(a, "chain", &chain);
    const auto* t = a->t;
    const int rows = t[1].rank == 2 ? int(t[1].shape[0]) : 0;
    if (rows < 1 || rows > MaxRows) return RAD_E_SHAPE;
    if (!plane(t[0], rows * Routes, Width) || !plane(t[1], rows, Routes) ||
        !t[2].data || t[2].dtype != RAD_I32 || t[2].rank != 1 ||
        t[2].shape[0] != rows * Routes || !rad_tensor_is_contiguous(&t[2]) ||
        !plane(t[3], rows, Width) || !plane(t[4], rows, 1) ||
        !plane(t[5], rows, int(streams)) || !plane(t[6], rows, int(streams) * Width))
        return RAD_E_SHAPE;
    if ((reinterpret_cast<uintptr_t>(t[0].data) | reinterpret_cast<uintptr_t>(t[6].data)) & 15)
        return RAD_E_STRIDE;
    const R4dArGather gather{static_cast<const unsigned short*>(t[0].data),
        static_cast<const unsigned short*>(t[1].data), static_cast<const int*>(t[2].data),
        static_cast<const unsigned short*>(t[3].data), static_cast<const unsigned short*>(t[4].data),
        Width, Routes, Width, 1, Routes, rows * Routes, 1};
    const auto* inj = static_cast<const unsigned short*>(t[5].data);
    auto* residual = static_cast<unsigned short*>(t[6].data);
    if (rows > 1) {
#define EMIT_ROWS(C) R4D_EMIT(stream, (routed_gather_hc_rows<C, 32>), dim3(Words / 32, rows), dim3(32), 0, \
                              gather, inj, residual, int(streams), rows)
        return chain ? EMIT_ROWS(r4dchain) : EMIT_ROWS(R4dUnchained);
#undef EMIT_ROWS
    }
#define EMIT(C, L, H) R4D_EMIT(stream, (routed_gather_hc<C, L, H>), dim3(Words / L), dim3(L), 0, \
                              gather, inj, residual, int(streams))
#ifdef ROUTED_GATHER_HC_SPECIALIZE
    if (streams == 4) return chain ? EMIT(r4dchain, 16, 4) : EMIT(R4dUnchained, 16, 4);
#endif
    return chain ? EMIT(r4dchain, 32, 0) : EMIT(R4dUnchained, 32, 0);
#undef EMIT
}

// operands: y [rows, 2048], inj [rows, hc], h (in and out) [rows, hc * 2048]
int launch_write(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t != 3) return RAD_E_INVAL;
    long long streams = 0, chain = 0;
    if (!rad_args_geti(a, "hc", &streams) || streams < 1 || streams > R4D_ARHC_MAX)
        return RAD_E_SHAPE;
    rad_args_geti(a, "chain", &chain);
    const auto* t = a->t;
    const int rows = t[0].rank == 2 ? int(t[0].shape[0]) : 0;
    if (rows < 1 || rows > MaxRows) return RAD_E_SHAPE;
    if (!plane(t[0], rows, Width) || !plane(t[1], rows, int(streams)) ||
        !plane(t[2], rows, int(streams) * Width))
        return RAD_E_SHAPE;
    if ((reinterpret_cast<uintptr_t>(t[0].data) | reinterpret_cast<uintptr_t>(t[2].data)) & 15)
        return RAD_E_STRIDE;
    const auto* y = static_cast<const unsigned short*>(t[0].data);
    const auto* inj = static_cast<const unsigned short*>(t[1].data);
    auto* residual = static_cast<unsigned short*>(t[2].data);
#define EMIT_WRITE(C) R4D_EMIT(stream, (hc_write_rows<C, 32>), dim3(Words / 32, rows), dim3(32), 0, \
                               y, inj, residual, int(streams))
    return chain ? EMIT_WRITE(r4dchain) : EMIT_WRITE(R4dUnchained);
#undef EMIT_WRITE
}

const RadParamSpec params[] = {{"M",RAD_P_INT,RAD_REQUIRED,RAD_PROLE_CAPACITY},
    {"hc",RAD_P_INT,RAD_REQUIRED,RAD_PROLE_NONE}};
const RadOperandSpec operands[] = {{"routed",RAD_OPD_IN,0},{"weights",RAD_OPD_IN,0},
    {"sorted",RAD_OPD_IN,0},{"shared",RAD_OPD_IN,0},{"shared_gate",RAD_OPD_IN,0},
    {"injection",RAD_OPD_IN,0},{"residual",RAD_OPD_INOUT,0}};
const RadOpSchema schema{Op,params,2,operands,7,"The native BF16 MoE gather and residual write"};
const RadParamSpec write_params[] = {{"M",RAD_P_INT,RAD_REQUIRED,RAD_PROLE_CAPACITY},
    {"n",RAD_P_INT,RAD_REQUIRED,RAD_PROLE_NONE}, {"hc",RAD_P_INT,RAD_REQUIRED,RAD_PROLE_NONE}};
const RadOperandSpec write_operands[] = {{"y",RAD_OPD_IN,0},{"injection",RAD_OPD_IN,0},
    {"residual",RAD_OPD_INOUT,0}};
const RadOpSchema write_schema{WriteOp,write_params,3,write_operands,3,
    "The gated residual's write, h[s] += inj[s] * y, in a chained launch"};
const RadConstraint limits[] = {RAD_CGE("M",1),RAD_CLE("M",MaxRows),RAD_CGE("hc",1),RAD_CLE("hc",R4D_ARHC_MAX)};
const RadConstraint write_limits[] = {RAD_CGE("M",1),RAD_CLE("M",MaxRows),RAD_CEQ("n",Width),
    RAD_CGE("hc",1),RAD_CLE("hc",R4D_ARHC_MAX)};
const RadKernelInfo kernel = [] {
    RadKernelInfo row{};
    row.name = row.op = Op;
    row.family = "moe";
    row.computes = "Native BF16 weighted expert gather and residual update";
    row.shape = "One to eight tokens, eight routed experts each and 2048 channels";
    row.dtypes = "BF16 activations and BF16 routing weights";
    row.domain = RAD_DOMAIN_DEVICE;
    row.priority = 50;
    row.constraints = limits;
    row.n_constraints = 4;
    row.launch = launch;
    return row;
}();
const RadKernelInfo write_kernel = [] {
    RadKernelInfo row{};
    row.name = row.op = WriteOp;
    row.family = "norm";
    row.computes = "Gated residual write h[s] += inj[s] * y";
    row.shape = "One to eight tokens, 2048 channels, hc streams";
    row.dtypes = "BF16";
    row.domain = RAD_DOMAIN_DEVICE;
    row.priority = 50;
    row.constraints = write_limits;
    row.n_constraints = 5;
    row.launch = launch_write;
    return row;
}();
}  // namespace

extern "C" {
uint32_t rad_plugin_abi_version() { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
const RadPluginInfo* rad_plugin_info() {
    static const RadPluginInfo info{RAD_PLUGIN_KERNEL,"shifter_moe_gather_hc","0.0.2",
        "Radiance single-card routed gather and residual epilogue, and the chained residual write","gfx1201"};
    return &info;
}
int rad_kernel_schema_count() { return 2; }
const RadOpSchema* rad_kernel_schema_at(int i) { return i == 0 ? &schema : i == 1 ? &write_schema : nullptr; }
int rad_kernel_count() { return 2; }
const RadKernelInfo* rad_kernel_at(int i) { return i == 0 ? &kernel : i == 1 ? &write_kernel : nullptr; }
int rad_kernel_chain(int i) { return i == 0 || i == 1 ? 2 : 0; }
int rad_kernel_concurrent(int i) { return i == 0 || i == 1; }
}
