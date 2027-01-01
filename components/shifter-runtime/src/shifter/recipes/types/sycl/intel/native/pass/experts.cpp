#include "experts.h"

#include "../../kernels/moefuse_access.h"

#include <stdexcept>

namespace shifter_sycl::native::pass {
namespace {

constexpr std::uint64_t kPlaneBytes = 272u * 2048u * 2u, kSharedProjection = 1u << 20;     // gate, up, down: 1 MiB each

// What every kernel of the half layer is told; each entry binds what its kernel reads (the binding numbers of the present kernels).
struct Args {
    const std::byte *gate, *up, *down, *shared, *aux, *plane;
    const float* hidden;
    float* result;
    std::uint32_t* scratch;
    std::uint64_t gate_bank_bytes, down_bank_bytes, aux_bytes;
    std::uint32_t rows, gate_bits, shared_bits;
};

struct Constants { std::uint32_t tokens, flags, routeBase, copyRouter, reserved, xpfChunks; };

View view(const void* at, std::uint64_t bytes) {
    View v;
    v.base = static_cast<std::byte*>(const_cast<void*>(at));
    v.offset = 0;
    v.range = bytes;
    return v;
}

// The bindings of the present kernels; an unused one points at the scratch, which no kernel reads through it.
void bind(const Args& a, View (&v)[12]) {
    for (auto& x : v) x = view(a.scratch, 16);
    v[0] = view(a.gate, a.gate_bank_bytes); v[1] = view(a.up, a.gate_bank_bytes); v[2] = view(a.down, a.down_bank_bytes);
    v[3] = view(a.shared, 3 * kSharedProjection); v[4] = view(a.aux, a.aux_bytes); v[5] = view(a.plane, kPlaneBytes);
    v[6] = view(a.hidden, std::uint64_t(a.rows) * kRouterColumns * 4); v[7] = view(a.scratch, kExpertScratchWords * 4);
    v[8] = view(a.result, std::uint64_t(a.rows) * kRouterColumns * 4);
}

// The four launches as the present kernels take them.
struct Call {
    const char* kernel;
    Constants constants;
    shifter_sycl::Groups groups;
};
Call router_call(const Args& a) { return {"moe_router_matrix", {a.rows, 1u, 0u, 0u, 16u, 0u}, {17 + 3 * a.rows, 1, 1}}; }
Call gate_call(const Args& a) {
    return {a.gate_bits == 14 ? "moefuse_gate_up_b14_split_lanes" : "moefuse_gate_up_b17_split_lanes", {a.rows, 2u, 0u, a.shared_bits, 0u, 0u}, {8, 8 * a.rows + 4, 1}};
}
Call rotate_call(const Args& a) { return {"moe_rotate_gate_output_bf16", {a.rows, 1u, 0u, 0u, 16u, 0u}, {(9 * a.rows + 3) / 4, 1, 1}}; }
Call down_call(const Args& a) { return {"moefuse_down_join_per_token_bf16_lanes", {a.rows, 1u, 0u, a.shared_bits, 16u, 0u}, {128, a.rows, 1}}; }

void launch(sycl::queue& q, const Call& call, const Args& a) {
    View v[12];
    bind(a, v);
    const shifter_sycl::Dispatch d{v, &call.constants, sizeof call.constants, call.groups};
    shifter_sycl::find(call.kernel)(q, d);
}
void router(sycl::queue& q, const Args& a, const Link*) { launch(q, router_call(a), a); }        // two submits on one queue
void gate_up(sycl::queue& q, const Args& a, const Link*) { launch(q, gate_call(a), a); }
void rotate_gate(sycl::queue& q, const Args& a, const Link*) { launch(q, rotate_call(a), a); }
void down_join(sycl::queue& q, const Args& a, const Link*) { launch(q, down_call(a), a); }

// shape and ranges from the kernel's own declaration (moefuse_access.h)
template <class Of> void describe(Launch& l, const Call& call, const Args& a, const Of& of) {
    View v[12];
    bind(a, v);
    const shifter_sycl::Dispatch d{v, &call.constants, sizeof call.constants, call.groups};
    shifter_sycl::KernelAccess access;
    if (!of(d, access)) throw std::logic_error("native experts: a launch without a declaration");
    l.shape = access.shape;
    l.ranges = std::move(access.ranges);
}

}  // namespace

bool experts_supported(const ExpertWeights& w, int rows) {
    return rows >= 2 && rows <= 8 && w.resident && (w.gate_bits == 14 || w.gate_bits == 17) && w.down_bits == 4 && w.gate && w.up && w.down &&
           w.shared && w.aux && w.router_plane && w.gate_expert_bytes && w.down_expert_bytes;
}

void experts(const ExpertWeights& w, const ExpertStep& s, std::vector<Launch>& out) {
    if (!experts_supported(w, s.rows) || !s.hidden || !s.result || !s.scratch) throw std::invalid_argument("native experts: unsupported half layer");
    const std::uint32_t T = std::uint32_t(s.rows);
    const Args a{w.gate, w.up, w.down, w.shared, w.aux, w.router_plane, s.hidden, s.result, s.scratch,
                 w.gate_expert_bytes * kExperts, w.down_expert_bytes * kExperts, w.aux_bytes, T, w.gate_bits, w.shared_bits};
    namespace acc = moefuse::access;
    Launch r = make<router>(a);
    r.name = "moe_router_matrix";
    describe(r, router_call(a), a, acc::router);

    Launch g = make<gate_up>(a);
    g.name = "moefuse_gate_up_split";
    describe(g, gate_call(a), a, w.gate_bits == 14 ? acc::gate_up_split<14> : acc::gate_up_split<17>);

    Launch o = make<rotate_gate>(a);
    o.name = "moe_rotate_gate_output";
    describe(o, rotate_call(a), a, acc::rotate_gate_output);

    Launch d = make<down_join>(a);
    d.name = "moefuse_down_join";
    describe(d, down_call(a), a, [](const shifter_sycl::Dispatch& dispatch, shifter_sycl::KernelAccess& out) { return acc::down_join(dispatch, true, out); });

    for (Launch* l : {&r, &g, &o, &d}) {
        l->layer = s.layer;
        out.push_back(std::move(*l));
    }
}

}  // namespace shifter_sycl::native::pass
