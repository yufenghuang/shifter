#pragma once
// A VerifyState as a file, for the order check (tools/intel/sycl_bench/order_check.cpp): the engine saves the state of the pass that it captures, the
// check builds the launch list from it without a device. Pointers are saved as numbers and never followed. Host only; both sides must be the same build
// of verify.h, which the sizes in the file's head say.
#include "verify.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace shifter_sycl::native::pass {

namespace verify_file {
// Applies `f` to every part of the state, in one order for both directions. A new member of VerifyState or VerifyLayer goes here.
template <class State, class F> void parts(State& s, F&& f) {
    f(s.rows); f(s.engram_layer); f(s.entry); f(s.head); f(s.engram_rows_first);
    f(s.gdn_scratch); f(s.attention_scratch); f(s.engram_scratch); f(s.head_scratch); f(s.gdn_form);
    for (auto& l : s.layers) { f(l.mixer); f(l.engram); f(l.into_mixer); f(l.tap); f(l.gdn); f(l.attention); f(l.into_experts); f(l.experts); }
}
struct Head {
    char magic[8] = {'V', 'E', 'R', 'I', 'F', 'Y', '0', '1'};
    std::uint64_t layers = 0;
    std::uint64_t sizes[9] = {sizeof(VerifyState), sizeof(VerifyLayer), sizeof(MixerHalf), sizeof(GdnHalf), sizeof(AttentionHalf), sizeof(ExpertHalf),
                              sizeof(EngramHalf), sizeof(TokenEntry), sizeof(HeadHalf)};
};
}  // namespace verify_file

inline void save_verify_state(const VerifyState& state, const std::string& path) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    verify_file::Head head;
    head.layers = state.layers.size();
    out.write(reinterpret_cast<const char*>(&head), sizeof head);
    verify_file::parts(state, [&]<class T>(const T& part) {
        if constexpr (requires { part.has_value(); }) {
            static_assert(std::is_trivially_copyable_v<typename T::value_type>);
            out.put(part ? 1 : 0);
            if (part) out.write(reinterpret_cast<const char*>(&*part), sizeof *part);
        } else {
            static_assert(std::is_trivially_copyable_v<T>);
            out.write(reinterpret_cast<const char*>(&part), sizeof part);
        }
    });
    if (!out.flush()) throw std::runtime_error("cannot write " + path);
}

inline VerifyState load_verify_state(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    verify_file::Head head;
    const verify_file::Head own;
    in.read(reinterpret_cast<char*>(&head), sizeof head);
    if (!in || !std::equal(own.magic, own.magic + 8, head.magic) || !std::equal(own.sizes, own.sizes + 9, head.sizes) || head.layers > 256)
        throw std::runtime_error(path + ": not a state of this build of verify.h");
    VerifyState state;
    state.layers.resize(head.layers);
    verify_file::parts(state, [&]<class T>(T& part) {
        if constexpr (requires { part.has_value(); }) {
            if (in.get() == 1) { part.emplace(); in.read(reinterpret_cast<char*>(&*part), sizeof *part); }
        } else in.read(reinterpret_cast<char*>(&part), sizeof part);
    });
    if (!in || in.peek() != std::ifstream::traits_type::eof()) throw std::runtime_error(path + ": wrong length");
    return state;
}

}  // namespace shifter_sycl::native::pass
