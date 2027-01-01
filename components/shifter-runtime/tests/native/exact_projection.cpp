// Exact execution: a dense bank with group states (SQ4, SQ5, SQ6) runs one column on the kernel of its windows.
#include "shifter/regions/shifter/qwen4_moe/native/projection_policy.h"
#include <cstdio>

int main() {
    using namespace shifter_native;
    using namespace shifter_native::models::qwen4_moe;
    int failed = 0;
    for (const int capability : {86, 89, 120})
        for (const auto encoding : {ops::PackedRowEncoding::SQ4, ops::PackedRowEncoding::SQ5, ops::PackedRowEncoding::SQ6})
            for (const auto [rows, width] : {std::pair{8192, 2048}, {4096, 2048}, {2048, 4096}, {512, 2048}}) {
                DeviceCapabilities device{};
                device.capability = capability;
                const std::int8_t signs = 1;
                const ProjectionOperand bank{rows, width, true, false, false, &signs, encoding, 0, true};
                const auto route = [&](int columns, bool batched) {
                    return resolve_projection(bank, {columns, rows, 0, true, batched, false, true, false, false, 32, true}, device);
                };
                for (const bool batched : {false, true})
                    for (int columns = 1; columns <= 32; ++columns)
                        if (route(columns, batched) != route(2, false)) {
                            std::printf("SM%d SQ%d %dx%d: %d columns take another kernel\n", capability, int(encoding), rows, width, columns);
                            ++failed;
                        }
            }
    return failed != 0;
}
