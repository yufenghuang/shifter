#pragma once
namespace shifter_native::ops::detail {
// Private dense projection policy, shared by workspace planning and dispatch.
inline bool pquant_prefer_mid_a16(int n,int k,int tokens) {
    return (n==2048 && k==4096 && tokens>=17 && tokens<=32) ||
           (n==9216 && k==2048 && tokens==32) ||
           (n==12288 && k==2048 && tokens>=32 && tokens<=64);
}
} // namespace shifter_native::ops::detail
