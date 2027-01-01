// moefuse_down_int8.cpp for 128 registers a thread, so that its neighbours' register mode stays: 64 threads a group.
#define MOEFUSE_DOWN_THREADS 64
#define MOEFUSE_DOWN_REGISTERS 128
#define MOEFUSE_DOWN_NAME down_join_int8_t64
#define MOEFUSE_DOWN_FORMATS 1
#include "moefuse_down_int8.cpp"
