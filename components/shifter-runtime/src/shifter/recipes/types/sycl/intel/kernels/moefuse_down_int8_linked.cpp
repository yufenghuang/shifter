// moefuse_down_int8.cpp for a chain: 128 registers, and 32 threads a group, half the card, so that it is there while the launch in front runs.
#define MOEFUSE_DOWN_THREADS 32
#define MOEFUSE_DOWN_REGISTERS 128
#define MOEFUSE_DOWN_LINKS 1
#define MOEFUSE_DOWN_NAME down_join_int8_linked
#include "moefuse_down_int8.cpp"
