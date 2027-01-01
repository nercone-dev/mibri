typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
// `long` has 32 bits on Windows, and HIP takes that over for the GPU.
typedef long long mibri_long;
typedef unsigned long long mibri_ulong;

template <uint N>
struct mibri_block {
    mibri_ulong slots[N];
};

#define MIBRI_FUNCTION __device__ __forceinline__

MIBRI_FUNCTION float mibri_abs(float x) { return __builtin_fabsf(x); }
MIBRI_FUNCTION float mibri_floor(float x) { return __builtin_floorf(x); }
MIBRI_FUNCTION float mibri_ceil(float x) { return __builtin_ceilf(x); }
MIBRI_FUNCTION float mibri_trunc(float x) { return __builtin_truncf(x); }
MIBRI_FUNCTION float mibri_round_even(float x) { return __builtin_rintf(x); }

MIBRI_FUNCTION double mibri_abs(double x) { return __builtin_fabs(x); }
MIBRI_FUNCTION double mibri_floor(double x) { return __builtin_floor(x); }
MIBRI_FUNCTION double mibri_ceil(double x) { return __builtin_ceil(x); }
MIBRI_FUNCTION double mibri_trunc(double x) { return __builtin_trunc(x); }
MIBRI_FUNCTION double mibri_round_even(double x) { return __builtin_rint(x); }

// The compiler takes `x < 0 ? NAN : sqrt(x)` for `sqrt(x)`, whose NaN is another
// one. So it does not get to see that a root was taken.
MIBRI_FUNCTION float mibri_sqrt(float x) {
    float root = __builtin_sqrtf(x);
    __asm__("" : "+v"(root));
    return root;
}

MIBRI_FUNCTION double mibri_sqrt(double x) {
    double root = __builtin_sqrt(x);
    __asm__("" : "+v"(root));
    return root;
}

// It also takes `0 - x` for `-x` in the operands of some instructions, which is
// another zero if `x` is one. So it does not get to see a zero that it knows.
template <typename T>
MIBRI_FUNCTION T mibri_subtract(T a, T b) {
    if (__builtin_constant_p(a) && a == 0) __asm__("" : "+v"(a));
    return a - b;
}

// C++ has no meaning for the zeros of a number that is zero.
MIBRI_FUNCTION uint mibri_count_ones(uint x) { return __builtin_popcount(x); }
MIBRI_FUNCTION uint mibri_leading_zeros(uint x) { return x == 0 ? 32 : __builtin_clz(x); }
MIBRI_FUNCTION uint mibri_trailing_zeros(uint x) { return x == 0 ? 32 : __builtin_ctz(x); }

MIBRI_FUNCTION uchar mibri_count_ones(uchar x) { return mibri_count_ones(uint(x)); }
MIBRI_FUNCTION uchar mibri_leading_zeros(uchar x) { return mibri_leading_zeros(uint(x)) - 24; }
MIBRI_FUNCTION uchar mibri_trailing_zeros(uchar x) { return mibri_trailing_zeros(uint(x) | 1u << 8); }

MIBRI_FUNCTION ushort mibri_count_ones(ushort x) { return mibri_count_ones(uint(x)); }
MIBRI_FUNCTION ushort mibri_leading_zeros(ushort x) { return mibri_leading_zeros(uint(x)) - 16; }
MIBRI_FUNCTION ushort mibri_trailing_zeros(ushort x) { return mibri_trailing_zeros(uint(x) | 1u << 16); }

MIBRI_FUNCTION mibri_ulong mibri_count_ones(mibri_ulong x) { return __builtin_popcountll(x); }
MIBRI_FUNCTION mibri_ulong mibri_leading_zeros(mibri_ulong x) { return x == 0 ? 64 : __builtin_clzll(x); }
MIBRI_FUNCTION mibri_ulong mibri_trailing_zeros(mibri_ulong x) { return x == 0 ? 64 : __builtin_ctzll(x); }

template <typename T>
MIBRI_FUNCTION T mibri_compare_exchange(T* place, T expected, T value) {
    __hip_atomic_compare_exchange_strong(place, &expected, value, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_AGENT);
    return expected;
}
