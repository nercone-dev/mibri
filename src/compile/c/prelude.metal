#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

// One buffer can be seen as elements of several types.
template <typename T>
struct mibri_place {
    typedef T type __attribute__((may_alias));
};

// Apple's compiler divides a number that it knows to be 2^32 - 128 or more
// wrongly, and one below 2^31 rightly.
inline uint mibri_divide(uint a, uint b) {
    const uint even = ((a >> 1) / b) << 1;
    return even + uint(a - even * b >= b);
}

// It divides numbers of 64 bits that it knows to be short in the same way.
inline ulong mibri_divide(ulong a, ulong b) {
    return ((a | b) >> 32) == 0 ? ulong(mibri_divide(uint(a), uint(b))) : a / b;
}

inline long mibri_divide(long a, long b) {
    const ulong size = mibri_divide(a < 0 ? 0 - ulong(a) : ulong(a), b < 0 ? 0 - ulong(b) : ulong(b));
    return long((a < 0) != (b < 0) ? 0 - size : size);
}

template <typename T>
inline T mibri_remainder(T a, T b) {
    return T(a - mibri_divide(a, b) * b);
}

// It counts the bits of a number that it made of a smaller one in the bits of
// the smaller one, and those of a small number together with what is left
// above it. So bits are counted in 32 bits, turned around: that takes away
// what the compiler knows about them.
inline uint mibri_count_ones(uint x) { return popcount(reverse_bits(x)); }
inline uint mibri_leading_zeros(uint x) { return ctz(reverse_bits(x)); }
inline uint mibri_trailing_zeros(uint x) { return ctz(x); }

inline uchar mibri_count_ones(uchar x) { return uchar(mibri_count_ones(uint(x))); }
inline uchar mibri_leading_zeros(uchar x) { return uchar(mibri_leading_zeros(uint(x)) - 24u); }
inline uchar mibri_trailing_zeros(uchar x) { return uchar(min(mibri_trailing_zeros(uint(x)), 8u)); }

inline ushort mibri_count_ones(ushort x) { return ushort(mibri_count_ones(uint(x))); }
inline ushort mibri_leading_zeros(ushort x) { return ushort(mibri_leading_zeros(uint(x)) - 16u); }
inline ushort mibri_trailing_zeros(ushort x) { return ushort(min(mibri_trailing_zeros(uint(x)), 16u)); }

inline ulong mibri_count_ones(ulong x) {
    return ulong(mibri_count_ones(uint(x)) + mibri_count_ones(uint(x >> 32)));
}

inline ulong mibri_leading_zeros(ulong x) {
    const uint high = uint(x >> 32);
    return ulong(high == 0 ? 32u + mibri_leading_zeros(uint(x)) : mibri_leading_zeros(high));
}

inline ulong mibri_trailing_zeros(ulong x) {
    const uint low = uint(x);
    return ulong(low == 0 ? 32u + mibri_trailing_zeros(uint(x >> 32)) : mibri_trailing_zeros(low));
}

// Metal's exchange may fail though the value is the expected one.
template <typename P, typename T>
inline T mibri_compare_exchange(P place, T expected, T value) {
    T found = expected;
    while (!atomic_compare_exchange_weak_explicit(place, &found, value, memory_order_relaxed, memory_order_relaxed)
           && found == expected) {}
    return found;
}
