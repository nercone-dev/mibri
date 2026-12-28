#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

// Handles of textures and samplers are places in tables of the resource ids
// that Metal gives.
struct MibriTexture2D { texture2d<float> texture; };
struct MibriTexture2DArray { texture2d_array<float> texture; };
struct MibriTexture3D { texture3d<float> texture; };
struct MibriTextureCube { texturecube<float> texture; };
struct MibriStorage { texture2d<float, access::read_write> texture; };
struct MibriSampler { metal::sampler sampler; };

// A place in the table of textures, whatever its shape is.
struct MibriTexture { ulong id; };

template <typename T, typename Entry>
inline constant T& mibri_find(constant Entry* table, ulong handle) {
  static_assert(sizeof(T) == sizeof(Entry), "tables hold resource ids");
  return reinterpret_cast<constant T*>(table)[uint(handle)];
}

// Converts as Rust's `as`: beyond the limits it gives the limit, for NaN zero.
template <typename T, typename F>
inline T mibri_saturate(F x) {
  const float value = float(x);
  const float low = float(numeric_limits<T>::min());
  const float high = float(numeric_limits<T>::max());
  if (value != value) return T(0);
  if (value <= low) return numeric_limits<T>::min();
  if (value >= high) return numeric_limits<T>::max();
  return T(value);
}

// `popcount` and `clz` look at 16 bits only if the number was made of a `short`.
inline uint mibri_count_ones(uint x) { return popcount(reverse_bits(x)); }
inline uint mibri_leading_zeros(uint x) { return ctz(reverse_bits(x)); }
inline uint mibri_trailing_zeros(uint x) { return ctz(x); }
inline uint mibri_reverse_bits(uint x) { return reverse_bits(x); }

inline int mibri_dot4_signed(uint a, uint b) {
  // (Each product fits into 16 bits, which is what takes the least time.)
  const short4 products = short4(as_type<char4>(a)) * short4(as_type<char4>(b));
  return int(products.x) + int(products.y) + int(products.z) + int(products.w);
}

inline uint mibri_dot4_unsigned(uint a, uint b) {
  const ushort4 products = ushort4(as_type<uchar4>(a)) * ushort4(as_type<uchar4>(b));
  return uint(products.x) + uint(products.y) + uint(products.z) + uint(products.w);
}

// The compiler's own division is right for numbers below 2^31.
inline uint mibri_divide(uint a, uint b) {
  const uint q = ((a >> 1) / b) << 1;
  return q + uint(a - q * b >= b);
}

// It takes this way for longer numbers, too, if it knows that they are short.
inline ulong mibri_divide(ulong a, ulong b) {
  if (((a | b) >> 32) == 0) return mibri_divide(uint(a), uint(b));
  return a / b;
}

inline long mibri_divide(long a, long b) {
  const ulong q = mibri_divide(a < 0 ? 0 - ulong(a) : ulong(a), b < 0 ? 0 - ulong(b) : ulong(b));
  return long((a < 0) != (b < 0) ? 0 - q : q);
}

template <typename T>
inline T mibri_remainder(T a, T b) {
  return a - mibri_divide(a, b) * b;
}

// What is too large for a half becomes infinite. By itself it was the largest half
// now and then, in large kernels.
inline half mibri_narrow(float x) {
  return fabs(x) >= 65520.0f ? copysign(half(INFINITY), x < 0 ? -1.0h : 1.0h) : half(x);
}

// Metal's exchange may fail for no reason; ours fails only for another value.
template <typename P, typename T>
inline T mibri_compare_exchange(P place, T expected, T value) {
  T found = expected;
  while (!atomic_compare_exchange_weak_explicit(place, &found, value, memory_order_relaxed, memory_order_relaxed)) {
    if (found != expected) break;
  }
  return found;
}
