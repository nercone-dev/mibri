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

inline uint mibri_count_ones(uint x) { return popcount(x); }
inline uint mibri_leading_zeros(uint x) { return clz(x); }
inline uint mibri_trailing_zeros(uint x) { return ctz(x); }
inline uint mibri_reverse_bits(uint x) { return reverse_bits(x); }

inline int mibri_dot4_signed(uint a, uint b) {
  const int4 products = int4(as_type<char4>(a)) * int4(as_type<char4>(b));
  return products.x + products.y + products.z + products.w;
}

inline uint mibri_dot4_unsigned(uint a, uint b) {
  const uint4 products = uint4(as_type<uchar4>(a)) * uint4(as_type<uchar4>(b));
  return products.x + products.y + products.z + products.w;
}

// The compiler's own division is right for numbers below 2^31.
inline uint mibri_divide(uint a, uint b) {
  const uint q = ((a >> 1) / b) << 1;
  return q + uint(a - q * b >= b);
}

inline uint mibri_remainder(uint a, uint b) {
  return a - mibri_divide(a, b) * b;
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
