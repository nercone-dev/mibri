typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef long long mibri_long;
typedef unsigned long long mibri_ulong;
typedef _Float16 mibri_half;

#ifndef MIBRI_LANES
#define MIBRI_LANES 32
#endif

__device__ __forceinline__ uint mibri_local_index() {
  return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
}

__device__ __forceinline__ uint mibri_lane() { return mibri_local_index() % MIBRI_LANES; }

template <typename T>
struct MibriLimits;
#define MIBRI_LIMITS(type, low, high) \
  template <>                         \
  struct MibriLimits<type> {          \
    static constexpr type min = low;  \
    static constexpr type max = high; \
  };
MIBRI_LIMITS(signed char, -128, 127)
MIBRI_LIMITS(uchar, 0, 255)
MIBRI_LIMITS(short, -32768, 32767)
MIBRI_LIMITS(ushort, 0, 65535)
MIBRI_LIMITS(int, -2147483647 - 1, 2147483647)
MIBRI_LIMITS(uint, 0, 4294967295u)
MIBRI_LIMITS(mibri_long, -9223372036854775807ll - 1ll, 9223372036854775807ll)
MIBRI_LIMITS(mibri_ulong, 0, 18446744073709551615ull)

// Converts as Rust's `as`: beyond the limits it gives the limit, for NaN zero.
template <typename T, typename F>
__device__ __forceinline__ T mibri_saturate(F x) {
  if (x != x) return T(0);
  if (x <= F(MibriLimits<T>::min)) return MibriLimits<T>::min;
  if (x >= F(MibriLimits<T>::max)) return MibriLimits<T>::max;
  return T(x);
}

template <typename T>
__device__ __forceinline__ T mibri_saturate(mibri_half x) {
  return mibri_saturate<T, float>(float(x));
}

__device__ __forceinline__ uint mibri_count_ones(uint x) { return __builtin_popcount(x); }
__device__ __forceinline__ uint mibri_leading_zeros(uint x) { return x ? __builtin_clz(x) : 32; }
__device__ __forceinline__ uint mibri_trailing_zeros(uint x) { return x ? __builtin_ctz(x) : 32; }
__device__ __forceinline__ uint mibri_reverse_bits(uint x) { return __builtin_bitreverse32(x); }

__device__ __forceinline__ int mibri_dot4_signed(uint a, uint b) {
#if defined(__GFX11__) || defined(__GFX12__)
  return __builtin_amdgcn_sudot4(true, a, true, b, 0, false);
#else
  return (int)(signed char)a * (signed char)b + (int)(signed char)(a >> 8) * (signed char)(b >> 8) +
         (int)(signed char)(a >> 16) * (signed char)(b >> 16) + ((int)a >> 24) * ((int)b >> 24);
#endif
}

__device__ __forceinline__ uint mibri_dot4_unsigned(uint a, uint b) {
#if defined(__GFX11__) || defined(__GFX12__)
  return __builtin_amdgcn_udot4(a, b, 0, false);
#else
  return (a & 255) * (b & 255) + (a >> 8 & 255) * (b >> 8 & 255) + (a >> 16 & 255) * (b >> 16 & 255) +
         (a >> 24) * (b >> 24);
#endif
}

template <typename T>
__device__ __forceinline__ T mibri_compare_exchange(T* place, T expected, T value) {
  __hip_atomic_compare_exchange_strong(place, &expected, value, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT);
  return expected;
}

#if defined(__GFX12__) && MIBRI_LANES == 32
// The matrix unit multiplies 16 x 16 elements spread over a wave: lane l holds
// eight elements of row l % 16 of `a`, of column l % 16 of `b` and of column
// l % 16 of the sum; lanes 16 to 31 hold the second eight.
template <typename T>
struct mibri_lines {
  typedef T vector __attribute__((ext_vector_type(8)));
  vector data;

  // Whether what a lane holds are neighbours in memory (`ALONG`) or a stride
  // apart.
  template <bool ALONG>
  __device__ __forceinline__ static uint first(uint stride) {
    const uint lane = mibri_lane();
    return ALONG ? lane % 16 * stride + lane / 16 * 8 : lane / 16 * 8 * stride + lane % 16;
  }

  template <bool ALONG>
  __device__ __forceinline__ void load(const T* from, uint stride) {
    from += first<ALONG>(stride);
    for (int i = 0; i < 8; ++i) data[i] = from[ALONG ? i : i * stride];
  }

  template <bool ALONG>
  __device__ __forceinline__ void store(T* to, uint stride) const {
    to += first<ALONG>(stride);
    for (int i = 0; i < 8; ++i) to[ALONG ? i : i * stride] = data[i];
  }
};

template <typename T>
struct mibri_tile : mibri_lines<T> {};

template <typename T>
struct mibri_accumulator : mibri_lines<T> {
  __device__ __forceinline__ void clear() { this->data = 0; }

  __device__ __forceinline__ void add_product(const mibri_tile<mibri_half>& a, const mibri_tile<mibri_half>& b) {
    this->data = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a.data, b.data, this->data);
  }

  __device__ __forceinline__ void add_product(const mibri_tile<signed char>& a, const mibri_tile<signed char>& b) {
    typedef int words __attribute__((ext_vector_type(2)));
    // The flags say that both have a sign and that sums wrap around.
    this->data = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        true, __builtin_bit_cast(words, a.data), true, __builtin_bit_cast(words, b.data), this->data, false);
  }
};
#endif
