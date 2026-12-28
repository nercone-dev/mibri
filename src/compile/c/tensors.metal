#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#define MIBRI_EACH(i, like) \
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < like.get_capacity(); ++i) if (like.is_valid_element(i))

// Products in the matrix units of the GPU's cores. `data` is what a lane holds of
// a tile. Which elements these are and how many is up to Metal, so there is room
// for all of them. It is known when the kernel is compiled, which leaves out the
// others. (Keeping what Metal itself makes for as long as the tile lives was
// several times as slow.)
template <typename A, typename B, typename S, int ROWS, int INNER, int COLUMNS>
struct mibri_product {
  static constexpr constant auto DESCRIPTOR = mpp::tensor_ops::matmul2d_descriptor(
      ROWS, COLUMNS, INNER, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  typedef mpp::tensor_ops::matmul2d<DESCRIPTOR, metal::execution_simdgroup> Operation;

  struct Left {
    A data[ROWS * INNER];

    static auto like() { return Operation().template get_left_input_cooperative_tensor<A, B, S>(); }
  };

  struct Right {
    B data[INNER * COLUMNS];

    static auto like() { return Operation().template get_right_input_cooperative_tensor<A, B, S>(); }
  };

  struct Sum {
    S data[ROWS * COLUMNS];

    static auto like() {
      return Operation()
          .template get_destination_cooperative_tensor<decltype(Left::like()), decltype(Right::like()), S>();
    }
  };

  static void add(const thread Left& a, const thread Right& b, thread Sum& sum) {
    auto left = Left::like();
    auto right = Right::like();
    auto result = Sum::like();
    MIBRI_EACH(i, left) left[i] = a.data[i];
    MIBRI_EACH(i, right) right[i] = b.data[i];
    MIBRI_EACH(i, result) result[i] = sum.data[i];
    Operation().run(left, right, result);
    MIBRI_EACH(i, result) sum.data[i] = result[i];
  }
};

template <typename Tile>
inline void mibri_clear(thread Tile& tile) {
  const auto like = Tile::like();
  MIBRI_EACH(i, like) tile.data[i] = 0;
}

// Metal gives the column of an element first, and then its row.
template <bool TRANSPOSED, typename Tile, typename Place>
inline void mibri_load(thread Tile& tile, Place from, uint stride) {
  const auto like = Tile::like();
  MIBRI_EACH(i, like) {
    const auto at = like.get_multidimensional_index(i);
    tile.data[i] = from[uint(at[TRANSPOSED]) + uint(at[!TRANSPOSED]) * stride];
  }
}

template <bool TRANSPOSED, typename Tile, typename Place>
inline void mibri_store(const thread Tile& tile, Place to, uint stride) {
  const auto like = Tile::like();
  MIBRI_EACH(i, like) {
    const auto at = like.get_multidimensional_index(i);
    to[uint(at[TRANSPOSED]) + uint(at[!TRANSPOSED]) * stride] = tile.data[i];
  }
}
