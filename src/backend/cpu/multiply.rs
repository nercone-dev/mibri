use crate::pool::Pool;

/// The sizes and the elements of a product `c = a · b` of matrices of `f32`, row
/// after row.
#[derive(Clone, Copy)]
pub struct Product {
    pub a: *const f32,
    pub b: *const f32,
    pub c: *mut f32,
    pub rows: usize,
    pub inner: usize,
    pub columns: usize,
}

// SAFETY: the pointers are only used by `Product::run`, whose caller vouches for
// them and for nobody else using `c`; its threads write different rows.
unsafe impl Send for Product {}
// SAFETY: as above.
unsafe impl Sync for Product {}

impl Product {
    /// The rows of a tile of `c`, and the elements of its rows: as many sums as
    /// processors have registers for, beside what they are made of.
    const HEIGHT: usize = 6;
    const WIDTH: usize = 16;
    /// The products that each sum takes before the next tile, so that what they are
    /// read from stays near.
    const DEPTH: usize = 256;

    /// Computes the product with whatever is fast on this processor, or gives
    /// `false` if nothing is.
    ///
    /// # Safety
    ///
    /// The matrices exist and have these sizes, nobody writes to them meanwhile, and
    /// `c` shares nothing with the others and is used by nobody else.
    pub unsafe fn run(self, pool: &Pool) -> bool {
        if self.rows == 0 || self.columns == 0 {
            return true;
        }
        #[cfg(target_vendor = "apple")]
        // SAFETY: the caller's promise.
        if unsafe { Accelerate::multiply(self) } {
            return true;
        }
        if !Self::is_fused() {
            return false;
        }
        // SAFETY: `c` is the caller's to write.
        unsafe { self.c.write_bytes(0, self.rows * self.columns) };
        for start in (0..self.inner).step_by(Self::DEPTH) {
            let depth = Self::DEPTH.min(self.inner - start);
            // SAFETY: the caller's promise, and `start + depth` is at most `inner`.
            unsafe { self.slab(pool, start, depth) };
        }
        true
    }

    /// Whether the processor has products and sums that are rounded once. Without
    /// them, they would be computed step by step.
    fn is_fused() -> bool {
        #[cfg(target_arch = "x86_64")]
        return std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        return cfg!(target_arch = "aarch64");
    }

    /// Adds the products with `depth` rows of `b` to `c`.
    ///
    /// # Safety
    ///
    /// As [`Product::run`].
    unsafe fn slab(self, pool: &Pool, start: usize, depth: usize) {
        // The rows of `b` in strips as wide as a tile, one after the other as tiles
        // read them.
        let strips = self.columns.div_ceil(Self::WIDTH);
        let mut packed = vec![[0.0f32; Self::WIDTH]; strips * depth];
        for (strip, rows) in packed.chunks_exact_mut(depth).enumerate() {
            let first = strip * Self::WIDTH;
            let width = Self::WIDTH.min(self.columns - first);
            for (k, row) in rows.iter_mut().enumerate() {
                // SAFETY: the row and the columns are inside of `b`.
                let source = unsafe { self.b.add((start + k) * self.columns + first) };
                // SAFETY: `width` elements follow there, and `row` has as many.
                unsafe { std::ptr::copy_nonoverlapping(source, row.as_mut_ptr(), width) };
            }
        }
        // (As a whole: its parts alone are no `Sync`.)
        let (packed, product) = (&packed, &self);
        pool.run(self.rows.div_ceil(Self::HEIGHT), |group| {
            let first = group * Self::HEIGHT;
            let height = Self::HEIGHT.min(product.rows - first);
            let mut factors = vec![[0.0f32; Self::HEIGHT]; depth];
            for (k, column) in factors.iter_mut().enumerate() {
                for (row, factor) in column.iter_mut().enumerate().take(height) {
                    // SAFETY: the row and the column are inside of `a`.
                    *factor = unsafe { *product.a.add((first + row) * product.inner + start + k) };
                }
            }
            for (strip, rows) in packed.chunks_exact(depth).enumerate() {
                let sums = Self::tile(&factors, rows);
                let left = strip * Self::WIDTH;
                let width = Self::WIDTH.min(product.columns - left);
                for (row, sums) in sums.iter().enumerate().take(height) {
                    for (column, sum) in sums.iter().enumerate().take(width) {
                        // SAFETY: the element is inside of `c`, and in a row that
                        // only this task writes.
                        unsafe { *product.c.add((first + row) * product.columns + left + column) += sum };
                    }
                }
            }
        });
    }

    fn tile(factors: &[[f32; Self::HEIGHT]], rows: &[[f32; Self::WIDTH]]) -> [[f32; Self::WIDTH]; Self::HEIGHT] {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        fn tile(
            factors: &[[f32; Product::HEIGHT]],
            rows: &[[f32; Product::WIDTH]],
        ) -> [[f32; Product::WIDTH]; Product::HEIGHT] {
            Product::sums(factors, rows)
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `is_fused` found both features.
        let sums = unsafe { tile(factors, rows) };
        #[cfg(not(target_arch = "x86_64"))]
        let sums = Self::sums(factors, rows);
        sums
    }

    /// The sums of a tile. The loops have fixed lengths, so that compilers keep the
    /// sums in registers.
    #[inline(always)]
    fn sums(factors: &[[f32; Self::HEIGHT]], rows: &[[f32; Self::WIDTH]]) -> [[f32; Self::WIDTH]; Self::HEIGHT] {
        let mut sums = [[0.0f32; Self::WIDTH]; Self::HEIGHT];
        for (factors, row) in factors.iter().zip(rows) {
            for (sums, factor) in sums.iter_mut().zip(factors) {
                for (sum, value) in sums.iter_mut().zip(row) {
                    *sum = factor.mul_add(*value, *sum);
                }
            }
        }
        sums
    }
}

/// Apple's library for matrices, the only way to the matrix units of its
/// processors.
#[cfg(target_vendor = "apple")]
struct Accelerate;

#[cfg(target_vendor = "apple")]
impl Accelerate {
    /// `cblas_sgemm`: the order of the elements, whether `a` and `b` are transposed,
    /// the sizes, and each matrix with the length of its rows.
    fn function() -> Option<Multiply> {
        use crate::system::Library;
        use std::sync::OnceLock;
        static LIBRARY: OnceLock<Option<Library>> = OnceLock::new();
        const PATH: &str = "/System/Library/Frameworks/Accelerate.framework/Accelerate";
        let library = LIBRARY.get_or_init(|| Library::open(&[PATH]).ok()).as_ref()?;
        // SAFETY: the function has this type, and the library stays loaded.
        unsafe { library.function::<Multiply>(c"cblas_sgemm") }.ok()
    }

    /// # Safety
    ///
    /// As [`Product::run`].
    unsafe fn multiply(product: Product) -> bool {
        const ROW_MAJOR: i32 = 101;
        const AS_IT_IS: i32 = 111;
        let sizes = [product.rows, product.columns, product.inner].map(i32::try_from);
        let ([Ok(rows), Ok(columns), Ok(inner)], Some(multiply)) = (sizes, Self::function()) else { return false };
        // SAFETY: the matrices have these sizes, and their rows follow each other.
        // (The lengths of rows have to be at least one.)
        unsafe {
            let (a, b, c) = (product.a, product.b, product.c);
            multiply(
                ROW_MAJOR,
                AS_IT_IS,
                AS_IT_IS,
                rows,
                columns,
                inner,
                1.0,
                a,
                inner.max(1),
                b,
                columns,
                0.0,
                c,
                columns,
            );
        }
        true
    }
}

#[cfg(target_vendor = "apple")]
type Multiply =
    unsafe extern "C" fn(i32, i32, i32, i32, i32, i32, f32, *const f32, i32, *const f32, i32, f32, *mut f32, i32);
