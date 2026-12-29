//! Sine and cosine, and the angle of a point.

use super::Math;
use crate::ir::Builder;
use crate::kernel::Language;
use mibri_macros::function;

impl Math {
    /// The nearest multiple of pi/2 and what is left of `x`, which is precise
    /// for `|x|` up to about 1e5. For numbers so large that nothing is left,
    /// it is zero.
    #[function]
    fn quadrant(x: f32) -> (i32, f32) {
        let n = (x * std::f32::consts::FRAC_2_PI).round_ties_even();
        let turns = n * 1.570_796_4;
        let r = if host!(Builder::with(|b| b.target().exact_fma)) {
            n.mul_add(-1.570_796_4, x)
        } else {
            // Nearly all of `x` goes away here, and what the product lost is a large part of
            // what is left.
            Language::precise(|| (x - turns) - Math::product_error(n, 1.570_796_4, turns))
        };
        let r = n.mul_add(4.371_139e-8, r);
        let r = n.mul_add(1.715_124_4e-15, r);
        // (The error of a product is no number either where `x` is very large.)
        (n as i32, (r.abs() <= 1.0).select::<f32>(r, x * 0.0))
    }

    /// Sine and cosine, up to sign and order, by the quadrant.
    #[function]
    fn turn(n: i32, r: f32) -> f32 {
        let square = r * r;
        let s = square.mul_add(-1.951_529_6e-4, 8.332_161e-3);
        let s = s.mul_add(square, -1.666_665_5e-1);
        let s = (s * square).mul_add(r, r);
        let c = square.mul_add(2.443_315_7e-5, -1.388_731_6e-3);
        let c = c.mul_add(square, 4.166_664_6e-2);
        let c = c.mul_add(square, -0.5);
        let c = c.mul_add(square, 1.0);
        let value = ((n & 1) == 0).select::<f32>(s, c);
        ((n & 2) == 0).select::<f32>(value, -value)
    }

    /// The sine of `x`.
    #[function]
    pub fn sin(x: f32) -> f32 {
        let (n, r) = Math::quadrant(x);
        // (The sums inside lose the sign of zero.)
        (x == 0.0).select::<f32>(x, Math::turn(n, r))
    }

    /// The cosine of `x`.
    #[function]
    pub fn cos(x: f32) -> f32 {
        let (n, r) = Math::quadrant(x);
        Math::turn(n + 1, r)
    }

    /// The angle of the point `(x, y)`.
    #[function]
    pub fn atan2(y: f32, x: f32) -> f32 {
        let (ay, ax) = (y.abs(), x.abs());
        let (low, high) = (ay.min(ax), ay.max(ax));
        let quotient = low / high;
        // Zero by zero and infinity by infinity have a direction too.
        let quotient = (high == 0.0).select::<f32>(0.0, quotient);
        let q = (low == f32::INFINITY).select::<f32>(1.0, quotient);
        let square = q * q;
        let p = square.mul_add(2.823_639e-3, -1.595_690_3e-2);
        let p = p.mul_add(square, 4.250_499e-2);
        let p = p.mul_add(square, -7.489_009e-2);
        let p = p.mul_add(square, 1.063_479_3e-1);
        let p = p.mul_add(square, -1.420_273_6e-1);
        let p = p.mul_add(square, 1.999_269_6e-1);
        let p = p.mul_add(square, -3.333_310_2e-1);
        let angle = (p * square).mul_add(q, q);
        let angle = (ay > ax).select::<f32>(std::f32::consts::FRAC_PI_2 - angle, angle);
        let left = x.bitcast::<u32>() >> 31 == 1;
        let angle = left.select::<f32>(std::f32::consts::PI - angle, angle);
        let below = y.bitcast::<u32>() >> 31 == 1;
        let angle = below.select::<f32>(-angle, angle);
        (y.is_nan() | x.is_nan()).select::<f32>(f32::NAN, angle)
    }
}
