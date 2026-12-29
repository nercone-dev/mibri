//! The transfer function of sRGB (IEC 61966-2-1).

use super::Texels;
use mibri_macros::function;

impl Texels {
    /// The linear value of an sRGB one.
    pub fn exact_linear(value: f32) -> f32 {
        if value <= 0.04045 { value / 12.92 } else { ((value + 0.055) / 1.055).powf(2.4) }
    }

    /// The sRGB value of a linear one from 0 to 1. It is off by three thousandths of a code
    /// of eight bits at most, for a tenth of the work that the exact function takes. (Beside
    /// the rounding to a code, Direct3D allows graphics cards a tenth.)
    #[function]
    pub(super) fn srgb_from_linear(value: f32) -> f32 {
        let half = value.sqrt();
        // x^(5/12) = x^(1/4) * x^(1/6)
        let curve = half.sqrt() * Texels::root(half, 3) * 1.055 - 0.055;
        (value <= 0.0031308).select::<f32>(value * 12.92, curve)
    }

    /// The linear value of an sRGB one from 0 to 1, to four digits. See
    /// [`exact_linear`](Self::exact_linear).
    #[function]
    pub(super) fn linear_from_srgb(value: f32) -> f32 {
        let base = (value + 0.055) / 1.055;
        // x^2.4 = x^2 * (x^2)^(1/5)
        let square = base * base;
        (value <= 0.04045).select::<f32>(value / 12.92, square * Texels::root(square, 5))
    }

    /// The linear value of the code of sRGB nearest to one from 0 to 1.
    #[function]
    pub(super) fn round_srgb(value: f32) -> f32 {
        let code = (Texels::srgb_from_linear(value) * 255.0 + 0.5).floor() * (1.0 / 255.0);
        Texels::linear_from_srgb(code)
    }

    /// The third or fifth root of a positive number, to four digits: from a
    /// third or fifth of its exponent, with one step of Halley's method.
    #[function]
    fn root(x: f32, #[constant] degree: u32) -> f32 {
        let part = 1.0 / degree as f32;
        let start = (x.bitcast::<i32>() as f32 * part + (1.0 - part) * 126.955 * 8_388_608.0) as i32;
        let r = start.bitcast::<f32>();
        let square = r * r;
        let power = if degree == 3 { square * r } else { square * square * r };
        let (less, more) = (degree as f32 - 1.0, degree as f32 + 1.0);
        r * ((power * less + x * more) / (power * more + x * less))
    }
}
