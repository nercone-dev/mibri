use crate::function;
use crate::kernel::Expr;

/// Arithmetic that devices round differently, made of operations that they round
/// alike: it gives the same bits on every device.
#[derive(Debug)]
pub struct Portable;

impl Portable {
    /// How often [`Portable::recip`] doubles the digits that are right.
    const ROUNDS: u32 = 3;
    /// The sizes between which [`Portable::div`] corrects its quotient: beyond
    /// them, parts of the correction would be too small or too large for floats.
    const LEAST: f32 = 1e-18;
    const MOST: f32 = 1e18;

    /// The power of two that a number is at least as large as: `e` where the size
    /// of the number is from 2^e to below 2^(e + 1). Zero and numbers below the
    /// least normal one give -127, and infinity and NaN give 128.
    #[function]
    pub fn exponent(x: f32) -> i32 {
        ((x.to_bits() >> 23) & 0xff) as i32 - 127
    }

    /// Two to a power from -126 to 127; a power beyond is taken for the nearest of
    /// these.
    #[function]
    pub fn two(power: i32) -> f32 {
        Expr::<f32>::from_bits(((power.clamp(-126, 127) + 127) as u32) << 23)
    }

    /// One divided by a number, within two units in the last place.
    ///
    /// Numbers below the least normal one count as zero, which gives infinity.
    /// Numbers from 2^126 on give zero: GPUs have nothing smaller than their
    /// reciprocals would be.
    ///
    /// ```
    /// use mibri::prelude::*;
    /// use mibri::render::Portable;
    ///
    /// #[kernel]
    /// fn invert(values: &mut [f32]) {
    ///     let i = Grid::id().x;
    ///     values[i] = Portable::recip(values[i]);
    /// }
    ///
    /// let device = Device::new()?;
    /// let values = device.buffer_from(&[4.0f32, -0.5, 0.0])?;
    /// device.run(invert(&values), 3)?;
    /// assert_eq!(values.read()?, [0.25, -2.0, f32::INFINITY]);
    /// # Ok::<(), mibri::Error>(())
    /// ```
    #[function]
    pub fn recip(x: f32) -> f32 {
        let exponent = Self::exponent(x);
        // The digits of the number, as a number from 1 to below 2.
        let digits = Expr::<f32>::from_bits((x.to_bits() & 0x007f_ffff) | 0x3f80_0000);
        // A line that is off by a 17th at most. Each round squares what is left.
        let mut inverse = 24.0 / 17.0 - digits * (8.0 / 17.0);
        #[unroll]
        for _ in 0..Self::ROUNDS {
            inverse += inverse * (1.0 - digits * inverse);
        }
        let size = if exponent == -127 {
            f32::INFINITY
        } else if exponent >= 126 {
            0.0f32
        } else {
            inverse * Self::two(-exponent)
        };
        if x != x { x } else { size.copysign(x) }
    }

    /// A number in two parts of 12 digits each, whose sum it is: products of such
    /// parts are exact.
    #[function]
    pub fn halves(x: f32) -> (f32, f32) {
        let shifted = x * 4097.0;
        let high = shifted - (shifted - x);
        (high, x - high)
    }

    /// A number divided by another. Where the sizes of the divisor, the quotient
    /// and their product are from 1e-18 to 1e18, the result is within one unit in
    /// the last place, and exact if the quotient is a float: a number divided by
    /// itself is 1. Elsewhere it is the number times [`Portable::recip`] of the
    /// other.
    ///
    /// ```
    /// use mibri::prelude::*;
    /// use mibri::render::Portable;
    ///
    /// #[kernel]
    /// fn thirds(values: &mut [f32]) {
    ///     let i = Grid::id().x;
    ///     values[i] = Portable::div(values[i], 3.0f32);
    /// }
    ///
    /// let device = Device::new()?;
    /// let values = device.buffer_from(&[3.0f32, 123.0, 0.0])?;
    /// device.run(thirds(&values), 3)?;
    /// assert_eq!(values.read()?, [1.0, 41.0, 0.0]);
    /// # Ok::<(), mibri::Error>(())
    /// ```
    #[function]
    pub fn div(a: f32, b: f32) -> f32 {
        let inverse = Self::recip(b);
        let quotient = a * inverse;
        // What the quotient times the divisor lacks to the number, without any
        // rounding: the product, and what was rounded away from it.
        let product = quotient * b;
        let ((high, low), (other_high, other_low)) = (Self::halves(quotient), Self::halves(b));
        let rounded = ((high * other_high - product) + high * other_low + low * other_high) + low * other_low;
        let lacking = (a - product) - rounded;
        let sound = |size: Expr<f32>| size.abs().ge(Self::LEAST) & size.abs().le(Self::MOST);
        if sound(b) & sound(quotient) & sound(product) { quotient + lacking * inverse } else { quotient }
    }
}
