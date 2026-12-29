//! How elements are in memory, and how lanes hold them.

/// How an element is in memory, and how a lane holds it.
pub trait Element: Copy {
    type Held: Copy + Default;

    fn held(self) -> Self::Held;
    fn stored(value: Self::Held) -> Self;
}

macro_rules! plain {
    ($($type:ty),*) => {
        $(
            impl Element for $type {
                type Held = Self;

                #[inline(always)]
                fn held(self) -> Self {
                    self
                }

                #[inline(always)]
                fn stored(value: Self) -> Self {
                    value
                }
            }
        )*
    };
}

plain!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);

/// A `bool`, of which one bit counts: shared memory that nobody wrote to can
/// hold any byte.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Flag(u8);

impl Element for Flag {
    type Held = u8;

    #[inline(always)]
    fn held(self) -> u8 {
        self.0 & 1
    }

    #[inline(always)]
    fn stored(value: u8) -> Self {
        Self(value & 1)
    }
}

/// An element that does not have to lie at a multiple of its size, as what a kernel reaches
/// through a pointer.
#[derive(Clone, Copy)]
#[repr(C, packed)]
pub struct Anywhere<E>(E);

impl<E: Element> Element for Anywhere<E> {
    type Held = E::Held;

    #[inline(always)]
    fn held(self) -> E::Held {
        // (A copy: there are no references to fields that are not aligned.)
        let Self(element) = self;
        element.held()
    }

    #[inline(always)]
    fn stored(value: E::Held) -> Self {
        Self(E::stored(value))
    }
}

/// An `f16`, which is computed with as `f32`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Half(pub u16);

impl Half {
    /// The bits of the largest finite half.
    const MAX: u32 = 0x7bff;

    /// The nearest half, ties to even.
    #[inline(always)]
    pub fn nearest(value: f32) -> Self {
        let bits = value.to_bits();
        let magnitude = bits & 0x7fff_ffff;
        // Subnormal: adding 0.5 leaves the wanted bits at the end of the sum.
        let subnormal = (f32::from_bits(magnitude) + 0.5).to_bits().wrapping_sub(0.5f32.to_bits());
        // Normal: the exponent gets smaller by 112, and the rest is rounded.
        let normal = magnitude.wrapping_add(0xc800_0fff).wrapping_add((magnitude >> 13) & 1) >> 13;
        let finite = if magnitude < 113 << 23 { subnormal } else { normal };
        // The upper bits of a NaN are kept. If they are zero it needs another.
        let payload = (magnitude >> 13) & 0x03ff;
        let payload = if payload == 0 { 0x0200 } else { payload };
        let special = if magnitude > f32::INFINITY.to_bits() { 0x7c00 | payload } else { 0x7c00 };
        let half = if magnitude < 0x4780_0000 { finite } else { special };
        Self((half | (bits >> 16 & 0x8000)) as u16)
    }

    #[inline(always)]
    pub fn single(self) -> f32 {
        let magnitude = self.0 as u32 & 0x7fff;
        // The exponent is 112 too small, also for subnormal halves.
        let scaled = f32::from_bits(magnitude << 13) * f32::from_bits(0x7780_0000);
        let exponent = if magnitude > Self::MAX { f32::INFINITY.to_bits() } else { 0 };
        f32::from_bits(scaled.to_bits() | exponent | (self.0 as u32 & 0x8000) << 16)
    }

    /// A single with no more digits than a half has.
    #[inline(always)]
    pub fn round(value: f32) -> f32 {
        Self::nearest(value).single()
    }

    /// The same for a double, which is rounded only once: the last bit of the
    /// single between them keeps that something was lost.
    #[inline(always)]
    pub fn round_double(value: f64) -> f32 {
        let near = value as f32;
        let (size, whole) = ((near as f64).abs(), value.abs());
        let bits = near.to_bits();
        let bits = if size > whole { bits.wrapping_sub(1) | 1 } else { bits | (size < whole) as u32 };
        Self::round(f32::from_bits(bits))
    }

    /// The half that a `U16` or `I16` has the bits of, as a lane holds it.
    #[inline(always)]
    pub fn from_word(bits: u16) -> f32 {
        Self(bits).single()
    }

    /// The bits of the nearest half.
    #[inline(always)]
    pub fn to_word(value: f32) -> u16 {
        Self::nearest(value).0
    }
}

impl Element for Half {
    type Held = f32;

    #[inline(always)]
    fn held(self) -> f32 {
        self.single()
    }

    #[inline(always)]
    fn stored(value: f32) -> Self {
        Self::nearest(value)
    }
}
