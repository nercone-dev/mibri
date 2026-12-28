//! Memory for lanes that must not touch any.

/// Where such lanes read instead.
#[repr(align(64))]
pub(super) struct Nothing([u8; 64]);

impl Nothing {
    #[inline(always)]
    pub(super) fn place() -> *const u8 {
        static NOTHING: Nothing = Nothing([0; 64]);
        NOTHING.0.as_ptr()
    }
}
