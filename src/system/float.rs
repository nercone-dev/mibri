//! How the processor rounds.

/// How the processor computes with floats, while this exists: rounding to the
/// nearest, with subnormal numbers, as Rust and kernels expect. Programs that
/// work with sound, for example, may have told their threads otherwise.
pub(crate) struct FloatMode {
    before: Control,
}

/// What the control register of a thread holds.
#[cfg(target_arch = "aarch64")]
type Control = u64;
#[cfg(not(target_arch = "aarch64"))]
type Control = u32;

impl FloatMode {
    /// No exceptions that end the program, and nothing else.
    const USUAL: Control = if cfg!(target_arch = "aarch64") { 0 } else { 0x1f80 };

    pub fn usual() -> Self {
        let before = Self::read();
        if before != Self::USUAL {
            Self::write(Self::USUAL);
        }
        Self { before }
    }

    fn read() -> Control {
        #[allow(unused_mut)]
        let mut control = Self::USUAL;
        // SAFETY: reading the register changes nothing.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!("mrs {}, fpcr", out(reg) control, options(nomem, nostack, preserves_flags));
        }
        // SAFETY: as above; the instruction writes the four bytes.
        #[cfg(any(target_arch = "x86_64", all(target_arch = "x86", target_feature = "sse")))]
        unsafe {
            std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut control, options(nostack, preserves_flags));
        }
        control
    }

    fn write(control: Control) {
        // SAFETY: the value is the usual one, or was read from the register.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!("msr fpcr, {}", in(reg) control, options(nomem, nostack, preserves_flags));
        }
        // SAFETY: as above.
        #[cfg(any(target_arch = "x86_64", all(target_arch = "x86", target_feature = "sse")))]
        unsafe {
            std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const control, options(nostack, preserves_flags, readonly));
        }
        // (Other processors start with the usual mode, and few programs change it.)
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "x86", target_feature = "sse")
        )))]
        let _ = control;
    }
}

impl Drop for FloatMode {
    fn drop(&mut self) {
        // (On x86 this also takes back the flags of what happened meanwhile.)
        if Self::read() != self.before {
            Self::write(self.before);
        }
    }
}
