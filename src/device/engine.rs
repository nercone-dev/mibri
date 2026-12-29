//! The ways a kernel gets to run, and which of them a device takes.

use std::fmt;

/// A way for kernels to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Engine {
    /// Compiled together with the program ([`Precompiler`](crate::Precompiler)).
    Precompiled,
    /// Compiled while the program runs.
    JIT,
    /// Gone through step by step. Only processors do this.
    Interpreter,
}

impl Engine {
    /// All of them, the best first.
    pub const ALL: [Self; 3] = [Self::Precompiled, Self::JIT, Self::Interpreter];
}

impl fmt::Display for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Precompiled => "precompiled",
            Self::JIT => "JIT",
            Self::Interpreter => "interpreter",
        })
    }
}

/// The engines that a device may use. It takes the best of them for each kernel,
/// and refuses kernels that none of them can run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Engines {
    /// Whether [`Engine::Precompiled`] is allowed.
    pub precompiled: bool,
    /// Whether [`Engine::JIT`] is allowed.
    pub jit: bool,
    /// Whether [`Engine::Interpreter`] is allowed.
    pub interpreter: bool,
}

impl Engines {
    /// Every engine.
    pub const ALL: Self = Self { precompiled: true, jit: true, interpreter: true };
    /// No engine. A device that is opened with this runs nothing.
    pub const NONE: Self = Self { precompiled: false, jit: false, interpreter: false };

    /// One of them, and no other in its place: to find kernels that a build script
    /// does not know ([`Engine::Precompiled`]), or to compare engines.
    pub const fn only(engine: Engine) -> Self {
        match engine {
            Engine::Precompiled => Self { precompiled: true, ..Self::NONE },
            Engine::JIT => Self { jit: true, ..Self::NONE },
            Engine::Interpreter => Self { interpreter: true, ..Self::NONE },
        }
    }

    /// Whether this one is allowed.
    pub const fn contains(self, engine: Engine) -> bool {
        match engine {
            Engine::Precompiled => self.precompiled,
            Engine::JIT => self.jit,
            Engine::Interpreter => self.interpreter,
        }
    }
}

/// All of them.
impl Default for Engines {
    fn default() -> Self {
        Self::ALL
    }
}

/// Such as "precompiled or JIT".
impl fmt::Display for Engines {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut is_first = true;
        for engine in Engine::ALL.into_iter().filter(|engine| self.contains(*engine)) {
            let before = if is_first { "" } else { " or " };
            write!(f, "{before}{engine}")?;
            is_first = false;
        }
        if is_first { f.write_str("none") } else { Ok(()) }
    }
}
