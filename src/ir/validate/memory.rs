//! Checks of variables, arrays, buffers and tiles.

use super::Validator;
use crate::ir::*;

impl Validator<'_> {
    /// Checks a load or store of a variable, or of an array if there is an
    /// index.
    pub(super) fn local(&self, id: LocalID, index: Option<ValueID>, scalar: Scalar) -> Result<(), String> {
        let local = self.kernel.locals.get(id.0 as usize).ok_or("unknown variable")?;
        if local.scalar != scalar {
            return Err(format!("a variable of {:?} is used as {scalar:?}", local.scalar));
        }
        match (index, local.length) {
            (Some(index), Some(_)) => self.expect(index, Scalar::U32),
            (None, None) => Ok(()),
            _ => Err("only arrays have an index, and they need one".to_owned()),
        }
    }

    pub(super) fn shared(&self, id: SharedID, index: ValueID, scalar: Scalar) -> Result<(), String> {
        let shared = self.kernel.shared.get(id.0 as usize).ok_or("unknown shared array")?;
        if shared.scalar != scalar {
            return Err(format!("a shared array of {:?} is used as {scalar:?}", shared.scalar));
        }
        self.expect(index, Scalar::U32)
    }

    pub(super) fn place(&self, place: &MemoryPlace, scalar: Scalar) -> Result<(), String> {
        match place {
            MemoryPlace::Buffer(address) => self.address(address),
            MemoryPlace::Shared { id, index } => self.shared(*id, *index, scalar),
        }
    }

    /// Checks memory that an atomic operation works on.
    pub(super) fn exchange(&self, place: &MemoryPlace, scalar: Scalar) -> Result<(), String> {
        match place {
            MemoryPlace::Buffer(address) => self.address(address).and_then(|()| self.writable(address)),
            MemoryPlace::Shared { id, .. } => {
                // A float can be exchanged as its bits.
                let held = self.kernel.shared.get(id.0 as usize).map(|shared| shared.scalar);
                let same_bits = held == Some(Scalar::F32) && scalar == Scalar::U32;
                self.place(place, if same_bits { Scalar::F32 } else { scalar })
            }
        }
    }

    /// Checks that a buffer may be written to. Whoever runs the kernel waits
    /// only for work that says it writes.
    pub(super) fn writable(&self, address: &Address) -> Result<(), String> {
        let Root::Parameter(index) = address.root else { return Ok(()) };
        match self.kernel.parameters.get(index as usize) {
            Some(Parameter::Buffer { access: Access::Read, .. }) => {
                Err("what a kernel writes to, or uses atomically, it has to take as `&mut [T]`, not as `&[T]`"
                    .to_owned())
            }
            _ => Ok(()),
        }
    }

    pub(super) fn address(&self, address: &Address) -> Result<(), String> {
        self.expect(address.index, Scalar::U32)?;
        if let Some(base) = address.base {
            self.expect(base, Scalar::U64)?;
        }
        if let Some(bound) = address.bound {
            self.expect(bound, Scalar::U32)?;
        }
        match address.root {
            Root::Pointer(pointer) => self.expect(pointer, Scalar::U64),
            Root::Parameter(index) => match self.kernel.parameters.get(index as usize) {
                Some(Parameter::Buffer { .. }) => Ok(()),
                _ => Err("an address names a parameter that is not a buffer".to_owned()),
            },
        }
    }

    pub(super) fn tile(&self, id: &TileID) -> Result<Tile, String> {
        self.kernel.tiles.get(id.0 as usize).copied().ok_or_else(|| "unknown tile".to_owned())
    }

    /// Checks that three tiles are those of one product.
    pub(super) fn product(&self, accumulator: &TileID, a: &TileID, b: &TileID) -> Result<(), String> {
        let (c, a, b) = (self.tile(accumulator)?, self.tile(a)?, self.tile(b)?);
        let roles = (c.role, a.role, b.role) == (TileUse::Accumulator, TileUse::A, TileUse::B);
        if !roles || a.shape != c.shape || b.shape != c.shape {
            return Err("the tiles of a product do not fit together".to_owned());
        }
        Ok(())
    }
}
