//! Matrix units.

use super::PTXWriter;
use crate::ir::*;

/// Where the elements in a register are in a tile.
#[derive(Clone, Copy)]
pub(super) struct TilePart {
    rows: [u32; 3],
    columns: [u32; 3],
}

impl<'a> PTXWriter<'a> {
    /// The products `mma.sync` computes.
    pub fn tiles(architecture: u32) -> Vec<TileShape> {
        if architecture < 80 {
            return Vec::new();
        }
        let shape = |inner, a, accumulator| TileShape { rows: 16, inner, columns: 8, a, b: a, accumulator };
        vec![shape(16, Scalar::F16, Scalar::F32), shape(32, Scalar::I8, Scalar::I32)]
    }

    /// What the registers of a lane hold of a tile. With `g` and `q` the lane
    /// divided by four and the rest, a register starts at row
    /// `g * rows[0] + q * rows[1] + rows[2]`, and the same with columns.
    pub(super) fn parts(tile: &Tile) -> Vec<TilePart> {
        // Factors fill their registers: two halves, or four bytes.
        let many = 4 / tile.scalar().size();
        match tile.role {
            TileUse::A => [(0, 0), (8, 0), (0, 4 * many), (8, 4 * many)]
                .map(|(row, column)| TilePart { rows: [1, 0, row], columns: [0, many, column] })
                .to_vec(),
            TileUse::B => [0, 4 * many].map(|row| TilePart { rows: [0, many, row], columns: [1, 0, 0] }).to_vec(),
            TileUse::Accumulator => [(0, 0), (0, 1), (8, 0), (8, 1)]
                .map(|(row, column)| TilePart { rows: [1, 0, row], columns: [0, 2, column] })
                .to_vec(),
        }
    }

    pub(super) fn clear_tile(&mut self, id: TileID) {
        let tile = self.kernel.tiles[id.0 as usize];
        for part in 0..Self::parts(&tile).len() {
            self.line(format!("mov.b32 %t{}_{part}, 0;", id.0));
        }
    }

    pub(super) fn multiply_tiles(&mut self, accumulator: TileID, a: TileID, b: TileID) {
        let list = |tile: TileID| {
            let parts = Self::parts(&self.kernel.tiles[tile.0 as usize]).len();
            let names: Vec<_> = (0..parts).map(|part| format!("%t{}_{part}", tile.0)).collect();
            names.join(", ")
        };
        let (c, a, b) = (list(accumulator), list(a), list(b));
        let name = match self.kernel.tiles[accumulator.0 as usize].scalar() {
            Scalar::F32 => "m16n8k16.row.col.f32.f16.f16.f32",
            _ => "m16n8k32.row.col.s32.s8.s8.s32",
        };
        self.line(format!("mma.sync.aligned.{name} {{{c}}}, {{{a}}}, {{{b}}}, {{{c}}};"));
    }

    /// Loads or stores a tile.
    pub(super) fn move_tile(&mut self, id: TileID, place: &MemoryPlace, stride: ValueID, transposed: bool, load: bool) {
        let tile = self.kernel.tiles[id.0 as usize];
        let size = tile.scalar().size();
        let (space, base) = match place {
            MemoryPlace::Buffer(address) => ("global", self.place(address).0),
            MemoryPlace::Shared { id, index } => ("shared", self.element(&format!("s{}", id.0), *index, tile.scalar())),
        };
        let stride = self.value(stride);
        let index = self.index();
        let (group, quarter) = (self.register("r"), self.register("r"));
        self.line(format!("bfe.u32 {group}, {index}, 2, 3;"));
        self.line(format!("and.b32 {quarter}, {index}, 3;"));
        // Bytes from element to element of a register.
        let along = (tile.role == TileUse::A) != transposed;
        // What is not made of whole words has to be put together.
        let step = (!along && size < 4).then(|| {
            let (bytes, wide) = (self.register("r"), self.register("d"));
            self.line(format!("mul.lo.u32 {bytes}, {stride}, {size};"));
            self.line(format!("cvt.u64.u32 {wide}, {bytes};"));
            wide
        });
        for (number, part) in Self::parts(&tile).into_iter().enumerate() {
            let register = format!("%t{}_{number}", id.0);
            let (lines, within) = if transposed { (part.columns, part.rows) } else { (part.rows, part.columns) };
            let mut position = |[groups, quarters, more]: [u32; 3]| {
                let at = self.register("r");
                self.line(format!("mad.lo.u32 {at}, {group}, {groups}, {more};"));
                self.line(format!("mad.lo.u32 {at}, {quarter}, {quarters}, {at};"));
                at
            };
            let (line, within) = (position(lines), position(within));
            let (bytes, first) = (self.register("d"), self.register("d"));
            self.line(format!("mad.lo.u32 {line}, {line}, {stride}, {within};"));
            self.line(format!("mul.wide.u32 {bytes}, {line}, {size};"));
            let (start, offset) = base.split_once('+').unwrap_or((&base, "0"));
            self.line(format!("add.u64 {first}, {start}, {bytes};"));
            self.line(format!("add.u64 {first}, {first}, {offset};"));
            match &step {
                // An element of a sum, or neighbours: whole words.
                None => {
                    let line = if load {
                        format!("ld.{space}.b32 {register}, [{first}];")
                    } else {
                        format!("st.{space}.b32 [{first}], {register};")
                    };
                    self.line(line);
                }
                Some(step) => self.move_apart(space, &register, &first, step, size, load),
            }
        }
    }

    /// Loads or stores the elements of a register that are `step` bytes
    /// apart, beginning at `place`, which becomes the end.
    fn move_apart(&mut self, space: &str, register: &str, place: &str, step: &str, size: u32, load: bool) {
        let bits = size * 8;
        for element in 0..4 / size {
            if element > 0 {
                self.line(format!("add.u64 {place}, {place}, {step};"));
            }
            let value = self.register("r");
            let shift = element * bits;
            if load {
                self.line(format!("ld.{space}.u{bits} {value}, [{place}];"));
                match element {
                    0 => self.line(format!("mov.b32 {register}, {value};")),
                    _ => self.line(format!("bfi.b32 {register}, {value}, {register}, {shift}, {bits};")),
                }
            } else {
                self.line(format!("shr.u32 {value}, {register}, {shift};"));
                self.line(format!("st.{space}.u{bits} [{place}], {value};"));
            }
        }
    }
}
