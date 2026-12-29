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

    /// The registers of a lane for a tile, one for each of its parts.
    fn tile_registers(&self, id: TileID) -> Vec<String> {
        let parts = Self::parts(&self.kernel.tiles[id.0 as usize]).len();
        (0..parts).map(|part| format!("%t{}_{part}", id.0)).collect()
    }

    pub(super) fn clear_tile(&mut self, id: TileID) {
        for register in self.tile_registers(id) {
            self.line(format!("mov.b32 {register}, 0;"));
        }
    }

    /// Loads or stores a tile.
    pub(super) fn move_tile(
        &mut self,
        id: TileID,
        place: &MemoryPlace,
        stride: ValueID,
        transposed: bool,
        is_load: bool,
    ) {
        let tile = self.kernel.tiles[id.0 as usize];
        let size = tile.scalar().size();
        let element = self.element(place, tile.scalar());
        let stride = self.value(stride);
        let index = self.invocation_index();
        let (group, quarter) = (self.register("r"), self.register("r"));
        self.line(format!("bfe.u32 {group}, {index}, 2, 3;"));
        self.line(format!("and.b32 {quarter}, {index}, 3;"));
        // Elements that are neighbours in a register, but not in memory, are
        // moved one by one, with so many bytes from one to the next.
        let are_neighbours = (tile.role == TileUse::A) != transposed;
        let step = (!are_neighbours && size < 4).then(|| {
            let (bytes, wide) = (self.register("r"), self.register("d"));
            self.line(format!("mul.lo.u32 {bytes}, {stride}, {size};"));
            self.line(format!("cvt.u64.u32 {wide}, {bytes};"));
            wide
        });
        for (register, part) in self.tile_registers(id).iter().zip(Self::parts(&tile)) {
            let (lines, within) = if transposed { (part.columns, part.rows) } else { (part.rows, part.columns) };
            let [line, within] = [lines, within].map(|[groups, quarters, first]| {
                let at = self.register("r");
                self.line(format!("mad.lo.u32 {at}, {group}, {groups}, {first};"));
                self.line(format!("mad.lo.u32 {at}, {quarter}, {quarters}, {at};"));
                at
            });
            let (bytes, address) = (self.register("d"), self.register("d"));
            self.line(format!("mad.lo.u32 {line}, {line}, {stride}, {within};"));
            self.line(format!("mul.wide.u32 {bytes}, {line}, {size};"));
            self.line(format!("add.u64 {address}, {}, {bytes};", element.base));
            self.line(format!("add.u64 {address}, {address}, {};", element.offset.unwrap_or(0)));
            let space = element.space;
            match &step {
                Some(step) => self.move_apart(space, register, &address, step, size, is_load),
                None if is_load => self.line(format!("ld.{space}.b32 {register}, [{address}];")),
                None => self.line(format!("st.{space}.b32 [{address}], {register};")),
            }
        }
    }

    /// Loads or stores the elements of a register that are `step` bytes
    /// apart, beginning at `address`, which becomes that of the last.
    fn move_apart(&mut self, space: &str, register: &str, address: &str, step: &str, size: u32, is_load: bool) {
        let bits = size * 8;
        for element in 0..4 / size {
            if element > 0 {
                self.line(format!("add.u64 {address}, {address}, {step};"));
            }
            let value = self.register("r");
            let shift = element * bits;
            if is_load {
                self.line(format!("ld.{space}.u{bits} {value}, [{address}];"));
                match element {
                    0 => self.line(format!("mov.b32 {register}, {value};")),
                    _ => self.line(format!("bfi.b32 {register}, {value}, {register}, {shift}, {bits};")),
                }
            } else {
                self.line(format!("shr.u32 {value}, {register}, {shift};"));
                self.line(format!("st.{space}.u{bits} [{address}], {value};"));
            }
        }
    }

    pub(super) fn multiply_tiles(&mut self, accumulator: TileID, a: TileID, b: TileID) {
        let [c, a, b] = [accumulator, a, b].map(|tile| self.tile_registers(tile).join(", "));
        let name = match self.kernel.tiles[accumulator.0 as usize].scalar() {
            Scalar::F32 => "m16n8k16.row.col.f32.f16.f16.f32",
            _ => "m16n8k32.row.col.s32.s8.s8.s32",
        };
        self.line(format!("mma.sync.aligned.{name} {{{c}}}, {{{a}}}, {{{b}}}, {{{c}}};"));
    }
}
