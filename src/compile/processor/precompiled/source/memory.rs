//! Buffers, shared memory, private arrays and tiles.

use super::{Data, LocalSlot, Reach, RustWriter, Variable};
use crate::ir::*;

impl<'a> RustWriter<'a> {
    pub(super) fn shape_text(shape: &TileShape) -> String {
        let TileShape { rows, inner, columns, a, b, accumulator } = shape;
        format!(
            "TileShape {{ rows: {rows}, inner: {inner}, columns: {columns}, a: Scalar::{a:?}, b: Scalar::{b:?}, \
             accumulator: Scalar::{accumulator:?} }}"
        )
    }

    pub(super) fn tile_text(&self, id: TileID) -> String {
        let Tile { shape, role } = &self.kernel.tiles[id.0 as usize];
        format!("Tile {{ shape: {}, role: TileUse::{role:?} }}", Self::shape_text(shape))
    }

    pub(super) fn tile(&self, id: TileID) -> String {
        format!("context.add({})", self.tiles[id.0 as usize])
    }

    /// Loads or stores a tile, with what the first lane says: all have to say the
    /// same.
    pub(super) fn move_tile(
        &mut self,
        id: TileID,
        place: &MemoryPlace,
        stride: ValueID,
        transposed: bool,
        is_load: bool,
    ) {
        let memory = match place {
            MemoryPlace::Buffer(address) => {
                let root = match address.root {
                    Root::Pointer(pointer) => format!("Memory::start({})", self.first_lane(pointer)),
                    Root::Parameter(index) => format!("p{index}"),
                };
                let base = address.base.map(|base| self.first_lane(base));
                let start = Self::displaced(address, &root, base.as_deref());
                format!("Memory::place({start}, {}, {})", self.first_lane(address.index), address.stride)
            }
            MemoryPlace::Shared { id, index } => {
                let (scalar, base) = self.shared_array(*id);
                format!("Memory::place({base}, {}, {})", self.first_lane(*index), scalar.size())
            }
        };
        let (kind, tile, stride) = (self.tile_text(id), self.tile(id), self.first_lane(stride));
        self.line(format!("Tiles::transfer({kind}, {tile}, {memory}, {stride}, {transposed}, {is_load});"));
    }

    /// `read` or, for what says where memory is reached, `fetch`.
    fn reading(&self, id: ValueID) -> &'static str {
        if self.indices.contains(&id) { "fetch" } else { "read" }
    }

    /// The address that the index counts from, given its parts in one lane.
    fn displaced(address: &Address, root: &str, base: Option<&str>) -> String {
        let start = match base {
            Some(base) => format!("Memory::displaced({root}, {base}, {})", address.stride),
            None => root.to_owned(),
        };
        if address.offset == 0 { start } else { format!("{start}.wrapping_add({}usize)", address.offset) }
    }

    /// Where a buffer starts, as a pointer or a row of them.
    fn root(&self, address: &Address) -> Data {
        match address.root {
            Root::Pointer(pointer) => match self.data(pointer) {
                Data::Uniform(start) | Data::Linear(start, _) => Data::Uniform(format!("Memory::start({start})")),
                Data::Varying(row) => Data::Varying(format!("{row}.map(Memory::start)")),
            },
            Root::Parameter(index) => Data::Uniform(format!("p{index}")),
        }
    }

    /// Bytes between lanes that are taken for a distance, and not for a number below zero.
    const MOST_STEP: u64 = 1 << 20;

    /// Finds out how the lanes reach memory.
    pub(super) fn reach(&self, address: &Address, size: u32) -> Reach {
        let common = |value: Option<ValueID>| match value.map(|value| self.data(value)) {
            None => Some(None),
            Some(Data::Uniform(value)) => Some(Some(value)),
            Some(_) => None,
        };
        let (Data::Uniform(root), Some(base), Some(bound)) =
            (self.root(address), common(address.base), common(address.bound))
        else {
            return Reach::Lanes;
        };
        let start = Self::displaced(address, &root, base.as_deref());
        let place = |index: &str| format!("Memory::place({start}, {index}, {})", address.stride);
        match self.data(address.index) {
            Data::Uniform(index) => Reach::Same(place(&index), bound.map(|bound| format!("{index} < {bound}"))),
            Data::Linear(first, 1) if address.stride == size => {
                let inside = bound.map(|bound| format!("Memory::has_row::<{}>({first}, {bound})", self.lanes));
                Reach::Row(place(&first), inside)
            }
            // (If the last lane is inside, and its index did not wrap, all are.)
            Data::Linear(first, step) if step as u64 * address.stride as u64 <= Self::MOST_STEP => {
                let last = step as u64 * (self.lanes as u64 - 1);
                let bound = bound.map_or("(1u64 << 32)".to_owned(), |bound| format!("({bound} as u64)"));
                let inside = format!("{first} as u32 as u64 + {last} < {bound}");
                Reach::Strided(place(&first), step * address.stride, Some(inside))
            }
            _ => Reach::Lanes,
        }
    }

    /// The addresses of the lanes, and the mask of those that are active and
    /// inside.
    pub(super) fn lane_places(&self, address: &Address) -> (String, String) {
        let index = self.row(address.index);
        let splat = |start: &str| format!("<Lanes<*mut u8, {}>>::splat({start})", self.lanes);
        let bases = |data: Data| match data {
            Data::Uniform(value) => self.splat(Scalar::U64, &value),
            Data::Linear(..) => unreachable!("only numbers of 32 bits are linear"),
            Data::Varying(row) => row,
        };
        let roots = |data: Data| match data {
            Data::Uniform(start) | Data::Linear(start, _) => splat(&start),
            Data::Varying(row) => row,
        };
        let start = match (self.root(address), address.base.map(|base| self.data(base))) {
            (Data::Uniform(root), None) => splat(&Self::displaced(address, &root, None)),
            (Data::Uniform(root), Some(Data::Uniform(base))) => splat(&Self::displaced(address, &root, Some(&base))),
            (root, None) => format!("{}.map(|root| {})", roots(root), Self::displaced(address, "root", None)),
            (root, Some(base)) => {
                let start = Self::displaced(address, "root", Some("base"));
                format!("{}.zip({}, |root, base| {start})", roots(root), bases(base))
            }
        };
        let places = format!("Memory::places({start}, {index}, {})", address.stride);
        let mask = match address.bound {
            Some(bound) => {
                let inside = format!("<u32 as NumberRows<V>>::lt_row({index}, {})", self.row(bound));
                self.active_of(&inside)
            }
            None => self.active_mask(),
        };
        (places, mask)
    }

    /// The places of elements of a shared array, whose index is below its length
    /// in all active lanes.
    pub(super) fn shared_places(&self, id: SharedID, index: ValueID) -> (String, String) {
        let (scalar, base) = self.shared_array(id);
        let start = format!("<Lanes<*mut u8, {}>>::splat({base})", self.lanes);
        (format!("Memory::places({start}, {}, {})", self.row(index), scalar.size()), self.active_mask())
    }

    fn shared_array(&self, id: SharedID) -> (Scalar, String) {
        (self.kernel.shared[id.0 as usize].scalar, format!("shared.add({})", self.shared[id.0 as usize]))
    }

    /// Does the usual thing if all of the conditions hold, and otherwise the
    /// slow one.
    fn fast_or_slow(conditions: [Option<String>; 2], fast: &str, slow: &str) -> String {
        let conditions: Vec<_> = conditions.into_iter().flatten().collect();
        if conditions.is_empty() {
            return fast.to_owned();
        }
        format!("if {} {{ {fast} }} else {{ {slow} }}", conditions.join(" && "))
    }

    /// What was read as a value of the kernel: a flag becomes a `bool` or a mask.
    pub(super) fn seen(scalar: Scalar, is_row: bool, value: String) -> String {
        match (scalar, is_row) {
            (Scalar::Bool, true) => format!("Mask::from_flags({value})"),
            (Scalar::F16, true) => format!("V::halves_to_f32({value})"),
            (Scalar::Bool, false) => format!("({value} != 0)"),
            _ => value,
        }
    }

    /// The other way round.
    pub(super) fn stored(scalar: Scalar, is_row: bool, value: String) -> String {
        match (scalar, is_row) {
            (Scalar::Bool, true) => format!("{value}.flags()"),
            (Scalar::F16, true) => format!("V::f32_to_halves({value})"),
            (Scalar::Bool, false) => format!("({value} as u8)"),
            _ => value,
        }
    }

    /// The types of an element in one lane and in a row. A buffer is aligned, but a pointer
    /// may lead anywhere.
    fn elements(address: &Address, scalar: Scalar) -> [String; 2] {
        [Self::element(scalar), Self::row_element(scalar)].map(|element| match address.root {
            Root::Pointer(_) if scalar.size() > 1 => format!("Anywhere<{element}>"),
            _ => element.to_owned(),
        })
    }

    pub(super) fn load(&self, id: ValueID, address: &Address, scalar: Scalar) -> Data {
        let ([element, row_element], read) = (Self::elements(address, scalar), self.reading(id));
        let each = || {
            let (places, mask) = self.lane_places(address);
            format!("Memory::{read}_each::<{row_element}, {}>({mask}, {places})", self.lanes)
        };
        let row = match self.reach(address, scalar.size()) {
            Reach::Same(place, inside) => {
                let value = match inside {
                    Some(inside) => format!("Memory::{read}_if::<{element}>({inside}, {place})"),
                    None => format!("Memory::{read}::<{element}>({place})"),
                };
                return Data::Uniform(Self::seen(scalar, false, value));
            }
            Reach::Row(place, inside) => {
                let fast = format!("Memory::{read}_row::<{row_element}, {}>({place})", self.lanes);
                // Without a bound only the active lanes are known to be inside.
                let active = if inside.is_some() { None } else { self.all_active() };
                Self::fast_or_slow([inside, active], &fast, &each())
            }
            Reach::Strided(place, bytes, inside) => {
                let fast = format!("Memory::{read}_strided::<{row_element}, {}>({place}, {bytes})", self.lanes);
                let active = if address.bound.is_some() { None } else { self.all_active() };
                Self::fast_or_slow([inside, active], &fast, &each())
            }
            Reach::Lanes => each(),
        };
        let row = if matches!(scalar, Scalar::Bool | Scalar::F16) { format!("({{ {row} }})") } else { row };
        Data::Varying(Self::seen(scalar, true, row))
    }

    fn write_each(&self, element: &str, (places, mask): (String, String), value: &str) -> String {
        format!("Memory::write_each::<{element}, {}>({mask}, {places}, {value}, context)", self.lanes)
    }

    pub(super) fn store(&mut self, address: &Address, value: ValueID) {
        let scalar = self.kernel.scalar(value);
        let [element, row_element] = Self::elements(address, scalar);
        let reach = self.reach(address, scalar.size());
        if let (Reach::Same(place, inside), Some(value)) = (&reach, self.uniform(value)) {
            let value = Self::stored(scalar, false, value);
            return self.line(match inside {
                Some(inside) => format!("Memory::write_if::<{element}>({inside}, {place}, {value}, context);"),
                None => format!("Memory::write::<{element}>({place}, {value});"),
            });
        }
        let row = Self::stored(scalar, true, self.row(value));
        let each = self.write_each(&row_element, self.lane_places(address), &row);
        let text = match reach {
            Reach::Row(place, inside) => {
                let fast = format!("Memory::write_row::<{row_element}, {}>({place}, {row})", self.lanes);
                Self::fast_or_slow([inside, self.all_active()], &fast, &each)
            }
            Reach::Strided(place, bytes, inside) => {
                let lanes = self.lanes;
                let fast = format!("Memory::write_strided::<{row_element}, {lanes}>({place}, {bytes}, {row})");
                Self::fast_or_slow([inside, self.all_active()], &fast, &each)
            }
            _ => each,
        };
        self.line(text + ";");
    }

    pub(super) fn load_shared(&self, id: SharedID, index: ValueID) -> Data {
        let (scalar, base) = self.shared_array(id);
        let (element, row_element) = (Self::element(scalar), Self::row_element(scalar));
        let each = || {
            let (places, mask) = self.shared_places(id, index);
            format!("Memory::read_each::<{row_element}, {}>({mask}, {places})", self.lanes)
        };
        let row = match self.data(index) {
            Data::Uniform(index) => {
                let value = format!("Memory::read::<{element}>(Memory::place({base}, {index}, {}))", scalar.size());
                return Data::Uniform(Self::seen(scalar, false, value));
            }
            Data::Linear(first, 1) => {
                let place = format!("Memory::place({base}, {first}, {})", scalar.size());
                let fast = format!("Memory::read_row::<{row_element}, {}>({place})", self.lanes);
                Self::fast_or_slow([self.all_active(), None], &fast, &each())
            }
            _ => each(),
        };
        let row = if matches!(scalar, Scalar::Bool | Scalar::F16) { format!("({{ {row} }})") } else { row };
        Data::Varying(Self::seen(scalar, true, row))
    }

    pub(super) fn store_shared(&mut self, id: SharedID, index: ValueID, value: ValueID) {
        let (scalar, base) = self.shared_array(id);
        let (element, row_element) = (Self::element(scalar), Self::row_element(scalar));
        let data = self.data(index);
        if let (Data::Uniform(index), Some(value)) = (&data, self.uniform(value)) {
            let value = Self::stored(scalar, false, value);
            let place = format!("Memory::place({base}, {index}, {})", scalar.size());
            return self.line(format!("Memory::write::<{element}>({place}, {value});"));
        }
        let row = Self::stored(scalar, true, self.row(value));
        let each = self.write_each(row_element, self.shared_places(id, index), &row);
        let text = match data {
            Data::Linear(first, 1) => {
                let place = format!("Memory::place({base}, {first}, {})", scalar.size());
                let fast = format!("Memory::write_row::<{row_element}, {}>({place}, {row})", self.lanes);
                Self::fast_or_slow([self.all_active(), None], &fast, &each)
            }
            _ => each,
        };
        self.line(text + ";");
    }

    /// The place of a row of a private array, or of the element of each lane.
    fn private(&self, id: LocalID, offset: u32, index: ValueID) -> Result<String, (String, String)> {
        let size = Self::lane_size(self.kernel.locals[id.0 as usize].scalar);
        let stride = size * self.lanes;
        if let Some(index) = self.uniform(index) {
            return Ok(format!("Memory::place(context.add({offset}), {index}, {stride})"));
        }
        let start =
            format!("Mask::<{}>::count(0, {size}).map(|lane| context.add({offset} + lane as usize))", self.lanes);
        Err((format!("Memory::places({start}, {}, {stride})", self.row(index)), self.active_mask()))
    }

    /// (Elements of private arrays are what lanes hold.)
    pub(super) fn load_local(&self, id: LocalID, index: Option<ValueID>) -> Data {
        let offset = match &self.locals[id.0 as usize] {
            LocalSlot::Variable(Variable { name, held }) => {
                return if held.is_row { Data::Varying(name.clone()) } else { Data::Uniform(name.clone()) };
            }
            LocalSlot::Array(offset) => *offset,
        };
        let Some(index) = index else { unreachable!("the validator checked that arrays are indexed") };
        let held = Self::lane_type(self.kernel.locals[id.0 as usize].scalar);
        Data::Varying(match self.private(id, offset, index) {
            Ok(row) => format!("Memory::read_row::<{held}, {}>({row})", self.lanes),
            Err((places, mask)) => format!("Memory::read_each::<{held}, {}>({mask}, {places})", self.lanes),
        })
    }

    /// `whole` says that lanes which are not active have no use for the
    /// variable.
    pub(super) fn store_local(&mut self, id: LocalID, index: Option<ValueID>, value: ValueID, whole: bool) {
        let offset = match &self.locals[id.0 as usize] {
            LocalSlot::Variable(variable) => {
                let variable = variable.clone();
                let new = if !variable.held.is_row {
                    self.leading(value)
                } else {
                    let new = self.row(value);
                    match &self.active {
                        Some(active) if !whole => format!("V::select({}, {new}, {})", active.name, variable.name),
                        _ => new,
                    }
                };
                return self.assign(&variable, &new);
            }
            LocalSlot::Array(offset) => *offset,
        };
        let Some(index) = index else { unreachable!("the validator checked that arrays are indexed") };
        let held = Self::lane_type(self.kernel.locals[id.0 as usize].scalar);
        let (lanes, value) = (self.lanes, self.row(value));
        let text = match self.private(id, offset, index) {
            Ok(row) => {
                let new = match &self.active {
                    Some(active) => {
                        format!("V::select({}, {value}, Memory::read_row::<{held}, {lanes}>({row}))", active.name)
                    }
                    None => value,
                };
                format!("Memory::write_row::<{held}, {lanes}>({row}, {new});")
            }
            Err((places, mask)) => {
                format!("Memory::write_each::<{held}, {lanes}>({mask}, {places}, {value}, context);")
            }
        };
        self.line(text);
    }
}
