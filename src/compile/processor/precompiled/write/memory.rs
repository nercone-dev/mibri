//! Buffers, and where the lanes reach them.

use super::{Data, RustWriter};
use crate::ir::*;

/// How the lanes reach their elements. `inside` is whether the element, or all of the row, is
/// inside of the bound: nothing if there is none to ask for.
pub(super) enum Pattern {
    /// All have the same.
    Same { place: String, inside: Option<String> },
    /// They are neighbours, from this place on.
    Consecutive { place: String, inside: Option<String> },
    /// There are so many bytes from one to the next.
    Strided { place: String, bytes: u32, inside: String },
    /// Each may be anywhere.
    Scattered,
}

/// Where each lane has its element, and the mask of those that may go there.
pub(super) struct LanePlaces {
    pub places: String,
    pub mask: String,
}

impl<'a> RustWriter<'a> {
    /// Bytes between lanes that are taken for a distance, and not for a number below zero.
    const MOST_DISTANCE: u64 = 1 << 20;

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

    /// The place that the index counts from, given its parts in one lane.
    pub(super) fn displaced(address: &Address, root: &str, base: Option<&str>) -> String {
        let start = match base {
            Some(base) => format!("Memory::displaced({root}, {base}, {})", address.stride),
            None => root.to_owned(),
        };
        if address.offset == 0 { start } else { format!("{start}.wrapping_add({}usize)", address.offset) }
    }

    /// Finds out how the lanes reach a buffer, whose elements have `size` bytes.
    pub(super) fn pattern(&self, address: &Address, size: u32) -> Pattern {
        let common = |value: Option<ValueID>| match value.map(|value| self.data(value)) {
            None => Some(None),
            Some(Data::Uniform(value)) => Some(Some(value)),
            Some(_) => None,
        };
        let (Data::Uniform(root), Some(base), Some(bound)) =
            (self.root(address), common(address.base), common(address.bound))
        else {
            return Pattern::Scattered;
        };
        let (start, stride) = (Self::displaced(address, &root, base.as_deref()), address.stride);
        let place = |index: &str| format!("Memory::place({start}, {index}, {stride})");
        match self.data(address.index) {
            Data::Uniform(index) => {
                Pattern::Same { place: place(&index), inside: bound.map(|bound| format!("{index} < {bound}")) }
            }
            Data::Linear(first, 1) if stride == size => {
                let inside = bound.map(|bound| format!("Memory::has_row::<{}>({first}, {bound})", self.lanes));
                Pattern::Consecutive { place: place(&first), inside }
            }
            // (If the last lane is inside, and its index did not wrap, all are.)
            Data::Linear(first, step) if step as u64 * stride as u64 <= Self::MOST_DISTANCE => {
                let last = step as u64 * (self.lanes as u64 - 1);
                let bound = bound.map_or("(1u64 << 32)".to_owned(), |bound| format!("({bound} as u64)"));
                let inside = format!("{first} as u32 as u64 + {last} < {bound}");
                Pattern::Strided { place: place(&first), bytes: step * stride, inside }
            }
            _ => Pattern::Scattered,
        }
    }

    /// The place for each lane, and those that are active and inside.
    pub(super) fn lane_places(&self, address: &Address) -> LanePlaces {
        let index = self.row(address.index);
        let places = format!("Memory::places({}, {index}, {})", self.start(address), address.stride);
        let mask = match address.bound {
            Some(bound) => self.active_of(&format!("<u32 as NumberRows<V>>::lt_row({index}, {})", self.row(bound))),
            None => self.active_mask(),
        };
        LanePlaces { places, mask }
    }

    /// A row of the places that the index counts from. What is the same in all lanes is computed once.
    fn start(&self, address: &Address) -> String {
        let (roots, base) = match (self.root(address), address.base.map(|base| self.data(base))) {
            (Data::Uniform(root), None) => return self.same_places(&Self::displaced(address, &root, None)),
            (Data::Uniform(root), Some(Data::Uniform(base))) => {
                return self.same_places(&Self::displaced(address, &root, Some(&base)));
            }
            (Data::Uniform(root), base) => (self.same_places(&root), base),
            (Data::Varying(roots), base) => (roots, base),
            (Data::Linear(..), _) => unreachable!("only numbers of 32 bits are linear"),
        };
        let bases = match base {
            None => return format!("{roots}.map(|root| {})", Self::displaced(address, "root", None)),
            Some(Data::Uniform(base)) => self.splat(Scalar::U64, &base),
            Some(Data::Varying(bases)) => bases,
            Some(Data::Linear(..)) => unreachable!("only numbers of 32 bits are linear"),
        };
        format!("{roots}.zip({bases}, |root, base| {})", Self::displaced(address, "root", Some("base")))
    }

    /// A row with the same place in all lanes.
    pub(super) fn same_places(&self, place: &str) -> String {
        format!("<Lanes<*mut u8, {}>>::splat({place})", self.lanes)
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
        let ([element, row_element], lanes) = (Self::elements(address, scalar), self.lanes);
        // What says where memory is reached must not change after it was compared.
        let read = if self.indices.contains(&id) { "fetch" } else { "read" };
        let each = || {
            let LanePlaces { places, mask } = self.lane_places(address);
            format!("Memory::{read}_each::<{row_element}, {lanes}>({mask}, {places})")
        };
        let row = match self.pattern(address, scalar.size()) {
            Pattern::Same { place, inside } => {
                let value = match inside {
                    Some(inside) => format!("Memory::{read}_if::<{element}>({inside}, {place})"),
                    None => format!("Memory::{read}::<{element}>({place})"),
                };
                return Data::Uniform(Self::loaded(scalar, false, value));
            }
            Pattern::Consecutive { place, inside } => {
                let fast = format!("Memory::{read}_row::<{row_element}, {lanes}>({place})");
                // Without a bound only the active lanes are known to be inside.
                let active = if inside.is_some() { None } else { self.all_active() };
                Self::fast_or_slow([inside, active], &fast, &each())
            }
            Pattern::Strided { place, bytes, inside } => {
                let fast = format!("Memory::{read}_strided::<{row_element}, {lanes}>({place}, {bytes})");
                let active = if address.bound.is_some() { None } else { self.all_active() };
                Self::fast_or_slow([Some(inside), active], &fast, &each())
            }
            Pattern::Scattered => each(),
        };
        Data::Varying(Self::loaded_row(scalar, row))
    }

    pub(super) fn store(&mut self, address: &Address, value: ValueID) {
        let (scalar, lanes) = (self.kernel.scalar(value), self.lanes);
        let [element, row_element] = Self::elements(address, scalar);
        let pattern = self.pattern(address, scalar.size());
        if let (Pattern::Same { place, inside }, Some(value)) = (&pattern, self.uniform(value)) {
            let value = Self::stored(scalar, false, value);
            return self.code.line(match inside {
                Some(inside) => format!("Memory::write_if::<{element}>({inside}, {place}, {value}, context);"),
                None => format!("Memory::write::<{element}>({place}, {value});"),
            });
        }
        let row = Self::stored(scalar, true, self.row(value));
        let each = self.write_each(&row_element, &self.lane_places(address), &row);
        let text = match pattern {
            Pattern::Consecutive { place, inside } => {
                let fast = format!("Memory::write_row::<{row_element}, {lanes}>({place}, {row})");
                Self::fast_or_slow([inside, self.all_active()], &fast, &each)
            }
            Pattern::Strided { place, bytes, inside } => {
                let fast = format!("Memory::write_strided::<{row_element}, {lanes}>({place}, {bytes}, {row})");
                Self::fast_or_slow([Some(inside), self.all_active()], &fast, &each)
            }
            _ => each,
        };
        self.code.line(text + ";");
    }

    pub(super) fn write_each(&self, element: &str, LanePlaces { places, mask }: &LanePlaces, row: &str) -> String {
        format!("Memory::write_each::<{element}, {}>({mask}, {places}, {row}, context)", self.lanes)
    }

    /// A row of the kernel from an expression that reads one, which may be an `if`.
    pub(super) fn loaded_row(scalar: Scalar, row: String) -> String {
        let row = if matches!(scalar, Scalar::Bool | Scalar::F16) { format!("({{ {row} }})") } else { row };
        Self::loaded(scalar, true, row)
    }

    /// Does the usual thing if all of the conditions hold, and otherwise the
    /// slow one.
    pub(super) fn fast_or_slow(conditions: [Option<String>; 2], fast: &str, slow: &str) -> String {
        let conditions: Vec<_> = conditions.into_iter().flatten().collect();
        if conditions.is_empty() {
            return fast.to_owned();
        }
        format!("if {} {{ {fast} }} else {{ {slow} }}", conditions.join(" && "))
    }
}
