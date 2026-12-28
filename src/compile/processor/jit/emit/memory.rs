//! Buffers, shared memory, private arrays and tiles.

use super::{Data, Emitter, LocalSlot, Reach};
use crate::compile::processor::nothing::Nothing;
use crate::compile::processor::tile::ProcessorTile;
use crate::ir::*;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{InstBuilder, Type, Value, types};

impl<'a, 'b> Emitter<'a, 'b> {
    pub(super) fn tile(&mut self, id: TileID) -> Value {
        self.b.ins().iadd_imm_s(self.context, self.tiles[id.0 as usize] as i64)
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
        let kind = &self.kernel.tiles[id.0 as usize];
        let memory = match place {
            MemoryPlace::Buffer(address) => {
                let root = match address.root {
                    Root::Pointer(pointer) => self.first_lane(pointer),
                    Root::Parameter(_) => match self.root(address) {
                        Data::Uniform(value) => value,
                        _ => unreachable!("a parameter is the same in all lanes"),
                    },
                };
                let base = address.base.map(|base| self.first_lane(base));
                let index = self.first_lane(address.index);
                self.element(address, root, base, index)
            }
            MemoryPlace::Shared { id, index } => {
                let (scalar, base) = self.shared_array(*id);
                let index = self.first_lane(*index);
                self.array_element(base, index, scalar.size())
            }
        };
        let stride = self.first_lane(stride);
        let stride = self.b.ins().uextend(types::I64, stride);
        let tile = self.tile(id);
        self.call_host(
            ProcessorTile::transfer(kind, is_load, transposed) as *const () as usize,
            &[tile, memory, stride],
            types::I64,
        );
    }

    /// The type of an element in memory, and the vector it becomes part of.
    fn memory_type(scalar: Scalar) -> Type {
        match scalar {
            Scalar::Bool | Scalar::I8 | Scalar::U8 => types::I8,
            Scalar::I16 | Scalar::U16 | Scalar::F16 => types::I16,
            Scalar::I32 | Scalar::U32 => types::I32,
            Scalar::F32 => types::F32,
            Scalar::I64 | Scalar::U64 => types::I64,
            Scalar::F64 => types::F64,
        }
    }

    /// Loads an element as [`Self::scalar_type`] says, but halves as their
    /// bits in 32. Of a `bool` one bit counts: shared memory that nobody wrote
    /// to can hold any byte, and all of the bits of a mask have to be equal.
    fn load_raw(&mut self, scalar: Scalar, address: Value) -> Value {
        let flags = Self::flags();
        match scalar {
            Scalar::Bool => {
                let byte = self.b.ins().load(types::I8, flags, address, 0);
                self.b.ins().band_imm_s(byte, 1)
            }
            Scalar::I8 => self.b.ins().sload8(types::I32, flags, address, 0),
            Scalar::U8 => self.b.ins().uload8(types::I32, flags, address, 0),
            Scalar::I16 => self.b.ins().sload16(types::I32, flags, address, 0),
            Scalar::U16 | Scalar::F16 => self.b.ins().uload16(types::I32, flags, address, 0),
            _ => self.b.ins().load(Self::memory_type(scalar), flags, address, 0),
        }
    }

    fn store_raw(&mut self, scalar: Scalar, value: Value, address: Value) {
        let flags = Self::flags();
        match scalar.size() {
            1 if scalar != Scalar::Bool => self.b.ins().istore8(flags, value, address, 0),
            2 => self.b.ins().istore16(flags, value, address, 0),
            _ => self.b.ins().store(flags, value, address, 0),
        };
    }

    pub(super) fn load_scalar(&mut self, scalar: Scalar, address: Value) -> Value {
        let raw = self.load_raw(scalar, address);
        if scalar == Scalar::F16 { self.scalar_from_half(raw) } else { raw }
    }

    fn store_scalar(&mut self, scalar: Scalar, value: Value, address: Value) {
        let value = if scalar == Scalar::F16 { self.half_from_scalar(value) } else { value };
        self.store_raw(scalar, value, address);
    }

    /// One element per lane from the addresses.
    fn load_lanes(&mut self, scalar: Scalar, addresses: &[Value]) -> Vec<Value> {
        if scalar == Scalar::Bool {
            let lanes: Vec<_> = addresses
                .iter()
                .map(|address| {
                    let byte = self.b.ins().uload8(types::I32, Self::flags(), *address, 0);
                    let bit = self.b.ins().band_imm_s(byte, 1);
                    self.b.ins().ineg(bit)
                })
                .collect();
            return self.gather(scalar, &lanes);
        }
        let lanes: Vec<_> = addresses.iter().map(|address| self.load_raw(scalar, *address)).collect();
        if scalar == Scalar::F16 {
            let bits = self.gather(Scalar::U32, &lanes);
            return bits.into_iter().map(|part| self.halves_to_floats(part)).collect();
        }
        self.gather(scalar, &lanes)
    }

    fn store_lanes(&mut self, scalar: Scalar, parts: &[Value], addresses: &[Value]) {
        let parts = self.stored(scalar, parts);
        let held = if scalar == Scalar::F16 { Scalar::U16 } else { scalar };
        for (lane, address) in (0..).zip(addresses) {
            let value = self.lane(held, &parts, lane);
            if scalar == Scalar::Bool {
                let bit = self.b.ins().band_imm_s(value, 1);
                self.b.ins().istore8(Self::flags(), bit, *address, 0);
            } else {
                self.store_raw(held, value, *address);
            }
        }
    }

    /// Halves as their bits, everything else as it is.
    fn stored(&mut self, scalar: Scalar, parts: &[Value]) -> Vec<Value> {
        if scalar == Scalar::F16 {
            parts.iter().map(|part| self.halves_from_floats(*part)).collect()
        } else {
            parts.to_vec()
        }
    }

    /// Neighbouring elements, one per lane.
    fn load_row(&mut self, scalar: Scalar, address: Value) -> Vec<Value> {
        let flags = Self::flags();
        match scalar {
            Scalar::Bool => {
                let addresses: Vec<_> = (0..self.lanes).map(|i| self.b.ins().iadd_imm_s(address, i as i64)).collect();
                self.load_lanes(scalar, &addresses)
            }
            Scalar::I8 | Scalar::U8 => {
                let mut out = Vec::new();
                for start in (0..self.lanes).step_by(8) {
                    // Four lanes must not read eight bytes.
                    let bytes = if self.lanes >= 8 {
                        let bytes = self.b.ins().load(types::I64, flags, address, start as i32);
                        self.b.ins().scalar_to_vector(types::I64X2, bytes)
                    } else {
                        let bytes = self.b.ins().load(types::I32, flags, address, 0);
                        self.b.ins().scalar_to_vector(types::I32X4, bytes)
                    };
                    let bytes = self.retype(bytes, types::I8X16);
                    let signed = scalar == Scalar::I8;
                    let halves = if signed { self.b.ins().swiden_low(bytes) } else { self.b.ins().uwiden_low(bytes) };
                    out.push(if signed { self.b.ins().swiden_low(halves) } else { self.b.ins().uwiden_low(halves) });
                    if self.lanes >= 8 {
                        out.push(if signed {
                            self.b.ins().swiden_high(halves)
                        } else {
                            self.b.ins().uwiden_high(halves)
                        });
                    }
                }
                out
            }
            Scalar::I16 | Scalar::U16 | Scalar::F16 => (0..self.lanes / 4)
                .map(|part| {
                    let offset = part as i32 * 8;
                    if scalar == Scalar::I16 {
                        return self.b.ins().sload16x4(flags, address, offset);
                    }
                    let bits = self.b.ins().uload16x4(flags, address, offset);
                    if scalar == Scalar::F16 { self.halves_to_floats(bits) } else { bits }
                })
                .collect(),
            _ => (0..self.parts(scalar))
                .map(|part| self.b.ins().load(Self::vector_type(scalar), flags, address, part as i32 * 16))
                .collect(),
        }
    }

    fn store_row(&mut self, scalar: Scalar, parts: &[Value], address: Value) {
        let flags = Self::flags();
        if scalar == Scalar::Bool {
            let addresses: Vec<_> = (0..self.lanes).map(|i| self.b.ins().iadd_imm_s(address, i as i64)).collect();
            return self.store_lanes(scalar, parts, &addresses);
        }
        let parts = self.stored(scalar, parts);
        if scalar.size() >= 4 {
            for (part, value) in (0..).zip(&parts) {
                self.b.ins().store(flags, *value, address, part * 16);
            }
            return;
        }
        // The values fit, so saturating changes none of them.
        let signed = scalar.is_signed();
        let mut offset = 0;
        for pair in parts.chunks(2) {
            let (low, high) = (pair[0], pair[pair.len() - 1]);
            let mut row = if signed { self.b.ins().snarrow(low, high) } else { self.b.ins().unarrow(low, high) };
            let mut bytes = pair.len() as i32 * 8;
            if scalar.size() == 1 {
                row = if signed { self.b.ins().snarrow(row, row) } else { self.b.ins().unarrow(row, row) };
                bytes /= 2;
            }
            match bytes {
                16 => {
                    self.b.ins().store(flags, row, address, offset);
                }
                8 => {
                    let row = self.retype(row, types::I64X2);
                    let low = self.b.ins().extractlane(row, 0);
                    self.b.ins().store(flags, low, address, offset);
                }
                _ => {
                    let row = self.retype(row, types::I32X4);
                    let low = self.b.ins().extractlane(row, 0);
                    self.b.ins().store(flags, low, address, offset);
                }
            }
            offset += bytes;
        }
    }

    /// The address that the index counts from, given its parts in one lane.
    fn displaced(&mut self, address: &Address, root: Value, base: Option<Value>) -> Value {
        let mut start = root;
        if let Some(base) = base {
            let bytes = self.b.ins().imul_imm_s(base, address.stride as i64);
            start = self.b.ins().iadd(start, bytes);
        }
        if address.offset == 0 { start } else { self.b.ins().iadd_imm_s(start, address.offset as i64) }
    }

    /// The address of an element, given its parts in one lane.
    fn element(&mut self, address: &Address, root: Value, base: Option<Value>, index: Value) -> Value {
        let start = self.displaced(address, root, base);
        self.array_element(start, index, address.stride)
    }

    fn root(&mut self, address: &Address) -> Data {
        match address.root {
            Root::Pointer(pointer) => self.data(pointer),
            Root::Parameter(index) => match self.parameters[index as usize] {
                Some(pointer) => Data::Uniform(pointer),
                None => unreachable!("the parameter is a buffer"),
            },
        }
    }

    /// Steps from lane to lane that are taken for such, and not for small numbers
    /// below zero.
    const MOST_STEP: u32 = 1 << 20;

    /// The address for each lane, if they grow by so many bytes.
    fn strided_addresses(&mut self, place: Value, bytes: i64) -> Vec<Value> {
        (0..self.lanes as i64).map(|lane| self.b.ins().iadd_imm_s(place, lane * bytes)).collect()
    }

    /// Finds out how the lanes reach memory.
    pub(super) fn reach(&mut self, address: &Address, size: u32) -> Reach {
        let root = self.root(address);
        let base = address.base.map(|base| self.data(base));
        let index = self.data(address.index);
        let bound = address.bound.map(|bound| self.data(bound));
        let common = |data: &Option<Data>| match data {
            None => Some(None),
            Some(Data::Uniform(value)) => Some(Some(*value)),
            _ => None,
        };
        let (Data::Uniform(root), Some(base), Some(bound)) = (&root, common(&base), common(&bound)) else {
            return Reach::Lanes;
        };
        match index {
            Data::Uniform(index) => {
                let inside = bound.map(|bound| self.b.ins().icmp(IntCC::UnsignedLessThan, index, bound));
                Reach::Same(self.element(address, *root, base, index), inside)
            }
            Data::Linear(first, step) if step == 1 && address.stride == size => {
                let inside = bound.map(|bound| {
                    let last = self.b.ins().uextend(types::I64, first);
                    let last = self.b.ins().iadd_imm_s(last, self.lanes as i64 - 1);
                    let bound = self.b.ins().uextend(types::I64, bound);
                    self.b.ins().icmp(IntCC::UnsignedLessThan, last, bound)
                });
                Reach::Row(self.element(address, *root, base, first), inside)
            }
            // (If the last lane is inside, and its index did not wrap, all are.)
            Data::Linear(first, step) if step <= Self::MOST_STEP => {
                let bound = match bound {
                    Some(bound) => self.b.ins().uextend(types::I64, bound),
                    None => self.b.ins().iconst(types::I64, 1 << 32),
                };
                let last = self.b.ins().uextend(types::I64, first);
                let last = self.b.ins().iadd_imm_s(last, (self.lanes as i64 - 1) * step as i64);
                let inside = self.b.ins().icmp(IntCC::UnsignedLessThan, last, bound);
                let bytes = step as i64 * address.stride as i64;
                Reach::Strided(self.element(address, *root, base, first), bytes, Some(inside))
            }
            _ => Reach::Lanes,
        }
    }

    /// The address for each lane, or `instead` for lanes that are not active
    /// or outside.
    pub(super) fn lane_addresses(&mut self, address: &Address, instead: Value) -> Vec<Value> {
        // What is the same in all lanes is computed once.
        let start = match (self.root(address), address.base.map(|base| self.data(base))) {
            (Data::Uniform(root), None) => Ok(self.displaced(address, root, None)),
            (Data::Uniform(root), Some(Data::Uniform(base))) => Ok(self.displaced(address, root, Some(base))),
            _ => Err(match address.root {
                Root::Pointer(pointer) => self.varying(pointer),
                Root::Parameter(_) => match self.root(address) {
                    Data::Uniform(value) => self.splat(Scalar::U64, value),
                    _ => unreachable!("a parameter is the same in all lanes"),
                },
            }),
        };
        let base = match (&start, address.base) {
            (Err(_), Some(base)) => Some(self.varying(base)),
            _ => None,
        };
        let same = self.uniform(address.index);
        let index = self.varying(address.index);
        let mut mask = match &self.active {
            Some(_) => Some(self.active_mask()),
            None => None,
        };
        if let Some(bound) = address.bound {
            let bound = self.varying(bound);
            let inside = self.compare_vectors(Scalar::U32, CompareOp::Lt, &index, &bound);
            mask = Some(match mask {
                Some(mask) => self.both(&mask, &inside),
                None => inside,
            });
        }
        (0..self.lanes)
            .map(|lane| {
                let start = match &start {
                    Ok(start) => *start,
                    Err(root) => {
                        let root = self.lane(Scalar::U64, root, lane);
                        let base = base.as_ref().map(|base| self.lane(Scalar::U64, base, lane));
                        self.displaced(address, root, base)
                    }
                };
                let index = match same {
                    Some(index) => index,
                    None => self.lane(Scalar::U32, &index, lane),
                };
                let element = self.array_element(start, index, address.stride);
                self.choose(mask.as_deref(), lane, element, instead)
            })
            .collect()
    }

    fn nothing(&mut self) -> Value {
        self.b.ins().iconst(types::I64, Nothing::place() as i64)
    }

    /// Does the usual thing if `condition` holds, and otherwise the slow one.
    fn fast_or_slow(
        &mut self,
        condition: Option<Value>,
        fast: impl FnOnce(&mut Self) -> Vec<Value>,
        slow: impl FnOnce(&mut Self) -> Vec<Value>,
    ) -> Vec<Value> {
        let Some(condition) = condition else { return fast(self) };
        let [quick, careful, merge] = std::array::from_fn(|_| self.b.create_block());
        self.b.set_cold_block(careful);
        self.b.ins().brif(condition, quick, &[], careful, &[]);
        self.b.seal_block(quick);
        self.b.seal_block(careful);
        self.b.switch_to_block(quick);
        let values = fast(self);
        let results: Vec<_> = values
            .iter()
            .map(|value| {
                let ty = self.b.func.dfg.value_type(*value);
                self.b.append_block_param(merge, ty)
            })
            .collect();
        let arguments: Vec<_> = values.iter().map(|v| (*v).into()).collect();
        self.b.ins().jump(merge, &arguments);
        self.b.switch_to_block(careful);
        let values = slow(self);
        let arguments: Vec<_> = values.iter().map(|v| (*v).into()).collect();
        self.b.ins().jump(merge, &arguments);
        self.b.seal_block(merge);
        self.b.switch_to_block(merge);
        results
    }

    pub(super) fn load(&mut self, address: &Address, scalar: Scalar) -> Data {
        match self.reach(address, scalar.size()) {
            Reach::Same(place, inside) => {
                let place = match inside {
                    Some(inside) => {
                        let nothing = self.nothing();
                        self.b.ins().select(inside, place, nothing)
                    }
                    None => place,
                };
                Data::Uniform(self.load_scalar(scalar, place))
            }
            Reach::Row(place, inside) => {
                // Without a bound only the active lanes are known to be inside.
                let condition = if inside.is_some() { inside } else { self.all_active() };
                Data::Varying(self.fast_or_slow(
                    condition,
                    |this| this.load_row(scalar, place),
                    |this| this.load_each(address, scalar),
                ))
            }
            Reach::Strided(place, bytes, inside) => {
                let active = if address.bound.is_none() { self.all_active() } else { None };
                let condition = self.condition(inside, active);
                Data::Varying(self.fast_or_slow(
                    condition,
                    |this| {
                        let places = this.strided_addresses(place, bytes);
                        this.load_lanes(scalar, &places)
                    },
                    |this| this.load_each(address, scalar),
                ))
            }
            Reach::Lanes => Data::Varying(self.load_each(address, scalar)),
        }
    }

    fn load_each(&mut self, address: &Address, scalar: Scalar) -> Vec<Value> {
        let nothing = self.nothing();
        let places = self.lane_addresses(address, nothing);
        self.load_lanes(scalar, &places)
    }

    fn store_each(&mut self, address: &Address, value: ValueID) {
        let places = self.lane_addresses(address, self.context);
        let parts = self.varying(value);
        self.store_lanes(self.kernel.scalar(value), &parts, &places);
    }

    pub(super) fn store(&mut self, address: &Address, value: ValueID) {
        let scalar = self.kernel.scalar(value);
        match (self.reach(address, scalar.size()), self.uniform(value)) {
            (Reach::Same(place, inside), Some(value)) => {
                let place = match inside {
                    Some(inside) => self.b.ins().select(inside, place, self.context),
                    None => place,
                };
                self.store_scalar(scalar, value, place);
            }
            (Reach::Row(place, inside), _) => {
                let active = self.all_active();
                let condition = self.condition(inside, active);
                self.fast_or_slow(
                    condition,
                    |this| {
                        let parts = this.varying(value);
                        this.store_row(scalar, &parts, place);
                        Vec::new()
                    },
                    |this| {
                        this.store_each(address, value);
                        Vec::new()
                    },
                );
            }
            (Reach::Strided(place, bytes, inside), _) => {
                let active = self.all_active();
                let condition = self.condition(inside, active);
                self.fast_or_slow(
                    condition,
                    |this| {
                        let parts = this.varying(value);
                        let places = this.strided_addresses(place, bytes);
                        this.store_lanes(scalar, &parts, &places);
                        Vec::new()
                    },
                    |this| {
                        this.store_each(address, value);
                        Vec::new()
                    },
                );
            }
            _ => self.store_each(address, value),
        }
    }

    /// An index into an array without bound: that of lanes that are not active
    /// may be anything, and becomes zero.
    fn safe_index(&mut self, index: ValueID) -> Vec<Value> {
        let index = self.varying(index);
        if self.active.is_none() {
            return index;
        }
        let active = self.active_mask();
        self.both(&active, &index)
    }

    /// `base + index * size` for each lane.
    pub(super) fn array_addresses(&mut self, base: Value, index: &[Value], size: u32) -> Vec<Value> {
        (0..self.lanes)
            .map(|lane| {
                let index = self.lane(Scalar::U32, index, lane);
                self.array_element(base, index, size)
            })
            .collect()
    }

    pub(super) fn shared_array(&mut self, id: SharedID) -> (Scalar, Value) {
        let offset = self.shared[id.0 as usize];
        (self.kernel.shared[id.0 as usize].scalar, self.b.ins().iadd_imm_s(self.shared_base, offset as i64))
    }

    pub(super) fn array_element(&mut self, base: Value, index: Value, size: u32) -> Value {
        let index = self.b.ins().uextend(types::I64, index);
        let bytes = self.b.ins().imul_imm_s(index, size as i64);
        self.b.ins().iadd(base, bytes)
    }

    pub(super) fn load_shared(&mut self, id: SharedID, index: ValueID) -> Data {
        let (scalar, base) = self.shared_array(id);
        match self.data(index) {
            Data::Uniform(index) => {
                let place = self.array_element(base, index, scalar.size());
                Data::Uniform(self.load_scalar(scalar, place))
            }
            Data::Linear(first, 1) => {
                let condition = self.all_active();
                Data::Varying(self.fast_or_slow(
                    condition,
                    |this| {
                        let place = this.array_element(base, first, scalar.size());
                        this.load_row(scalar, place)
                    },
                    |this| this.load_shared_each(base, scalar, index),
                ))
            }
            _ => Data::Varying(self.load_shared_each(base, scalar, index)),
        }
    }

    fn load_shared_each(&mut self, base: Value, scalar: Scalar, index: ValueID) -> Vec<Value> {
        let index = self.safe_index(index);
        let places = self.array_addresses(base, &index, scalar.size());
        self.load_lanes(scalar, &places)
    }

    pub(super) fn store_shared(&mut self, id: SharedID, index: ValueID, value: ValueID) {
        let (scalar, base) = self.shared_array(id);
        let data = self.data(index);
        if let (Data::Uniform(index), Some(value)) = (&data, self.uniform(value)) {
            let place = self.array_element(base, *index, scalar.size());
            return self.store_scalar(scalar, value, place);
        }
        if let Data::Linear(first, 1) = data {
            let condition = self.all_active();
            self.fast_or_slow(
                condition,
                |this| {
                    let place = this.array_element(base, first, scalar.size());
                    let parts = this.varying(value);
                    this.store_row(scalar, &parts, place);
                    Vec::new()
                },
                |this| {
                    this.store_shared_each(base, scalar, index, value);
                    Vec::new()
                },
            );
            return;
        }
        self.store_shared_each(base, scalar, index, value);
    }

    fn store_shared_each(&mut self, base: Value, scalar: Scalar, index: ValueID, value: ValueID) {
        let places = self.shared_places(base, scalar, index);
        let parts = self.varying(value);
        self.store_lanes(scalar, &parts, &places);
    }

    /// The address for each lane, or the sink for lanes that are not active.
    pub(super) fn shared_places(&mut self, base: Value, scalar: Scalar, index: ValueID) -> Vec<Value> {
        let index = self.varying(index);
        let places = self.array_addresses(base, &index, scalar.size());
        let mask = self.active.is_some().then(|| self.active_mask());
        let places = (0..).zip(places).map(|(lane, place)| self.choose(mask.as_deref(), lane, place, self.context));
        places.collect()
    }

    /// The bytes one element of a private array takes in a lane.
    fn slot_size(scalar: Scalar) -> u32 {
        scalar.size().max(4)
    }

    pub(super) fn load_local(&mut self, id: LocalID, index: Option<ValueID>) -> Data {
        let scalar = self.kernel.locals[id.0 as usize].scalar;
        let offset = match (&self.locals[id.0 as usize], index) {
            (LocalSlot::Variable(variables), _) => {
                let variables = variables.clone();
                let values = self.read(&variables);
                return if self.analysis.is_local_varying(id) {
                    Data::Varying(values)
                } else {
                    Data::Uniform(values[0])
                };
            }
            (LocalSlot::Array(offset), _) => *offset,
        };
        let Some(index) = index else { unreachable!("the validator checked that arrays are indexed") };
        let base = self.b.ins().iadd_imm_s(self.context, offset as i64);
        let size = Self::slot_size(scalar);
        if let Some(index) = self.uniform(index) {
            let row = self.array_element(base, index, size * self.lanes);
            let ty = Self::vector_type(scalar);
            let parts = (0..self.parts(scalar)).map(|p| self.b.ins().load(ty, Self::flags(), row, p as i32 * 16));
            return Data::Varying(parts.collect());
        }
        let index = self.safe_index(index);
        let rows = self.array_addresses(base, &index, size * self.lanes);
        let ty = Self::vector_type(scalar).lane_type();
        let lanes: Vec<_> = (0i32..)
            .zip(rows)
            .map(|(lane, row)| self.b.ins().load(ty, Self::flags(), row, lane * size as i32))
            .collect();
        Data::Varying(self.gather(scalar, &lanes))
    }

    /// `whole` says that lanes which are not active have no use for the
    /// variable.
    pub(super) fn store_local(&mut self, id: LocalID, index: Option<ValueID>, value: ValueID, whole: bool) {
        let scalar = self.kernel.locals[id.0 as usize].scalar;
        let offset = match &self.locals[id.0 as usize] {
            LocalSlot::Variable(variables) => {
                let variables = variables.clone();
                let new = if !self.analysis.is_local_varying(id) {
                    vec![self.leading(value)]
                } else {
                    let new = self.varying(value);
                    if self.active.is_some() && !whole {
                        let (active, old) = (self.active_mask(), self.read(&variables));
                        self.blend(scalar, &active, &new, &old)
                    } else {
                        new
                    }
                };
                return self.assign(&variables, &new);
            }
            LocalSlot::Array(offset) => *offset,
        };
        let Some(index) = index else { unreachable!("the validator checked that arrays are indexed") };
        let base = self.b.ins().iadd_imm_s(self.context, offset as i64);
        let size = Self::slot_size(scalar);
        let mut parts = self.varying(value);
        if let Some(index) = self.uniform(index) {
            let row = self.array_element(base, index, size * self.lanes);
            if self.active.is_some() {
                let ty = Self::vector_type(scalar);
                let old: Vec<_> = (0..self.parts(scalar))
                    .map(|part| self.b.ins().load(ty, Self::flags(), row, part as i32 * 16))
                    .collect();
                let active = self.active_mask();
                parts = self.blend(scalar, &active, &parts, &old);
            }
            for (part, value) in (0..).zip(&parts) {
                self.b.ins().store(Self::flags(), *value, row, part * 16);
            }
            return;
        }
        let index = self.varying(index);
        let rows = self.array_addresses(base, &index, size * self.lanes);
        let mask = self.active.is_some().then(|| self.active_mask());
        for (lane, row) in (0..).zip(rows) {
            let place = self.b.ins().iadd_imm_s(row, (lane * size) as i64);
            let place = self.choose(mask.as_deref(), lane, place, self.context);
            let value = self.lane(scalar, &parts, lane);
            self.b.ins().store(Self::flags(), value, place, 0);
        }
    }
}
