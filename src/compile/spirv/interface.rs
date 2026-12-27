//! What goes into the function and comes out of it.

use super::grammar::{BuiltIn, Capability, Decoration, ExecutionMode, GlslStd450Op as GLOp, Op as Code, StorageClass};
use super::{Arguments, ID, SPIRVWriter, TypeKey};
use crate::ir::*;

impl<'a> SPIRVWriter<'a> {
    /// An input or output of the program.
    pub(super) fn interface_variable(&mut self, class: StorageClass, ty: ID) -> ID {
        let pointer = self.pointer_type(class, ty);
        let id = self.global(Code::Variable, pointer, &[class as u32]);
        self.interface.push(id);
        id
    }

    /// What the pipeline tells about the invocation, as one word.
    pub(super) fn builtin_input(&mut self, builtin: BuiltIn, axis: Option<u8>) -> ID {
        if matches!(
            builtin,
            BuiltIn::SubgroupId | BuiltIn::SubgroupSize | BuiltIn::NumSubgroups | BuiltIn::SubgroupLocalInvocationId
        ) {
            self.capability(Capability::GroupNonUniform);
        }
        let word = self.scalar_type(Scalar::U32);
        let ty = if axis.is_some() { self.vector_type(Scalar::U32, 3) } else { word };
        let variable = match self.builtins.get(&(builtin as u32)) {
            Some(id) => *id,
            None => {
                let id = self.interface_variable(StorageClass::Input, ty);
                self.decorate(id, Decoration::BuiltIn, &[builtin as u32]);
                if self.kernel.stage == Stage::Fragment {
                    self.decorate(id, Decoration::Flat, &[]);
                }
                self.builtins.insert(builtin as u32, id);
                id
            }
        };
        let value = self.result(Code::Load, ty, &[variable]);
        match axis {
            Some(axis) => self.result(Code::CompositeExtract, word, &[value, axis as u32]),
            None => value,
        }
    }

    pub(super) fn declare_arguments(&mut self) {
        let size = self.kernel.argument_size;
        let compute = self.kernel.stage == Stage::Compute;
        let direct = compute && size <= self.options.push_constants;
        // Shaders of a pipeline share the push constants: two addresses.
        let words = if direct { size / 4 } else { 4 };
        let word = self.scalar_type(Scalar::U32);
        let array = self.type_id(TypeKey::Array(word, words, 4));
        let block = self.type_id(TypeKey::Struct(array));
        let pointer = self.pointer_type(StorageClass::PushConstant, block);
        let id = self.global(Code::Variable, pointer, &[StorageClass::PushConstant as u32]);
        self.interface.push(id);
        self.arguments = Arguments::Words(id);
        if !direct {
            let offset = if self.kernel.stage == Stage::Fragment { 8 } else { 0 };
            self.arguments = Arguments::Address(self.argument(offset, Scalar::U64));
        }
    }

    /// A scalar of the argument block.
    pub(super) fn argument(&mut self, offset: u32, scalar: Scalar) -> ID {
        let block = match self.arguments {
            Arguments::Words(block) => block,
            Arguments::Address(address) => {
                let place = if offset == 0 {
                    address
                } else {
                    let (wide, offset) = (self.scalar_type(Scalar::U64), self.integer(Scalar::U64, offset as i128));
                    self.result(Code::IAdd, wide, &[address, offset])
                };
                return self.load_from(place, scalar, scalar.size());
            }
        };
        let word = self.scalar_type(Scalar::U32);
        let pointer = self.pointer_type(StorageClass::PushConstant, word);
        let mut words = [0; 2];
        for (i, out) in words.iter_mut().enumerate().take((scalar.size() == 8) as usize + 1) {
            let (zero, index) = (self.word(0), self.word(offset / 4 + i as u32));
            let place = self.result(Code::AccessChain, pointer, &[block, zero, index]);
            *out = self.result(Code::Load, word, &[place]);
        }
        let ty = self.scalar_type(scalar);
        match scalar.size() {
            8 => {
                let pair = self.vector_type(Scalar::U32, 2);
                let pair = self.result(Code::CompositeConstruct, pair, &words);
                self.result(Code::Bitcast, ty, &[pair])
            }
            4 => self.bitcast(Scalar::U32, scalar, words[0]),
            size => {
                let shift = self.word(offset % 4 * 8);
                let shifted = self.result(Code::ShiftRightLogical, word, &[words[0], shift]);
                if scalar == Scalar::F16 {
                    return self.half_from_word(shifted);
                }
                let small = if size == 1 { Scalar::U8 } else { Scalar::U16 };
                let small = self.scalar_type(small);
                self.result(Code::UConvert, small, &[shifted])
            }
        }
    }

    pub(super) fn compute_interface(&mut self) {
        let size = self.kernel.workgroup;
        let mut local = size;
        if Self::uses_subgroups(self.kernel) && self.options.maximal_reconvergence {
            self.extensions.insert("SPV_KHR_maximal_reconvergence");
            self.modes.push((ExecutionMode::MaximallyReconvergesKHR, vec![]));
        }
        if Self::has_full_subgroups(self.kernel, self.options.lanes) {
            // Only a flat workgroup is sure to be made of whole subgroups. An
            // invocation finds its position by its subgroup and lane, so that
            // neighbours are in the same subgroup.
            local = [size.iter().product(), 1, 1];
            let subgroup = self.builtin_input(BuiltIn::SubgroupId, None);
            let lanes = self.builtin_input(BuiltIn::SubgroupSize, None);
            let lane = self.builtin_input(BuiltIn::SubgroupLocalInvocationId, None);
            let word = self.scalar_type(Scalar::U32);
            let first = self.result(Code::IMul, word, &[subgroup, lanes]);
            self.local_index = Some(self.result(Code::IAdd, word, &[first, lane]));
        }
        self.modes.push((ExecutionMode::LocalSize, local.to_vec()));
    }

    /// Each varying's variable, type, and location and component. Floats and
    /// the rest have locations of their own.
    fn varying_places(&self) -> Vec<(LocalID, Scalar, [u32; 2])> {
        let varyings = &self.kernel.interface.varyings;
        let floats = varyings.iter().filter(|(_, v)| v.scalar.is_float()).count() as u32;
        let (mut float, mut other) = (0, floats.next_multiple_of(4));
        let places = varyings.iter().map(|(id, varying)| {
            let next = if varying.scalar.is_float() { &mut float } else { &mut other };
            let place = [*next / 4, *next % 4];
            *next += 1;
            (*id, varying.scalar, place)
        });
        places.collect()
    }

    /// What a varying is on its way.
    fn varying_type(scalar: Scalar) -> Scalar {
        if scalar.is_float() { Scalar::F32 } else { Scalar::U32 }
    }

    pub(super) fn vertex_interface(&mut self) {
        for (local, scalar, [location, component]) in self.varying_places() {
            let ty = self.scalar_type(Self::varying_type(scalar));
            let id = self.interface_variable(StorageClass::Output, ty);
            self.decorate(id, Decoration::Location, &[location]);
            self.decorate(id, Decoration::Component, &[component]);
            self.outputs.push((local, scalar, id));
        }
    }

    pub(super) fn fragment_interface(&mut self) {
        let kernel = self.kernel;
        self.modes.push((ExecutionMode::OriginUpperLeft, vec![]));
        for (local, scalar, [location, component]) in self.varying_places() {
            let way = Self::varying_type(scalar);
            let ty = self.scalar_type(way);
            let id = self.interface_variable(StorageClass::Input, ty);
            self.decorate(id, Decoration::Location, &[location]);
            self.decorate(id, Decoration::Component, &[component]);
            if !scalar.is_float() {
                self.decorate(id, Decoration::Flat, &[]);
            }
            let value = self.result(Code::Load, ty, &[id]);
            let value = if scalar.is_float() {
                self.convert_float(way, scalar, value)
            } else {
                self.bitcast(way, scalar, value)
            };
            self.act(Code::Store, &[self.locals[local.0 as usize], value]);
        }
        if let Some(position) = kernel.interface.fragment_position {
            let ty = self.vector_type(Scalar::F32, 4);
            let id = self.interface_variable(StorageClass::Input, ty);
            self.decorate(id, Decoration::BuiltIn, &[BuiltIn::FragCoord as u32]);
            let value = self.result(Code::Load, ty, &[id]);
            let float = self.scalar_type(Scalar::F32);
            for (component, local) in (0..).zip(position) {
                let value = self.result(Code::CompositeExtract, float, &[value, component]);
                self.act(Code::Store, &[self.locals[local.0 as usize], value]);
            }
        }
        if let Some(local) = kernel.interface.front_facing {
            let ty = self.scalar_type(Scalar::Bool);
            let id = self.interface_variable(StorageClass::Input, ty);
            self.decorate(id, Decoration::BuiltIn, &[BuiltIn::FrontFacing as u32]);
            let value = self.result(Code::Load, ty, &[id]);
            self.act(Code::Store, &[self.locals[local.0 as usize], value]);
        }
        if kernel.interface.depth.is_some() {
            self.modes.push((ExecutionMode::DepthReplacing, vec![]));
        }
    }

    /// Writes the outputs of a shader and ends the invocation.
    pub(super) fn leave(&mut self) {
        let float = self.scalar_type(Scalar::F32);
        for (local, scalar, id) in self.outputs.clone() {
            let ty = self.scalar_type(scalar);
            let value = self.result(Code::Load, ty, &[self.locals[local.0 as usize]]);
            let way = Self::varying_type(scalar);
            let value = if scalar.is_float() {
                self.convert_float(scalar, way, value)
            } else {
                self.bitcast(scalar, way, value)
            };
            self.act(Code::Store, &[id, value]);
        }
        let mut vectors: Vec<(u32, [LocalID; 4], Option<u32>)> = Vec::new();
        if let Some(position) = self.kernel.interface.position {
            vectors.push((u32::MAX, position, None));
        }
        for (location, color) in (0..).zip(&self.kernel.interface.colors) {
            vectors.push((location, *color, Some(location)));
        }
        for (key, locals, location) in vectors {
            let ty = self.vector_type(Scalar::F32, 4);
            let id = self.output(key, ty, |this, id| match location {
                Some(location) => this.decorate(id, Decoration::Location, &[location]),
                None => {
                    this.decorate(id, Decoration::BuiltIn, &[BuiltIn::Position as u32]);
                    // Equal positions of two pipelines give equal depths.
                    this.decorate(id, Decoration::Invariant, &[]);
                }
            });
            let parts = locals.map(|local| self.result(Code::Load, float, &[self.locals[local.0 as usize]]));
            let value = self.result(Code::CompositeConstruct, ty, &parts);
            self.act(Code::Store, &[id, value]);
        }
        if let Some(local) = self.kernel.interface.depth {
            let id = self.output(u32::MAX - 1, float, |this, id| {
                this.decorate(id, Decoration::BuiltIn, &[BuiltIn::FragDepth as u32]);
            });
            let value = self.result(Code::Load, float, &[self.locals[local.0 as usize]]);
            // What is no number is no depth: the pixel is left out, as elsewhere.
            let bool = self.scalar_type(Scalar::Bool);
            let is_nan = self.result(Code::FUnordNotEqual, bool, &[value, value]);
            let (then, merge) = (self.id(), self.id());
            self.act(Code::SelectionMerge, &[merge, 0]);
            self.act(Code::BranchConditional, &[is_nan, then, merge]);
            self.label(then);
            self.demote();
            self.jump(merge);
            self.label(merge);
            // Beyond these limits the depth would be undefined.
            let (least, most) = (Constant::float(Scalar::F32, 0.0), Constant::float(Scalar::F32, 1.0));
            let (least, most) = (self.constant(least), self.constant(most));
            let value = self.library_call(GLOp::NMax, float, &[value, least]);
            let value = self.library_call(GLOp::NMin, float, &[value, most]);
            self.act(Code::Store, &[id, value]);
        }
        self.act(Code::Return, &[]);
    }

    /// The output variable with a number, which is made at its first use.
    fn output(&mut self, key: u32, ty: ID, decorate: impl FnOnce(&mut Self, ID)) -> ID {
        // Outputs share the map with inputs, whose numbers are smaller.
        let key = key.wrapping_add(1 << 31);
        if let Some(id) = self.builtins.get(&key) {
            return *id;
        }
        let id = self.interface_variable(StorageClass::Output, ty);
        decorate(self, id);
        self.builtins.insert(key, id);
        id
    }
}
