//! What goes into the function and comes out of it.

use super::grammar::{BuiltIn, Capability, Decoration, ExecutionMode, GlslStd450Op as GLOp, Op as Code, StorageClass};
use super::types::TypeKey;
use super::{ID, SPIRVWriter};
use crate::ir::*;

/// Where the argument block is.
#[derive(Clone, Copy)]
pub(super) enum Arguments {
    /// In the push constants, whose variable this is.
    Words(ID),
    /// In memory, at the address that this value is.
    Address(ID),
}

impl<'a> SPIRVWriter<'a> {
    /// Begins the function, with its variables.
    pub(super) fn signature(&mut self) {
        let void = self.type_id(TypeKey::Void);
        let signature = self.id();
        Self::instruction(&mut self.globals, Code::TypeFunction, &[signature, void]);
        self.act(Code::Function, &[void, self.entry, 0, signature]);
        let start = self.id();
        self.label(start);
        self.code.append(&mut self.variables);
    }

    /// Declares what the body refers to.
    pub(super) fn declarations(&mut self) {
        let kernel = self.kernel;
        self.declare_arguments();
        for (index, parameter) in kernel.parameters.iter().enumerate() {
            if let Parameter::Buffer { offset, .. } = parameter {
                self.parameters[index] = Some(self.argument(*offset, Scalar::U64));
            }
        }
        for local in &kernel.locals {
            let mut ty = self.scalar_type(local.scalar);
            if let Some(length) = local.length {
                ty = self.type_id(TypeKey::Array(ty, length, 0));
            }
            let id = self.variable(ty);
            if local.length.is_none() {
                let zero = self.null(ty);
                self.act(Code::Store, &[id, zero]);
            }
            self.locals.push(id);
        }
        for (index, shared) in (0..).zip(&kernel.shared) {
            let held = if self.holds_bits(SharedID(index)) { Scalar::U32 } else { shared.scalar };
            let ty = self.scalar_type(held);
            let ty = self.type_id(TypeKey::Array(ty, shared.length, 0));
            let id = self.interface_variable(StorageClass::Workgroup, ty);
            self.shared.push((held, id));
        }
        for tile in &kernel.tiles {
            let ty = self.tile_type(tile);
            let id = self.variable(ty);
            self.tiles.push(id);
        }
    }

    fn declare_arguments(&mut self) {
        let size = self.kernel.argument_size;
        let compute = self.kernel.stage == Stage::Compute;
        let direct = compute && size <= self.options.push_constants;
        // Shaders of a pipeline share the push constants: two addresses.
        let words = if direct { size / 4 } else { 4 };
        let word = self.scalar_type(Scalar::U32);
        let array = self.type_id(TypeKey::Array(word, words, 4));
        let block = self.type_id(TypeKey::Struct(array));
        let id = self.interface_variable(StorageClass::PushConstant, block);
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
        let first = self.argument_word(block, offset / 4);
        match scalar.size() {
            8 => {
                let words = [first, self.argument_word(block, offset / 4 + 1)];
                let (ty, pair) = (self.scalar_type(scalar), self.vector_type(Scalar::U32, 2));
                let pair = self.result(Code::CompositeConstruct, pair, &words);
                self.result(Code::Bitcast, ty, &[pair])
            }
            4 => self.bitcast(Scalar::U32, scalar, first),
            size => {
                let (word, shift) = (self.scalar_type(Scalar::U32), self.word(offset % 4 * 8));
                let shifted = self.result(Code::ShiftRightLogical, word, &[first, shift]);
                if scalar == Scalar::F16 {
                    return self.half_from_word(shifted);
                }
                let small = self.scalar_type(if size == 1 { Scalar::U8 } else { Scalar::U16 });
                self.result(Code::UConvert, small, &[shifted])
            }
        }
    }

    /// A word of the push constants.
    fn argument_word(&mut self, block: ID, index: u32) -> ID {
        let word = self.scalar_type(Scalar::U32);
        let pointer = self.pointer_type(StorageClass::PushConstant, word);
        let (zero, index) = (self.word(0), self.word(index));
        let place = self.result(Code::AccessChain, pointer, &[block, zero, index]);
        self.result(Code::Load, word, &[place])
    }

    pub(super) fn builtin(&mut self, builtin: Builtin) -> ID {
        let word = self.scalar_type(Scalar::U32);
        let size = self.kernel.workgroup;
        match builtin {
            Builtin::LocalID(axis) => match self.local_index {
                None => self.builtin_input(BuiltIn::LocalInvocationId, Some(axis)),
                Some(index) => {
                    let below = self.word(size[..axis as usize].iter().product());
                    let width = self.word(size[axis as usize]);
                    let index = self.result(Code::UDiv, word, &[index, below]);
                    self.result(Code::UMod, word, &[index, width])
                }
            },
            Builtin::GroupID(axis) => self.builtin_input(BuiltIn::WorkgroupId, Some(axis)),
            Builtin::GroupCount(axis) => self.builtin_input(BuiltIn::NumWorkgroups, Some(axis)),
            Builtin::Lane => self.builtin_input(BuiltIn::SubgroupLocalInvocationId, None),
            Builtin::SubgroupSize => self.builtin_input(BuiltIn::SubgroupSize, None),
            Builtin::SubgroupID => self.builtin_input(BuiltIn::SubgroupId, None),
            Builtin::SubgroupCount => self.builtin_input(BuiltIn::NumSubgroups, None),
            Builtin::GroupsInRow => self.word(1),
            Builtin::VertexIndex => self.builtin_input(BuiltIn::VertexIndex, None),
            Builtin::InstanceIndex => self.builtin_input(BuiltIn::InstanceIndex, None),
        }
    }

    /// What the pipeline tells about the invocation, as one word.
    fn builtin_input(&mut self, builtin: BuiltIn, axis: Option<u8>) -> ID {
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
                let id = self.builtin_variable(StorageClass::Input, ty, builtin);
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

    /// An input or output of the program.
    pub(super) fn interface_variable(&mut self, class: StorageClass, ty: ID) -> ID {
        let pointer = self.pointer_type(class, ty);
        let id = self.global(Code::Variable, pointer, &[class as u32]);
        self.interface.push(id);
        id
    }

    /// An input or output that the pipeline knows.
    fn builtin_variable(&mut self, class: StorageClass, ty: ID, builtin: BuiltIn) -> ID {
        let id = self.interface_variable(class, ty);
        self.decorate(id, Decoration::BuiltIn, &[builtin as u32]);
        id
    }

    /// Declares what the stage gets and reads it. What a vertex shader gives to
    /// the fragment shader is declared here, too.
    pub(super) fn inputs(&mut self) {
        match self.kernel.stage {
            Stage::Compute => self.compute_inputs(),
            Stage::Vertex => {
                for (local, scalar, place) in self.varying_places() {
                    let id = self.varying_variable(StorageClass::Output, scalar, place);
                    self.outputs.push((local, scalar, id));
                }
            }
            Stage::Fragment => self.fragment_inputs(),
        }
    }

    /// Declares the size of a workgroup and what its subgroups are like.
    fn compute_inputs(&mut self) {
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

    fn fragment_inputs(&mut self) {
        let kernel = self.kernel;
        self.modes.push((ExecutionMode::OriginUpperLeft, vec![]));
        for (local, scalar, place) in self.varying_places() {
            let id = self.varying_variable(StorageClass::Input, scalar, place);
            if !scalar.is_float() {
                self.decorate(id, Decoration::Flat, &[]);
            }
            let sent = Self::varying_type(scalar);
            let ty = self.scalar_type(sent);
            let value = self.result(Code::Load, ty, &[id]);
            let value = self.convert_varying(sent, scalar, value);
            self.act(Code::Store, &[self.locals[local.0 as usize], value]);
        }
        if let Some(position) = kernel.interface.fragment_position {
            let ty = self.vector_type(Scalar::F32, 4);
            let id = self.builtin_variable(StorageClass::Input, ty, BuiltIn::FragCoord);
            let value = self.result(Code::Load, ty, &[id]);
            let float = self.scalar_type(Scalar::F32);
            for (component, local) in (0..).zip(position) {
                let value = self.result(Code::CompositeExtract, float, &[value, component]);
                self.act(Code::Store, &[self.locals[local.0 as usize], value]);
            }
        }
        if let Some(local) = kernel.interface.front_facing {
            let ty = self.scalar_type(Scalar::Bool);
            let id = self.builtin_variable(StorageClass::Input, ty, BuiltIn::FrontFacing);
            let value = self.result(Code::Load, ty, &[id]);
            self.act(Code::Store, &[self.locals[local.0 as usize], value]);
        }
        if kernel.interface.depth.is_some() {
            self.modes.push((ExecutionMode::DepthReplacing, vec![]));
        }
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

    fn varying_variable(&mut self, class: StorageClass, scalar: Scalar, [location, component]: [u32; 2]) -> ID {
        let ty = self.scalar_type(Self::varying_type(scalar));
        let id = self.interface_variable(class, ty);
        self.decorate(id, Decoration::Location, &[location]);
        self.decorate(id, Decoration::Component, &[component]);
        id
    }

    fn convert_varying(&mut self, from: Scalar, to: Scalar, value: ID) -> ID {
        if from.is_float() { self.convert_float(from, to, value) } else { self.bitcast(from, to, value) }
    }

    /// Writes what a shader gives, at its end.
    pub(super) fn outputs(&mut self) {
        let float = self.scalar_type(Scalar::F32);
        for (local, scalar, id) in std::mem::take(&mut self.outputs) {
            let ty = self.scalar_type(scalar);
            let value = self.result(Code::Load, ty, &[self.locals[local.0 as usize]]);
            let value = self.convert_varying(scalar, Self::varying_type(scalar), value);
            self.act(Code::Store, &[id, value]);
        }
        if let Some(position) = self.kernel.interface.position {
            let id = self.vector_output(position);
            self.decorate(id, Decoration::BuiltIn, &[BuiltIn::Position as u32]);
            // Equal positions of two pipelines give equal depths.
            self.decorate(id, Decoration::Invariant, &[]);
        }
        for (location, color) in (0..).zip(&self.kernel.interface.colors) {
            let id = self.vector_output(*color);
            self.decorate(id, Decoration::Location, &[location]);
        }
        if let Some(local) = self.kernel.interface.depth {
            let id = self.builtin_variable(StorageClass::Output, float, BuiltIn::FragDepth);
            let value = self.result(Code::Load, float, &[self.locals[local.0 as usize]]);
            // What is no number is no depth: the pixel is left out, as elsewhere.
            let bool = self.scalar_type(Scalar::Bool);
            let is_nan = self.result(Code::FUnordNotEqual, bool, &[value, value]);
            self.only_if(is_nan, Self::discard);
            // Beyond these limits the depth would be undefined.
            let (least, most) = (self.float(Scalar::F32, 0.0), self.float(Scalar::F32, 1.0));
            let value = self.library_call(GLOp::NMax, float, &[value, least]);
            let value = self.library_call(GLOp::NMin, float, &[value, most]);
            self.act(Code::Store, &[id, value]);
        }
    }

    /// An output of four floats that holds what these variables do.
    fn vector_output(&mut self, locals: [LocalID; 4]) -> ID {
        let (float, ty) = (self.scalar_type(Scalar::F32), self.vector_type(Scalar::F32, 4));
        let id = self.interface_variable(StorageClass::Output, ty);
        let parts = locals.map(|local| self.result(Code::Load, float, &[self.locals[local.0 as usize]]));
        let value = self.result(Code::CompositeConstruct, ty, &parts);
        self.act(Code::Store, &[id, value]);
        id
    }
}
