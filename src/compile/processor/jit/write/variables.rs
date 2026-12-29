//! Variables of the function, and what of them is kept at a barrier.

use super::CraneliftWriter;
use crate::compile::processor::analysis::Span;
use cranelift_codegen::ir::{InstBuilder, Type, Value, types};
use cranelift_frontend::Variable;

/// A variable that the current statement can see.
#[derive(Clone, Copy)]
pub(super) struct ScopedVariable {
    variable: Variable,
    ty: Type,
    /// Where it is needed, as far as that is known: otherwise everywhere.
    span: Option<Span>,
    /// Where it is in the context during a barrier, if it was kept at one.
    offset: Option<u32>,
}

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    fn new_variable(&mut self, value: Value, span: Option<Span>) -> Variable {
        let ty = self.b.func.dfg.value_type(value);
        let spare = self.spare.get_mut(&ty).and_then(Vec::pop);
        let (variable, offset) =
            spare.map_or_else(|| (self.b.declare_var(ty), None), |spare| (spare.variable, spare.offset));
        self.scope.push(ScopedVariable { variable, ty, span, offset });
        self.b.def_var(variable, value);
        variable
    }

    /// Variables that hold a row at first.
    pub(super) fn new_variables(&mut self, row: &[Value]) -> Vec<Variable> {
        row.iter().map(|value| self.new_variable(*value, None)).collect()
    }

    /// The same for something that is only needed there.
    pub(super) fn new_variables_for(&mut self, row: &[Value], span: Span) -> Vec<Variable> {
        row.iter().map(|value| self.new_variable(*value, Some(span))).collect()
    }

    /// Ends the scope of all variables but the first ones.
    pub(super) fn leave_scope(&mut self, length: usize) {
        for variable in self.scope.split_off(length) {
            self.spare.entry(variable.ty).or_default().push(variable);
        }
    }

    pub(super) fn read(&mut self, variables: &[Variable]) -> Vec<Value> {
        variables.iter().map(|variable| self.b.use_var(*variable)).collect()
    }

    pub(super) fn assign(&mut self, variables: &[Variable], row: &[Value]) {
        variables.iter().zip(row).for_each(|(variable, value)| self.b.def_var(*variable, *value));
    }

    pub(super) fn zero(&mut self, ty: Type) -> Value {
        match ty {
            types::F32 => self.b.ins().f32const(0.0),
            types::F64 => self.b.ins().f64const(0.0),
            ty if ty.is_vector() => {
                let constant = self.b.func.dfg.constants.insert(vec![0u8; 16].into());
                self.b.ins().vconst(ty, constant)
            }
            ty => self.b.ins().iconst(ty, 0),
        }
    }

    /// Leaves the function and lets it be entered again here, at a position of the
    /// kernel. Only what is read after it goes through the context.
    pub(super) fn barrier(&mut self, position: u32) {
        let (mut kept, mut untouched) = (Vec::new(), Vec::new());
        for index in 0..self.scope.len() {
            let ScopedVariable { variable, ty, span, offset } = self.scope[index];
            match span {
                Some(span) if span.last < position => {}
                Some(span) if span.first > position => untouched.push((variable, ty)),
                _ => {
                    let offset = offset.unwrap_or_else(|| self.reserve(ty.bytes(), ty.bytes()));
                    self.scope[index].offset = Some(offset);
                    kept.push((variable, ty, offset as i32));
                }
            }
        }
        for (variable, _, offset) in &kept {
            let value = self.b.use_var(*variable);
            self.b.ins().store(Self::flags(), value, self.frame.context, *offset);
        }
        let resume = self.b.create_block();
        self.resumes.push(resume);
        let state = self.b.ins().iconst(types::I32, self.resumes.len() as i64);
        self.b.ins().return_(&[state]);
        self.b.switch_to_block(resume);
        for (variable, ty, offset) in kept {
            let value = self.b.ins().load(ty, Self::flags(), self.frame.context, offset);
            self.b.def_var(variable, value);
        }
        // What nobody wrote yet is zero.
        for (variable, ty) in untouched {
            let zero = self.zero(ty);
            self.b.def_var(variable, zero);
        }
    }
}
