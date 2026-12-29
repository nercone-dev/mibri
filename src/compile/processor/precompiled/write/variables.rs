//! Variables of the function, and what of them is kept at a barrier.

use super::RustWriter;
use super::code::Label;
use crate::compile::processor::analysis::Span;
use crate::ir::Scalar;

#[derive(Clone, Debug)]
pub(super) struct Variable {
    pub name: String,
    pub scalar: Scalar,
    pub is_row: bool,
}

/// A variable that the current statement can see.
pub(super) struct ScopedVariable {
    variable: Variable,
    /// Where it is needed, as far as that is known: otherwise everywhere.
    span: Option<Span>,
    /// Where it is in the context during a barrier, if it was kept at one.
    offset: Option<u32>,
}

impl<'a> RustWriter<'a> {
    pub(super) fn new_variable(&mut self, scalar: Scalar, is_row: bool, value: &str, span: Option<Span>) -> Variable {
        let variable = Variable { name: self.code.name("x"), scalar, is_row };
        self.code.declare(&variable.name, &self.type_name(scalar, is_row), value);
        self.enter_scope(variable.clone(), span);
        variable
    }

    pub(super) fn new_mask(&mut self, value: &str) -> Variable {
        self.new_variable(Scalar::Bool, true, value, None)
    }

    pub(super) fn enter_scope(&mut self, variable: Variable, span: Option<Span>) {
        self.scope.push(ScopedVariable { variable, span, offset: None });
    }

    /// Ends the scope of all variables but the first ones.
    pub(super) fn leave_scope(&mut self, length: usize) {
        self.scope.truncate(length);
    }

    pub(super) fn assign(&mut self, variable: &Variable, value: &str) {
        self.code.line(format!("{} = {value};", variable.name));
    }

    /// Leaves the function and lets it be entered again here, at a position of the kernel.
    /// Only what is read after it goes through the context.
    pub(super) fn barrier(&mut self, position: u32) {
        let mut recalled = Vec::new();
        for index in 0..self.scope.len() {
            let ScopedVariable { variable: Variable { name, scalar, is_row }, span, offset } = &self.scope[index];
            // (What nobody wrote yet is zero, as is every variable when the function is entered.)
            if span.is_some_and(|span| span.last < position || span.first > position) {
                continue;
            }
            let (name, offset) = (name.clone(), *offset);
            let size = if *is_row { self.row_size(*scalar) } else { 8 };
            let offset = offset.unwrap_or_else(|| self.reserve(size, size.min(64)));
            self.scope[index].offset = Some(offset);
            self.code.line(format!("Memory::keep(context.add({offset}), {name});"));
            recalled.push(format!("{name} = Memory::recall(context.add({offset}));"));
        }
        let resume = self.code.new_part();
        if let Label::Part(part) = resume {
            self.code.line(format!("return {part};"));
        }
        self.code.place(resume);
        recalled.into_iter().for_each(|line| self.code.line(line));
    }
}
