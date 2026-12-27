//! Names, types and places of the code.

use super::{Held, Label, RustWriter, Variable};
use crate::ir::*;
use std::fmt::Write;

impl<'a> RustWriter<'a> {
    pub(super) fn line(&mut self, text: impl AsRef<str>) {
        let depth = if self.is_machine { 4 } else { self.depth };
        let _ = writeln!(self.code, "{:1$}{2}", "", depth * 4, text.as_ref());
    }

    pub(super) fn name(&mut self, start: &str) -> String {
        self.names += 1;
        format!("{start}{}", self.names)
    }

    /// The type of one lane. `F16` is held as `f32`, and a `bool` as a mask
    /// where lanes differ.
    pub(super) const fn lane_type(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool => "u32",
            Scalar::I8 => "i8",
            Scalar::U8 => "u8",
            Scalar::I16 => "i16",
            Scalar::U16 => "u16",
            Scalar::I32 => "i32",
            Scalar::U32 => "u32",
            Scalar::I64 => "i64",
            Scalar::U64 => "u64",
            Scalar::F16 | Scalar::F32 => "f32",
            Scalar::F64 => "f64",
        }
    }

    pub(super) const fn lane_size(scalar: Scalar) -> u32 {
        match scalar {
            Scalar::Bool | Scalar::F16 => 4,
            other => other.size(),
        }
    }

    /// The type of the elements of a row in memory: halves come as their bits.
    pub(super) const fn row_element(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::F16 => "u16",
            other => Self::element(other),
        }
    }

    /// The type of an element in memory.
    pub(super) const fn element(scalar: Scalar) -> &'static str {
        match scalar {
            Scalar::Bool => "Flag",
            Scalar::F16 => "Half",
            other => Self::lane_type(other),
        }
    }

    pub(super) fn row_type(&self, scalar: Scalar) -> String {
        format!("Lanes<{}, {}>", Self::lane_type(scalar), self.lanes)
    }

    pub(super) fn type_name(&self, held: Held) -> String {
        match held {
            Held { scalar, is_row: true } => self.row_type(scalar),
            Held { scalar: Scalar::Bool, .. } => "bool".to_owned(),
            Held { scalar, .. } => Self::lane_type(scalar).to_owned(),
        }
    }

    /// Something that can change, and that the machine keeps at barriers.
    pub(super) fn variable(&mut self, held: Held, value: &str) -> Variable {
        let name = self.name("x");
        self.declare_variable(&name, held, value);
        let variable = Variable { name, held };
        self.scope.push(variable.clone());
        variable
    }

    pub(super) fn declare_variable(&mut self, name: &str, held: Held, value: &str) {
        let ty = self.type_name(held);
        if self.is_machine {
            let _ = writeln!(self.declarations, "    let mut {name} = <{ty}>::default();");
            self.line(format!("{name} = {value};"));
        } else {
            self.line(format!("let mut {name}: {ty} = {value};"));
        }
    }

    pub(super) fn mask(&mut self, value: &str) -> Variable {
        self.variable(Held { scalar: Scalar::Bool, is_row: true }, value)
    }

    pub(super) fn assign(&mut self, variable: &Variable, value: &str) {
        self.line(format!("{} = {value};", variable.name));
    }

    /// A name for an expression.
    pub(super) fn bind(&mut self, value: &str) -> String {
        let name = self.name("t");
        self.line(format!("let {name} = {value};"));
        name
    }

    pub(super) fn new_part(&mut self) -> Label {
        self.parts.push(String::new());
        Label::Part(self.parts.len() as u32 - 1)
    }

    pub(super) fn new_target(&mut self) -> Label {
        self.names += 1;
        Label::Behind(self.names)
    }

    /// Goes on writing at a part of the machine.
    pub(super) fn place(&mut self, label: Label) {
        let Label::Part(part) = label else { return };
        self.parts[self.part] = std::mem::take(&mut self.code);
        self.part = part as usize;
    }

    fn jump_text(&mut self, label: Label) -> String {
        match label {
            Label::Behind(number) => {
                self.targets.insert(number);
                format!("break 'b{number};")
            }
            Label::Part(part) => format!("{{ part = {part}; continue 'machine; }}"),
            Label::End => "return 0;".to_owned(),
        }
    }

    pub(super) fn jump(&mut self, label: Label) {
        let jump = self.jump_text(label);
        self.line(jump);
    }

    pub(super) fn jump_if(&mut self, condition: &str, label: Label) {
        let jump = self.jump_text(label);
        self.line(format!("if {condition} {{ {jump} }}"));
    }

    /// Writes something inside of braces that `label` stands behind.
    pub(super) fn braces(&mut self, start: &str, label: Label, keyword: &str, body: impl FnOnce(&mut Self)) {
        let before = std::mem::take(&mut self.code);
        self.depth += 1;
        body(self);
        self.depth -= 1;
        let inside = std::mem::replace(&mut self.code, before);
        let name = match label {
            Label::Behind(number) if self.targets.contains(&number) => format!("'b{number}: "),
            _ => String::new(),
        };
        self.line(format!("{start}{name}{keyword}{{"));
        self.code += &inside;
        self.line("}");
    }
}
