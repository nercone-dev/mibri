//! The text of a function: lines, and the parts of its machine.

use std::collections::HashSet;
use std::fmt::Write;

/// A place to go to.
#[derive(Clone, Copy, Debug)]
pub(super) enum Label {
    /// Behind a block or loop with this number.
    Behind(u32),
    /// A part of the machine.
    Part(u32),
    /// The end of the kernel.
    End,
}

/// The body of a function while it is written.
pub(super) struct Code {
    /// Variables of the function, which all parts of the machine can see.
    declarations: String,
    /// What was written last, of the current part.
    lines: String,
    parts: Vec<String>,
    /// The part that is being written.
    part: usize,
    /// Whether the current statement is one of the machine and not inside of
    /// something that has no barrier.
    is_machine: bool,
    /// How far lines are indented outside of the machine.
    depth: usize,
    /// Names and labels that were given.
    names: u32,
    /// Blocks and loops that something jumps behind.
    targets: HashSet<u32>,
}

impl Code {
    /// How far the lines of a part are indented.
    const PART_DEPTH: usize = 4;

    pub fn new(is_machine: bool) -> Self {
        Self {
            declarations: String::new(),
            lines: String::new(),
            parts: vec![String::new()],
            part: 0,
            is_machine,
            depth: 1,
            names: 0,
            targets: HashSet::new(),
        }
    }

    pub fn is_machine(&self) -> bool {
        self.is_machine
    }

    /// Goes on with a piece of the current part, which has no barrier inside.
    pub fn leave_machine(&mut self) {
        if self.is_machine {
            self.depth = Self::PART_DEPTH;
            self.is_machine = false;
        }
    }

    /// Ends the piece. It may have been a part of a larger one.
    pub fn return_to(&mut self, is_machine: bool) {
        self.is_machine = is_machine;
    }

    pub fn line(&mut self, text: impl AsRef<str>) {
        let depth = if self.is_machine { Self::PART_DEPTH } else { self.depth };
        let _ = writeln!(self.lines, "{:1$}{2}", "", depth * 4, text.as_ref());
    }

    pub fn name(&mut self, start: &str) -> String {
        self.names += 1;
        format!("{start}{}", self.names)
    }

    /// A name for an expression.
    pub fn bind(&mut self, value: &str) -> String {
        let name = self.name("t");
        self.line(format!("let {name} = {value};"));
        name
    }

    /// Declares a variable. All parts of a machine see those of its statements.
    pub fn declare(&mut self, name: &str, ty: &str, value: &str) {
        if self.is_machine {
            let _ = writeln!(self.declarations, "    let mut {name} = <{ty}>::default();");
            self.line(format!("{name} = {value};"));
        } else {
            self.line(format!("let mut {name}: {ty} = {value};"));
        }
    }

    pub fn new_part(&mut self) -> Label {
        self.parts.push(String::new());
        Label::Part(self.parts.len() as u32 - 1)
    }

    pub fn new_target(&mut self) -> Label {
        self.names += 1;
        Label::Behind(self.names)
    }

    /// Goes on writing at a part of the machine.
    pub fn place(&mut self, label: Label) {
        let Label::Part(part) = label else { return };
        self.parts[self.part] = std::mem::take(&mut self.lines);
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

    pub fn jump(&mut self, label: Label) {
        let jump = self.jump_text(label);
        self.line(jump);
    }

    pub fn jump_if(&mut self, condition: &str, label: Label) {
        let jump = self.jump_text(label);
        self.line(format!("if {condition} {{ {jump} }}"));
    }

    /// Goes on at the end of a block, `label`. Outside of the machine it comes next anyway.
    pub fn fall_through(&mut self, label: Label) {
        if let Label::Part(_) = label {
            self.jump(label);
        }
    }

    /// Begins something inside of braces. Gives what was written before.
    pub fn open(&mut self) -> String {
        self.depth += 1;
        std::mem::take(&mut self.lines)
    }

    /// Ends it. It stands behind `start` and a `keyword`, between which comes the label, if
    /// something jumps there.
    pub fn close(&mut self, before: String, start: &str, label: Label, keyword: &str) {
        self.depth -= 1;
        let inside = std::mem::replace(&mut self.lines, before);
        let name = match label {
            Label::Behind(number) if self.targets.contains(&number) => format!("'b{number}: "),
            _ => String::new(),
        };
        self.line(format!("{start}{name}{keyword}{{"));
        self.lines += &inside;
        self.line("}");
    }

    /// The whole body.
    pub fn finish(&mut self) -> String {
        // (If no barrier can be reached, there is one part, which may be written as a machine.)
        if self.declarations.is_empty() && self.parts.len() == 1 {
            return std::mem::take(&mut self.lines);
        }
        self.parts[self.part] = std::mem::take(&mut self.lines);
        let mut text = std::mem::take(&mut self.declarations);
        text += "    let mut part = state;\n    'machine: loop {\n        match part {\n";
        for (index, part) in self.parts.iter().enumerate() {
            let _ = writeln!(text, "            {index} => {{\n{part}            }}");
        }
        text + "            _ => return 0,\n        }\n    }\n"
    }
}
