//! Functions of [`scalar`](crate::compile::processor::scalar), for one lane or a row.

/// A function that computes something for one lane.
#[derive(Clone, Copy)]
pub(super) enum LaneFunction {
    /// `<ty as Number>::name`. There is one for rows in `NumberRows`, and so on.
    Number {
        ty: &'static str,
        name: &'static str,
    },
    Integer {
        ty: &'static str,
        name: &'static str,
    },
    Float {
        ty: &'static str,
        name: &'static str,
    },
    /// From one type to another.
    Convert {
        from: &'static str,
        to: &'static str,
    },
    /// Of `Half` or `Word`, with its path.
    Named(&'static str),
}

impl LaneFunction {
    /// What the function is called.
    pub fn path(self) -> String {
        match self {
            Self::Number { ty, name } => format!("<{ty} as Number>::{name}"),
            Self::Integer { ty, name } => format!("<{ty} as Integer>::{name}"),
            Self::Float { ty, name } => format!("<{ty} as Float>::{name}"),
            Self::Convert { from, to } => format!("<{from} as Convert<{to}>>::convert"),
            Self::Named(path) => path.to_owned(),
        }
    }

    /// The function that does the same for a whole row, if there is one.
    fn of_rows(self) -> Option<String> {
        let vectors = match self {
            Self::Number { ty, name } => return Some(format!("<{ty} as NumberRows<V>>::{name}_row")),
            Self::Integer { ty, name } => return Some(format!("<{ty} as IntegerRows<V>>::{name}_row")),
            Self::Float { ty, name } => return Some(format!("<{ty} as FloatRows<V>>::{name}_row")),
            Self::Convert { from: "i32", to: "f32" } => "i32_to_f32",
            Self::Convert { from: "u32", to: "f32" } => "u32_to_f32",
            Self::Convert { from: "f32", to: "i32" } => "f32_to_i32",
            Self::Convert { from: "f32", to: "u32" } => "f32_to_u32",
            Self::Named("Word::to_i32_unchecked") => "f32_to_i32_unchecked",
            Self::Named("Half::round") => "round_to_halves",
            Self::Named("Half::to_word") => "f32_to_halves",
            Self::Named("Half::from_word") => "halves_to_f32",
            Self::Named("Word::dot4_signed") => "dot4_signed",
            Self::Named("Word::dot4_unsigned") => "dot4_unsigned",
            _ => return None,
        };
        Some(format!("V::{vectors}"))
    }

    /// Calls the function with operands, for one lane or a row.
    pub fn call(self, is_row: bool, operands: &[String]) -> String {
        if !is_row {
            return format!("{}({})", self.path(), operands.join(", "));
        }
        if let Some(function) = self.of_rows() {
            return format!("{function}({})", operands.join(", "));
        }
        match (self, operands) {
            (Self::Convert { from: "u32" | "i32", to: to @ ("u32" | "i32") }, [a]) if !self.is_copy() => {
                format!("{a}.reinterpret::<{to}>()")
            }
            (_, [a, b]) => format!("{a}.zip({b}, {})", self.path()),
            (_, [a, b, c]) => format!("{a}.zip3({b}, {c}, {})", self.path()),
            _ => format!("{}.map({})", operands.join(", "), self.path()),
        }
    }

    /// Whether it converts a type to itself.
    fn is_copy(self) -> bool {
        matches!(self, Self::Convert { from, to } if from == to)
    }
}
