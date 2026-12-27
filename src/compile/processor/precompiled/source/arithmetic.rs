//! Operations that compute a value from others.

use super::super::super::analysis::Shape;
use super::{Data, RustWriter};
use crate::ir::*;

impl<'a> RustWriter<'a> {
    pub(super) fn operation(&mut self, id: ValueID, op: &Op) -> Data {
        let scalar = self.kernel.scalar(id);
        match op {
            Op::Load(address) => return self.load(id, address, scalar),
            Op::LoadLocal { id, index } => return self.load_local(*id, *index),
            Op::LoadShared { id, index } => return self.load_shared(*id, *index),
            Op::Atomic { op, place, value } => return self.atomic(id, *op, place, *value),
            Op::CompareExchange { place, expected, value } => {
                return self.compare_exchange(id, place, *expected, *value);
            }
            Op::Builtin(builtin) => return self.builtin(id, *builtin),
            Op::Argument(offset) => {
                let value = format!("Memory::read::<{}>(arguments + {offset})", Self::element(scalar));
                return Data::Uniform(Self::seen(scalar, false, value));
            }
            Op::AddressOf(index) => return Data::Uniform(format!("p{index}")),
            Op::Subgroup(op @ (SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd), a) => {
                let row = self.contributions(*op, scalar, &self.row(*a));
                let (nothing, is_inclusive) = (Self::identity(*op, scalar), *op == SubgroupOp::InclusiveAdd);
                let add = Self::combination(*op, scalar);
                return Data::Varying(format!("{row}.scan({nothing}, {is_inclusive}, {add})"));
            }
            Op::Subgroup(op, a) => return Data::Uniform(self.reduce(*op, scalar, &self.row(*a))),
            Op::Shuffle(a, lane) => return self.shuffle(*a, *lane),
            Op::Any(a) => return Data::Uniform(format!("V::any({})", self.active_of(&self.row(*a)))),
            Op::All(a) => {
                return Data::Uniform(format!("!V::any(V::without({}, {}))", self.active_mask(), self.row(*a)));
            }
            _ => {}
        }
        match self.analysis.shape(id) {
            Shape::Uniform => Data::Uniform(self.compute(false, scalar, op)),
            Shape::Linear(step) => Data::Linear(self.compute(false, scalar, op), step),
            Shape::Varying => Data::Varying(self.compute(true, scalar, op)),
        }
    }

    fn builtin(&self, id: ValueID, builtin: Builtin) -> Data {
        let size = self.kernel.workgroup;
        match builtin {
            Builtin::GroupID(axis) => Data::Uniform(format!("frame.group[{axis}]")),
            Builtin::GroupCount(axis) => Data::Uniform(format!("frame.count[{axis}]")),
            Builtin::SubgroupID => Data::Uniform("frame.subgroup".to_owned()),
            Builtin::Lane => Data::Linear("0".to_owned(), 1),
            Builtin::SubgroupSize => Data::Uniform(self.lanes.to_string()),
            Builtin::SubgroupCount => Data::Uniform(size.iter().product::<u32>().div_ceil(self.lanes).to_string()),
            Builtin::VertexIndex | Builtin::InstanceIndex => {
                unreachable!("vertex shaders are parts of kernels for this backend")
            }
            Builtin::LocalID(axis) => {
                let below: u32 = size[..axis as usize].iter().product();
                let position = |index: &str| format!("{index} / {below} % {}", size[axis as usize]);
                match self.analysis.shape(id) {
                    Shape::Uniform => Data::Uniform(position("first")),
                    Shape::Linear(step) => Data::Linear(position("first"), step),
                    Shape::Varying => Data::Varying(format!(
                        "Mask::<{}>::count(first, 1).map(|index| {})",
                        self.lanes,
                        position("index")
                    )),
                }
            }
        }
    }

    /// Calls a function with operands, for one lane or a row.
    fn call(&self, is_row: bool, function: &str, operands: &[ValueID]) -> String {
        let operands: Vec<_> =
            operands.iter().map(|id| if is_row { self.row(*id) } else { self.leading(*id) }).collect();
        Self::apply(is_row, function, &operands)
    }

    /// Rows have functions of their own for what a trait does for one lane, and
    /// for some conversions; all others are called lane by lane.
    fn apply(is_row: bool, function: &str, operands: &[String]) -> String {
        let listed = operands.join(", ");
        if !is_row {
            return format!("{function}({listed})");
        }
        if let Some((ty, name)) = function.strip_prefix('<').and_then(|rest| rest.split_once(">::"))
            && let Some((ty, of @ ("Number" | "Integer" | "Float"))) = ty.split_once(" as ")
        {
            return format!("<{ty} as {of}Rows<V>>::{name}_row({listed})");
        }
        let whole = match function {
            "Half::round" => "round_to_halves",
            "Half::to_word" => "f32_to_halves",
            "Half::from_word" => "halves_to_f32",
            "Word::dot4_signed" => "dot4_signed",
            "Word::dot4_unsigned" => "dot4_unsigned",
            "<i32 as Convert<f32>>::convert" => "i32_to_f32",
            "<u32 as Convert<f32>>::convert" => "u32_to_f32",
            "<f32 as Convert<i32>>::convert" => "f32_to_i32",
            "<f32 as Convert<u32>>::convert" => "f32_to_u32",
            _ => "",
        };
        match operands {
            _ if !whole.is_empty() => format!("V::{whole}({listed})"),
            [a] if function == "<u32 as Convert<i32>>::convert" => format!("{a}.reinterpret::<i32>()"),
            [a] if function == "<i32 as Convert<u32>>::convert" => format!("{a}.reinterpret::<u32>()"),
            [a, b] => format!("{a}.zip({b}, {function})"),
            [a, b, c] => format!("{a}.zip3({b}, {c}, {function})"),
            _ => format!("{listed}.map({function})"),
        }
    }

    /// Computes a pure operation for one lane or a row.
    fn compute(&self, is_row: bool, scalar: Scalar, op: &Op) -> String {
        let ty = Self::lane_type(scalar);
        match op {
            Op::Unary(UnaryOp::Not, a) if scalar == Scalar::Bool && !is_row => format!("!{}", self.leading(*a)),
            Op::Unary(op, a) => {
                let function = match op {
                    UnaryOp::Neg => "Number>::neg",
                    UnaryOp::Abs => "Number>::abs",
                    UnaryOp::Not => "Integer>::not",
                    UnaryOp::CountOnes => "Integer>::count_ones",
                    UnaryOp::LeadingZeros => "Integer>::leading_zeros",
                    UnaryOp::TrailingZeros => "Integer>::trailing_zeros",
                    UnaryOp::ReverseBits => "Integer>::reverse_bits",
                    UnaryOp::Floor => "Float>::floor",
                    UnaryOp::Ceil => "Float>::ceil",
                    UnaryOp::Round => "Float>::round",
                    UnaryOp::Trunc => "Float>::trunc",
                    UnaryOp::Sqrt => "Float>::sqrt",
                    UnaryOp::Rsqrt => "Float>::rsqrt",
                    UnaryOp::Exp => return self.call(is_row, "Word::exp", &[*a]),
                    UnaryOp::Exp2 => return self.call(is_row, "Word::exp2", &[*a]),
                    UnaryOp::Ln => return self.call(is_row, "Word::ln", &[*a]),
                    UnaryOp::Log2 => return self.call(is_row, "Word::log2", &[*a]),
                    UnaryOp::Sin => return self.call(is_row, "Word::sin", &[*a]),
                    UnaryOp::Cos => return self.call(is_row, "Word::cos", &[*a]),
                    UnaryOp::Tanh => return self.call(is_row, "Word::tanh", &[*a]),
                    UnaryOp::DerivativeX | UnaryOp::DerivativeY => {
                        unreachable!("derivatives of kernels are made of shuffles")
                    }
                };
                self.call(is_row, &format!("<{ty} as {function}"), &[*a])
            }
            Op::Binary(op, a, b) if scalar == Scalar::Bool && !is_row => {
                let operator = match op {
                    BinaryOp::And => "&",
                    BinaryOp::Or => "|",
                    _ => "^",
                };
                format!("({} {operator} {})", self.leading(*a), self.leading(*b))
            }
            Op::Binary(op, a, b) => {
                let function = match op {
                    BinaryOp::Add => "Number>::add",
                    BinaryOp::Sub => "Number>::sub",
                    BinaryOp::Mul => "Number>::mul",
                    BinaryOp::Div => "Number>::div",
                    BinaryOp::Rem => "Number>::rem",
                    BinaryOp::Min => "Number>::min",
                    BinaryOp::Max => "Number>::max",
                    BinaryOp::And => "Integer>::and",
                    BinaryOp::Or => "Integer>::or",
                    BinaryOp::Xor => "Integer>::xor",
                    BinaryOp::Shl => "Integer>::shl",
                    BinaryOp::Shr => "Integer>::shr",
                    BinaryOp::Pow => return self.call(is_row, "Word::pow", &[*a, *b]),
                    BinaryOp::Atan2 => return self.call(is_row, "Word::atan2", &[*a, *b]),
                    BinaryOp::MulHigh if scalar.is_signed() => {
                        return self.call(is_row, "Word::mul_high_signed", &[*a, *b]);
                    }
                    BinaryOp::MulHigh => return self.call(is_row, "Word::mul_high_unsigned", &[*a, *b]),
                };
                self.call(is_row, &format!("<{ty} as {function}"), &[*a, *b])
            }
            Op::Compare(op, a, b) => {
                let function = match op {
                    CompareOp::Eq => "eq",
                    CompareOp::Ne => "ne",
                    CompareOp::Lt => "lt",
                    CompareOp::Le => "le",
                    CompareOp::Gt => "gt",
                    CompareOp::Ge => "ge",
                };
                let of = self.kernel.scalar(*a);
                let mut operands = [*a, *b].map(|id| if is_row { self.row(id) } else { self.leading(id) });
                let mut ty = Self::lane_type(of);
                if of == Scalar::Bool {
                    // As numbers: `false` is less.
                    ty = "u8";
                    operands = operands.map(|value| Self::stored(of, is_row, value));
                }
                let [a, b] = operands;
                let function = format!("<{ty} as Number>::{function}");
                Self::apply(is_row, &function, &[a, b])
            }
            Op::Select(condition, a, b) => {
                if is_row {
                    return format!("V::select({}, {}, {})", self.row(*condition), self.row(*a), self.row(*b));
                }
                let [condition, a, b] = [condition, a, b].map(|id| self.leading(*id));
                format!("if {condition} {{ {a} }} else {{ {b} }}")
            }
            Op::Fma(a, b, c) => self.call(is_row, &format!("<{ty} as Float>::fma"), &[*a, *b, *c]),
            Op::Cast(a) => self.cast(is_row, *a, scalar),
            Op::Bitcast(a) => {
                let from = self.kernel.scalar(*a);
                let value = if is_row { self.row(*a) } else { self.leading(*a) };
                self.reinterpret(is_row, from, scalar, &value)
            }
            Op::Dot4 { signed, a, b } => {
                self.call(is_row, if *signed { "Word::dot4_signed" } else { "Word::dot4_unsigned" }, &[*a, *b])
            }
            _ => unreachable!("not a pure operation"),
        }
    }

    /// The same bits as another type. A half is held as something else.
    pub(super) fn reinterpret(&self, is_row: bool, from: Scalar, to: Scalar, value: &str) -> String {
        let value = match from {
            Scalar::F16 => Self::apply(is_row, "Half::to_word", &[value.to_owned()]),
            _ => value.to_owned(),
        };
        let bits = |scalar: Scalar| Self::lane_type(if scalar == Scalar::F16 { Scalar::U16 } else { scalar });
        let value = match (bits(from), bits(to)) {
            (from, to) if from == to => value,
            (_, to) if is_row => format!("{value}.reinterpret::<{to}>()"),
            (from, to) => format!("<{from} as Reinterpret<{to}>>::reinterpret({value})"),
        };
        if to == Scalar::F16 { Self::apply(is_row, "Half::from_word", &[value]) } else { value }
    }

    fn cast(&self, is_row: bool, a: ValueID, to: Scalar) -> String {
        let from = self.kernel.scalar(a);
        let mut value = if is_row { self.row(a) } else { self.leading(a) };
        let mut held = Self::lane_type(from);
        match from {
            Scalar::Bool if is_row => value = format!("{value}.map(|mask| mask & 1)"),
            Scalar::Bool => value = format!("({value} as u32)"),
            Scalar::F16 if !self.is_rounded(a) => value = Self::apply(is_row, "Half::round", &[value]),
            // Numbers with a sign become floats at once on every processor,
            // those without in many steps on x86.
            Scalar::U32 if to.is_float() && self.is_below_sign(a, 4) => {
                value = Self::apply(is_row, "<u32 as Convert<i32>>::convert", &[value]);
                held = "i32";
            }
            _ => {}
        }
        if to == Scalar::F16 {
            if from == Scalar::F64 {
                return Self::apply(is_row, "Half::round_double", &[value]);
            }
            if from != Scalar::F16 {
                let single = Self::apply(is_row, &format!("<{held} as Convert<f32>>::convert"), &[value]);
                return Self::apply(is_row, "Half::round", &[single]);
            }
            return value;
        }
        Self::apply(is_row, &format!("<{held} as Convert<{}>>::convert", Self::lane_type(to)), &[value])
    }

    /// Whether a half is known to have no more digits than its type.
    fn is_rounded(&self, id: ValueID) -> bool {
        let definition = self.definitions[id.0 as usize];
        let is_exact = |op: &Op| {
            // (Private variables and arrays hold what was computed.)
            matches!(op, Op::Constant(_) | Op::Argument(_) | Op::Load(_) | Op::LoadShared { .. })
                || matches!(op, Op::Cast(_) | Op::Bitcast(_))
        };
        definition.as_ref().is_some_and(is_exact)
    }

    /// Whether a `U32` is known to be the same number as an `I32`.
    fn is_below_sign(&self, id: ValueID, depth: u32) -> bool {
        match self.definitions[id.0 as usize] {
            Some(Op::Constant(constant)) => constant.bits as u32 <= i32::MAX as u32,
            Some(Op::Cast(a)) => matches!(self.kernel.scalar(a), Scalar::Bool | Scalar::U8 | Scalar::U16),
            Some(Op::Binary(BinaryOp::And, a, b)) if depth > 0 => {
                self.is_below_sign(a, depth - 1) || self.is_below_sign(b, depth - 1)
            }
            Some(Op::Binary(BinaryOp::Or, a, b)) if depth > 0 => {
                self.is_below_sign(a, depth - 1) && self.is_below_sign(b, depth - 1)
            }
            Some(Op::Binary(BinaryOp::Shr, _, by)) => {
                matches!(self.definitions[by.0 as usize], Some(Op::Constant(by)) if !(by.bits as u32).is_multiple_of(32))
            }
            _ => false,
        }
    }
}
