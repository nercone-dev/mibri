use super::{
    Access, Arithmetic, Axis, BinaryOp, Block, Kernel, Operation, Parameter, Scalar, Shape, Statement, Target, UnaryOp,
    Value,
};
use crate::error::{Error, Result};

/// Checks that a kernel means something, and that a target can run it.
///
/// Engines rely on this: they take the types of operands and the existence of
/// parameters, variables and arrays for granted.
pub struct Validator<'a> {
    kernel: &'a Kernel,
    target: &'a Target,
    /// Whether each value can be used at this point.
    visible: Vec<bool>,
    defined: Vec<bool>,
    /// How many loops are around this point, and how many blocks.
    loops: u32,
    depth: u32,
}

impl<'a> Validator<'a> {
    /// The deepest nesting of blocks. Everything that goes through a kernel does so
    /// by recursion, and the stack of a thread is small.
    pub const DEPTH: u32 = 128;

    pub fn check(kernel: &'a Kernel, target: &'a Target) -> Result<()> {
        let buffers =
            kernel.parameters.iter().filter(|parameter| matches!(parameter, Parameter::Buffer { .. })).count();
        if buffers as u64 > target.buffers as u64 {
            return Self::fail(format!(
                "the kernel takes {buffers} buffers, and the device at most {}",
                target.buffers
            ));
        }
        let arrays: u64 = kernel.arrays.iter().map(|(scalar, length)| scalar.bytes() as u64 * *length as u64).sum();
        if arrays > target.arrays as u64 {
            return Self::fail(format!(
                "the arrays of the kernel take {arrays} bytes, and the device has {}",
                target.arrays
            ));
        }
        if kernel.arrays.iter().any(|(scalar, length)| *scalar == Scalar::Bool || *length == 0) {
            return Self::fail("an array has numbers, and at least one".to_owned());
        }
        let count = kernel.types.len();
        let mut validator =
            Self { kernel, target, visible: vec![false; count], defined: vec![false; count], loops: 0, depth: 0 };
        validator.block(&kernel.body)
    }

    fn fail<T>(message: String) -> Result<T> {
        Err(Error::Invalid(message))
    }

    fn block(&mut self, block: &Block) -> Result<()> {
        self.depth += 1;
        if self.depth > Self::DEPTH {
            return Self::fail(format!("blocks are nested more than {} deep", Self::DEPTH));
        }
        let mut defined = Vec::new();
        for statement in block {
            self.statement(statement, &mut defined)?;
        }
        for value in defined {
            self.visible[value.index()] = false;
        }
        self.depth -= 1;
        Ok(())
    }

    fn define(&mut self, value: Value, defined: &mut Vec<Value>) -> Result<()> {
        match self.defined.get_mut(value.index()) {
            Some(seen) if !*seen => *seen = true,
            _ => return Self::fail(format!("value {} is defined twice, or has no type", value.0)),
        }
        self.visible[value.index()] = true;
        defined.push(value);
        Ok(())
    }

    /// The type of a value that can be used here.
    fn scalar(&self, value: Value) -> Result<Scalar> {
        if !self.visible.get(value.index()).copied().unwrap_or(false) {
            return Self::fail(format!("value {} is used where it does not exist", value.0));
        }
        let scalar = self.kernel.types[value.index()];
        if scalar == Scalar::F64 && !self.target.float64 {
            return Err(Error::Unavailable("the device has no f64".to_owned()));
        }
        Ok(scalar)
    }

    fn expect(&self, value: Value, scalar: Scalar) -> Result<()> {
        let found = self.scalar(value)?;
        if found == scalar {
            return Ok(());
        }
        Self::fail(format!("value {} is a {}, where a {} is needed", value.0, found.name(), scalar.name()))
    }

    fn statement(&mut self, statement: &Statement, defined: &mut Vec<Value>) -> Result<()> {
        match statement {
            Statement::Compute(value, operation) => {
                let result = self.operation(operation)?;
                self.define(*value, defined)?;
                self.expect(*value, result)
            }
            Statement::StoreLocal(local, value) => match self.kernel.locals.get(local.0 as usize) {
                Some(scalar) => self.expect(*value, *scalar),
                None => Self::fail(format!("variable {} does not exist", local.0)),
            },
            Statement::StoreElement { array, index, value, checked } => {
                self.trusted(*checked)?;
                self.expect(*index, Scalar::U32)?;
                match self.kernel.arrays.get(array.0 as usize) {
                    Some((scalar, _)) => self.expect(*value, *scalar),
                    None => Self::fail(format!("array {} does not exist", array.0)),
                }
            }
            Statement::Store { access, value } => {
                let scalar = self.scalar(*value)?;
                self.access(access, scalar, true)
            }
            Statement::If(condition, then, otherwise) => {
                self.expect(*condition, Scalar::Bool)?;
                self.block(then)?;
                self.block(otherwise)
            }
            Statement::Loop(body) => {
                self.loops += 1;
                self.block(body)?;
                self.loops -= 1;
                Ok(())
            }
            Statement::For { counter, start, end, body } => {
                let scalar = self.scalar(*start)?;
                self.expect(*end, scalar)?;
                if !scalar.is_integer() {
                    return Self::fail("a loop counts with integers".to_owned());
                }
                let mut inner = Vec::new();
                self.define(*counter, &mut inner)?;
                self.expect(*counter, scalar)?;
                self.loops += 1;
                self.block(body)?;
                self.loops -= 1;
                self.visible[counter.index()] = false;
                Ok(())
            }
            Statement::Break | Statement::Continue if self.loops == 0 => {
                Self::fail("`break` and `continue` stand in loops".to_owned())
            }
            Statement::Break | Statement::Continue | Statement::Return => Ok(()),
        }
    }

    /// Refuses an access without a check in a kernel that does not vouch for it.
    fn trusted(&self, checked: bool) -> Result<()> {
        match checked || self.kernel.trusted {
            true => Ok(()),
            false => Self::fail("an access is not checked, and nothing `unsafe` said that it may be".to_owned()),
        }
    }

    /// Checks a place in a buffer that a scalar is read from or written to.
    fn access(&self, access: &Access, scalar: Scalar, writes: bool) -> Result<()> {
        self.expect(access.index, Scalar::U32)?;
        self.trusted(access.checked)?;
        if access.checked && access.displacement != 0 {
            return Self::fail("an element beside an index is only named where it was shown to be inside".to_owned());
        }
        match self.kernel.parameters.get(access.buffer as usize) {
            Some(Parameter::Buffer { writable: false, .. }) if writes => {
                Self::fail(format!("parameter {} is a buffer that the kernel only reads", access.buffer))
            }
            Some(Parameter::Buffer { stride, .. }) if access.offset as u64 + scalar.bytes() as u64 > *stride as u64 => {
                Self::fail(format!(
                    "an element of parameter {} has no {} at {}",
                    access.buffer,
                    scalar.name(),
                    access.offset
                ))
            }
            Some(Parameter::Buffer { stride, .. }) if !(access.offset | *stride).is_multiple_of(scalar.bytes()) => {
                Self::fail(format!(
                    "a {} of parameter {} does not lie at a multiple of its size",
                    scalar.name(),
                    access.buffer
                ))
            }
            Some(Parameter::Buffer { .. }) if scalar == Scalar::Bool => Self::fail("buffers hold no bool".to_owned()),
            Some(Parameter::Buffer { .. }) => Ok(()),
            _ => Self::fail(format!("parameter {} is no buffer", access.buffer)),
        }
    }

    /// Checks an operation, and gives the type of its value.
    fn operation(&self, operation: &Operation) -> Result<Scalar> {
        let unsuitable =
            |what: &str, scalar: Scalar| Self::fail(format!("{what} does not exist for {}", scalar.name()));
        match *operation {
            Operation::Constant(scalar, bits) if bits & !scalar.mask() != 0 => {
                return Self::fail(format!("a constant has more bits than a {}", scalar.name()));
            }
            Operation::Constant(..) | Operation::Size(_) => {}
            Operation::Parameter(parameter) => {
                if !matches!(self.kernel.parameters.get(parameter as usize), Some(Parameter::Value(_))) {
                    return Self::fail(format!("parameter {parameter} is no value"));
                }
            }
            Operation::Length(buffer) => {
                if !matches!(self.kernel.parameters.get(buffer as usize), Some(Parameter::Buffer { .. })) {
                    return Self::fail(format!("parameter {buffer} is no buffer"));
                }
            }
            Operation::Id(axis) => {
                if axis == Axis::X && self.kernel.shape == Shape::Row {
                    return Self::fail("a kernel for rows counts along x itself".to_owned());
                }
            }
            Operation::Bound(_) => {
                if self.kernel.shape != Shape::Row {
                    return Self::fail("only kernels for rows have the ends of one".to_owned());
                }
            }
            Operation::Unary(op, a) => {
                let scalar = self.scalar(a)?;
                let exists = match op {
                    UnaryOp::Neg => scalar != Scalar::Bool,
                    UnaryOp::Not => !scalar.is_float(),
                    UnaryOp::Abs => scalar.is_signed() || scalar.is_float(),
                    UnaryOp::Sqrt | UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Trunc | UnaryOp::RoundEven => {
                        scalar.is_float()
                    }
                    UnaryOp::CountOnes | UnaryOp::LeadingZeros | UnaryOp::TrailingZeros => scalar.is_integer(),
                };
                if !exists {
                    return unsuitable(&format!("{op:?}"), scalar);
                }
            }
            Operation::Binary(op, a, b) => {
                let scalar = self.scalar(a)?;
                self.expect(b, scalar)?;
                let exists = match op {
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Min | BinaryOp::Max => {
                        scalar != Scalar::Bool
                    }
                    BinaryOp::Lt | BinaryOp::Le => scalar != Scalar::Bool,
                    BinaryOp::Rem | BinaryOp::Shl | BinaryOp::Shr => scalar.is_integer(),
                    BinaryOp::And | BinaryOp::Or | BinaryOp::Xor => !scalar.is_float(),
                    BinaryOp::Eq | BinaryOp::Ne => true,
                };
                if !exists {
                    return unsuitable(&format!("{op:?}"), scalar);
                }
            }
            Operation::Select(condition, a, b) => {
                self.expect(condition, Scalar::Bool)?;
                self.expect(b, self.scalar(a)?)?;
            }
            Operation::Cast(a, to) => {
                if to == Scalar::Bool {
                    return unsuitable("a conversion to it", to);
                }
                self.scalar(a)?;
            }
            Operation::Bitcast(a, to) => {
                let from = self.scalar(a)?;
                if !Arithmetic::can_bitcast(from, to) {
                    return Self::fail(format!("a {} has not the bits of a {}", from.name(), to.name()));
                }
            }
            Operation::Load { access, scalar, .. } => self.access(&access, scalar, false)?,
            Operation::LoadLocal(local) => {
                if self.kernel.locals.get(local.0 as usize).is_none() {
                    return Self::fail(format!("variable {} does not exist", local.0));
                }
            }
            Operation::LoadElement { array, index, checked } => {
                self.trusted(checked)?;
                self.expect(index, Scalar::U32)?;
                if self.kernel.arrays.get(array.0 as usize).is_none() {
                    return Self::fail(format!("array {} does not exist", array.0));
                }
            }
            Operation::Atomic { access, value, .. } => {
                let scalar = self.scalar(value)?;
                if !scalar.is_integer() {
                    return unsuitable("this atomic operation", scalar);
                }
                self.atomic(&access, scalar)?;
            }
            Operation::CompareExchange { access, expected, new } => {
                let scalar = self.scalar(new)?;
                self.expect(expected, scalar)?;
                self.atomic(&access, scalar)?;
            }
        }
        let result = self.kernel.result(operation);
        if result == Scalar::F64 && !self.target.float64 {
            return Err(Error::Unavailable("the device has no f64".to_owned()));
        }
        Ok(result)
    }

    fn atomic(&self, access: &Access, scalar: Scalar) -> Result<()> {
        match scalar.bytes() {
            4 => {}
            8 if self.target.atomic64 => {}
            8 => return Err(Error::Unavailable("the device has no atomic operations of 64 bits".to_owned())),
            _ => return Self::fail(format!("atomic operations do not exist for {}", scalar.name())),
        }
        self.access(access, scalar, true)
    }
}
