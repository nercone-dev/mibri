use crate::ir::{AtomicOp, Axis, Kernel, Parameter, Scalar, Target, UnaryOp};
use std::fmt::Write;

/// A language of the family of C++ that kernels are written in. Everything that
/// the languages say differently is here.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Dialect {
    /// The Metal Shading Language, from version 3.2 on.
    MSL,
    /// The C++ of HIP, from version 6 on.
    HIP,
}

impl Dialect {
    /// The most bytes of arguments that a kernel in HIP takes as its parameter,
    /// which is what HIP promises. The parameter of a kernel with more is the
    /// address of its block.
    pub const PARAMETER: usize = 4096;

    /// What kernels in this language can use.
    pub const fn target(self) -> Target {
        match self {
            // Metal binds 31 buffers, and the first is the block of arguments. It has
            // no `double`, and of the atomic operations of 64 bits only the minimum
            // and the maximum.
            Self::MSL => Target { buffers: 30, ..Target::gpu(false, false) },
            Self::HIP => Target::gpu(true, true),
        }
    }

    /// What every kernel begins with: the definitions that its code uses.
    pub(super) const fn prelude(self) -> &'static str {
        match self {
            Self::MSL => include_str!("prelude.metal"),
            Self::HIP => include_str!("prelude.hip"),
        }
    }

    /// The name of a type.
    pub(super) const fn scalar(self, scalar: Scalar) -> &'static str {
        match (self, scalar) {
            (_, Scalar::Bool) => "bool",
            (_, Scalar::U8) => "uchar",
            (_, Scalar::U16) => "ushort",
            (_, Scalar::U32) => "uint",
            (Self::MSL, Scalar::U64) => "ulong",
            (Self::HIP, Scalar::U64) => "mibri_ulong",
            (Self::MSL, Scalar::I8) => "char",
            // (Whether `char` has a sign depends on the system in C++.)
            (Self::HIP, Scalar::I8) => "signed char",
            (_, Scalar::I16) => "short",
            (_, Scalar::I32) => "int",
            (Self::MSL, Scalar::I64) => "long",
            (Self::HIP, Scalar::I64) => "mibri_long",
            (_, Scalar::F32) => "float",
            (_, Scalar::F64) => "double",
        }
    }

    /// What a literal of an unsigned integer of 64 bits ends with.
    pub(super) const fn suffix(self) -> &'static str {
        match self {
            Self::MSL => "ul",
            Self::HIP => "ull",
        }
    }

    /// A value as another type of the same size with the same bits.
    pub(super) fn bitcast(self, to: Scalar, value: &str) -> String {
        match self {
            Self::MSL => format!("as_type<{}>({value})", self.scalar(to)),
            Self::HIP => format!("__builtin_bit_cast({}, {value})", self.scalar(to)),
        }
    }

    /// The difference of two floats.
    pub(super) fn subtract(self, a: &str, b: &str) -> String {
        match self {
            Self::MSL => format!("{a} - {b}"),
            Self::HIP => format!("mibri_subtract({a}, {b})"),
        }
    }

    /// The quotient or the remainder of two integers of a type, where the divisor
    /// is not zero and the quotient is one of the type.
    pub(super) fn divide(self, scalar: Scalar, remainder: bool, a: &str, b: &str) -> String {
        match (self, scalar, remainder) {
            (Self::MSL, Scalar::U32 | Scalar::U64 | Scalar::I64, false) => format!("mibri_divide({a}, {b})"),
            (Self::MSL, Scalar::U32 | Scalar::U64 | Scalar::I64, true) => format!("mibri_remainder({a}, {b})"),
            (_, _, false) => format!("({})({a} / {b})", self.scalar(scalar)),
            (_, _, true) => format!("({})({a} % {b})", self.scalar(scalar)),
        }
    }

    /// The function of a unary operation that is one. Those that count bits take
    /// an unsigned integer and give one of the same type.
    pub(super) fn function(self, op: UnaryOp) -> &'static str {
        match (self, op) {
            (Self::MSL, UnaryOp::Abs) => "fabs",
            (Self::MSL, UnaryOp::Sqrt) => "sqrt",
            (Self::MSL, UnaryOp::Floor) => "floor",
            (Self::MSL, UnaryOp::Ceil) => "ceil",
            (Self::MSL, UnaryOp::Trunc) => "trunc",
            (Self::MSL, UnaryOp::RoundEven) => "rint",
            (Self::HIP, UnaryOp::Abs) => "mibri_abs",
            (Self::HIP, UnaryOp::Sqrt) => "mibri_sqrt",
            (Self::HIP, UnaryOp::Floor) => "mibri_floor",
            (Self::HIP, UnaryOp::Ceil) => "mibri_ceil",
            (Self::HIP, UnaryOp::Trunc) => "mibri_trunc",
            (Self::HIP, UnaryOp::RoundEven) => "mibri_round_even",
            (_, UnaryOp::CountOnes) => "mibri_count_ones",
            (_, UnaryOp::LeadingZeros) => "mibri_leading_zeros",
            (_, UnaryOp::TrailingZeros) => "mibri_trailing_zeros",
            (_, UnaryOp::Neg | UnaryOp::Not) => unreachable!("written as operators"),
        }
    }

    /// The first lines of the function `entry`. They define `arguments`, the slots of
    /// the kernel, and for each parameter `n` that is a buffer `bn`, its first
    /// byte.
    pub(super) fn head(self, entry: &str, kernel: &Kernel) -> String {
        match self {
            Self::MSL => {
                let mut head = format!("kernel void {entry}(constant ulong* arguments [[buffer(0)]], ");
                let buffers = (0..)
                    .zip(&kernel.parameters)
                    .filter(|(_, parameter)| matches!(parameter, Parameter::Buffer { .. }));
                for (binding, (number, _)) in (1..).zip(buffers) {
                    let _ = write!(head, "device uchar* p{number} [[buffer({binding})]], ");
                }
                head.push_str("uint3 position [[thread_position_in_grid]]) {\n");
                // Metal takes it for granted that the buffers of two parameters share no
                // memory, and kernels may get one buffer twice. So the compiler does not get
                // to see where the pointers come from: the slot of the address holds zero.
                for (number, (parameter, slot)) in kernel.parameters.iter().zip(kernel.slots().0).enumerate() {
                    if let Parameter::Buffer { .. } = parameter {
                        let _ = writeln!(
                            head,
                            "    device uchar* b{number} = (device uchar*)((ulong)p{number} + arguments[{slot}]);"
                        );
                    }
                }
                head
            }
            Self::HIP => {
                let (slots, count) = kernel.slots();
                let mut head = format!("extern \"C\" __global__ void {entry}(");
                match count as usize * 8 > Self::PARAMETER {
                    true => head.push_str("const mibri_ulong* arguments) {\n"),
                    false => {
                        let _ = writeln!(head, "const mibri_block<{count}> block) {{");
                        head.push_str("    const mibri_ulong* arguments = block.slots;\n");
                    }
                }
                for (number, (parameter, slot)) in kernel.parameters.iter().zip(slots).enumerate() {
                    if let Parameter::Buffer { .. } = parameter {
                        let _ = writeln!(head, "    uchar* b{number} = (uchar*)arguments[{slot}];");
                    }
                }
                head
            }
        }
    }

    /// The position of the invocation among those that the device started.
    pub(super) const fn position(self, axis: Axis) -> &'static str {
        match (self, axis) {
            (Self::MSL, Axis::X) => "position.x",
            (Self::MSL, Axis::Y) => "position.y",
            (Self::MSL, Axis::Z) => "position.z",
            (Self::HIP, Axis::X) => "(mibri_ulong)blockIdx.x * blockDim.x + threadIdx.x",
            (Self::HIP, Axis::Y) => "(mibri_ulong)blockIdx.y * blockDim.y + threadIdx.y",
            (Self::HIP, Axis::Z) => "(mibri_ulong)blockIdx.z * blockDim.z + threadIdx.z",
        }
    }

    /// The buffer of parameter `buffer` as a pointer to elements of a type.
    pub(super) fn pointer(self, buffer: u32, element: &str) -> String {
        match self {
            Self::MSL => format!("((device mibri_place<{element}>::type*)b{buffer})"),
            Self::HIP => format!("(({element}*)b{buffer})"),
        }
    }

    /// The type that atomic operations take a pointer to, for an integer of a size
    /// that has them.
    pub(super) const fn atomic_type(self, scalar: Scalar) -> &'static str {
        match (self, scalar.is_signed()) {
            (Self::MSL, true) => "atomic_int",
            (Self::MSL, false) => "atomic_uint",
            (Self::HIP, _) => self.scalar(scalar),
        }
    }

    /// An atomic operation, which gives the old value.
    pub(super) fn atomic(self, op: AtomicOp, place: &str, value: &str) -> String {
        let name = match op {
            AtomicOp::Add => "fetch_add",
            AtomicOp::And => "fetch_and",
            AtomicOp::Or => "fetch_or",
            AtomicOp::Xor => "fetch_xor",
            AtomicOp::Min => "fetch_min",
            AtomicOp::Max => "fetch_max",
            AtomicOp::Exchange => "exchange",
        };
        match self {
            Self::MSL => format!("atomic_{name}_explicit({place}, {value}, memory_order_relaxed)"),
            Self::HIP => format!("__hip_atomic_{name}({place}, {value}, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)"),
        }
    }

    /// A statement that changes nothing, and that a compiler takes for something
    /// that others may see. `None` where an option of the compiler says that loops
    /// need not end.
    pub(super) const fn fence(self) -> Option<&'static str> {
        match self {
            Self::MSL => Some("atomic_thread_fence(mem_flags::mem_none, memory_order_relaxed, thread_scope_thread);"),
            Self::HIP => None,
        }
    }
}
