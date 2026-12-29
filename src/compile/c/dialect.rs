//! What the two languages call differently.

use crate::ir::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    Metal,
    HIP,
}

impl Dialect {
    pub(super) fn type_name(self, scalar: Scalar) -> &'static str {
        match (self, scalar) {
            (_, Scalar::Bool) => "bool",
            (Self::Metal, Scalar::I8) => "char",
            (Self::HIP, Scalar::I8) => "signed char",
            (_, Scalar::U8) => "uchar",
            (_, Scalar::I16) => "short",
            (_, Scalar::U16) => "ushort",
            (_, Scalar::I32) => "int",
            (_, Scalar::U32) => "uint",
            // On Windows a `long` of HIP has 32 bits, also on the device.
            (Self::Metal, Scalar::I64) => "long",
            (Self::HIP, Scalar::I64) => "mibri_long",
            (Self::Metal, Scalar::U64) => "ulong",
            (Self::HIP, Scalar::U64) => "mibri_ulong",
            (Self::Metal, Scalar::F16) => "half",
            (Self::HIP, Scalar::F16) => "mibri_half",
            (_, Scalar::F32) => "float",
            (_, Scalar::F64) => "double",
        }
    }

    /// The end of literals of 64 bits.
    pub(super) fn long_suffix(self) -> &'static str {
        match self {
            Self::Metal => "l",
            Self::HIP => "ll",
        }
    }

    pub(super) fn bitcast(self, to: Scalar, value: &str) -> String {
        let to = self.type_name(to);
        match self {
            Self::Metal => format!("as_type<{to}>({value})"),
            Self::HIP => format!("__builtin_bit_cast({to}, {value})"),
        }
    }

    pub(super) fn builtin(self, builtin: Builtin) -> &'static str {
        match self {
            Self::Metal => match builtin {
                Builtin::LocalID(0) => "local_id.x",
                Builtin::LocalID(1) => "local_id.y",
                Builtin::LocalID(_) => "local_id.z",
                Builtin::GroupID(0) => "group_id.x",
                Builtin::GroupID(1) => "group_id.y",
                Builtin::GroupID(_) => "group_id.z",
                Builtin::GroupCount(0) => "group_count.x",
                Builtin::GroupCount(1) => "group_count.y",
                Builtin::GroupCount(_) => "group_count.z",
                Builtin::Lane => "lane",
                Builtin::SubgroupSize => "subgroup_size",
                Builtin::SubgroupID => "subgroup_id",
                Builtin::SubgroupCount => "subgroup_count",
                Builtin::GroupsInRow => "1u",
                Builtin::VertexIndex => "vertex_index",
                Builtin::InstanceIndex => "instance_index",
            },
            Self::HIP => match builtin {
                Builtin::LocalID(0) => "threadIdx.x",
                Builtin::LocalID(1) => "threadIdx.y",
                Builtin::LocalID(_) => "threadIdx.z",
                Builtin::GroupID(0) => "blockIdx.x",
                Builtin::GroupID(1) => "blockIdx.y",
                Builtin::GroupID(_) => "blockIdx.z",
                Builtin::GroupCount(0) => "gridDim.x",
                Builtin::GroupCount(1) => "gridDim.y",
                Builtin::GroupCount(_) => "gridDim.z",
                Builtin::Lane => "mibri_lane()",
                Builtin::SubgroupSize => "MIBRI_LANES",
                Builtin::SubgroupID => "mibri_local_index() / MIBRI_LANES",
                Builtin::SubgroupCount => "(blockDim.x * blockDim.y * blockDim.z + MIBRI_LANES - 1) / MIBRI_LANES",
                Builtin::GroupsInRow => "1u",
                Builtin::VertexIndex | Builtin::InstanceIndex => "0",
            },
        }
    }

    /// A scalar of the argument block.
    pub(super) fn argument(self, offset: u32, scalar: Scalar) -> String {
        let name = self.type_name(scalar);
        match self {
            Self::Metal => format!("*(constant {name}*)(args + {offset})"),
            Self::HIP => format!("*(const {name}*)(args.bytes + {offset})"),
        }
    }

    /// Declares the buffer whose address is in the argument block.
    pub(super) fn buffer(self, name: &str, offset: u32) -> String {
        match self {
            Self::Metal => format!("device uchar* {name} = *(device uchar* constant*)(args + {offset});"),
            Self::HIP => format!("uchar* {name} = *(uchar* const*)(args.bytes + {offset});"),
        }
    }

    /// What pointers to elements of buffers begin with.
    pub(super) fn buffer_space(self) -> &'static str {
        match self {
            Self::Metal => "device ",
            Self::HIP => "",
        }
    }

    /// Declares an array in shared memory.
    pub(super) fn shared_array(self, element: Scalar, name: &str, length: u32) -> String {
        let element = self.type_name(element);
        match self {
            Self::Metal => format!("threadgroup {element} {name}[{length}];"),
            Self::HIP => format!("__shared__ {element} {name}[{length}] __attribute__((aligned(16)));"),
        }
    }

    /// The pointer as atomic operations take it.
    pub(super) fn atomic_pointer(self, place: &MemoryPlace, scalar: Scalar, pointer: String) -> String {
        let space = match (self, place) {
            (Self::HIP, _) => return pointer,
            (Self::Metal, MemoryPlace::Buffer(_)) => "device",
            (Self::Metal, MemoryPlace::Shared { .. }) => "threadgroup",
        };
        format!("({space} atomic_{}*){pointer}", self.type_name(scalar))
    }

    pub(super) fn atomic(self, op: AtomicOp, pointer: &str, value: &str) -> String {
        let name = match op {
            AtomicOp::Load => "load",
            AtomicOp::Store => "store",
            AtomicOp::Add => "fetch_add",
            AtomicOp::Sub => "fetch_sub",
            AtomicOp::Min => "fetch_min",
            AtomicOp::Max => "fetch_max",
            AtomicOp::And => "fetch_and",
            AtomicOp::Or => "fetch_or",
            AtomicOp::Xor => "fetch_xor",
            AtomicOp::Exchange => "exchange",
        };
        let call = |arguments: &str| match self {
            Self::Metal => format!("atomic_{name}_explicit({arguments}, memory_order_relaxed)"),
            Self::HIP => format!("__hip_atomic_{name}({arguments}, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)"),
        };
        match op {
            AtomicOp::Load => call(pointer),
            AtomicOp::Store => format!("({}, {value})", call(&format!("{pointer}, {value}"))),
            _ => call(&format!("{pointer}, {value}")),
        }
    }

    pub(super) fn barrier(self) -> &'static str {
        match self {
            Self::Metal => {
                "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device | mem_flags::mem_texture);"
            }
            Self::HIP => "__syncthreads();",
        }
    }

    /// Calls a function of the standard library. HIP's has none for halves, so
    /// these are computed as `float`.
    pub(super) fn call(self, scalar: Scalar, name: &str, arguments: &[&str]) -> String {
        match (self, scalar) {
            (Self::Metal, _) | (Self::HIP, Scalar::F64) => format!("{name}({})", arguments.join(", ")),
            (Self::HIP, Scalar::F16) => {
                format!(
                    "(mibri_half){name}f({})",
                    arguments.iter().map(|a| format!("(float){a}")).collect::<Vec<_>>().join(", ")
                )
            }
            (Self::HIP, _) => format!("{name}f({})", arguments.join(", ")),
        }
    }

    /// The function that multiplies and adds with one rounding.
    pub(super) fn fma(self, scalar: Scalar) -> &'static str {
        match (self, scalar) {
            (Self::Metal, _) => "fma",
            (Self::HIP, Scalar::F16) => "__builtin_fmaf16",
            (Self::HIP, Scalar::F64) => "__builtin_fma",
            (Self::HIP, _) => "__builtin_fmaf",
        }
    }
}
