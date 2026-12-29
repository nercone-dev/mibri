//! From the body of an invocation to a kernel.

use super::{Body, Invocation};
use crate::error::{Error, Result};
use crate::ir::{BinaryOp, Builder, Builtin, CompareOp, Kernel, Op, Scalar, Stage, Statement, Target};
use crate::kernel::FragmentInput;

impl Invocation {
    /// Runs the body as part of a kernel that is already being built.
    pub(crate) fn describe(&self) {
        match &self.body {
            Body::Static(body) => body(),
            Body::Shared(body) => body(),
        }
    }

    /// The kernel for a target.
    pub fn build(&self, target: &Target) -> Result<Kernel> {
        Builder::build(self.name, self.stage, self.key.workgroup, target, || {
            Builder::with(Builder::open);
            self.describe();
            Self::start_depth();
            Builder::with(|b| {
                let body = b.close();
                if self.stage == Stage::Compute {
                    Self::guard(b, body);
                } else {
                    // What a shader gives is read at its end.
                    let body = b.contain_exits(body);
                    body.into_iter().for_each(|s| b.push(s));
                }
            });
        })
        .map_err(Error::Kernel)
    }

    /// Lets the depth a fragment shader may set start as the interpolated one.
    fn start_depth() {
        let Some(id) = Builder::with(|b| b.interface().depth) else { return };
        let body = Builder::with(Builder::close);
        Builder::with(Builder::open);
        let value = FragmentInput::position().z().id();
        Builder::with(|b| {
            b.push(Statement::StoreLocal { id, index: None, value });
            body.into_iter().for_each(|s| b.push(s));
        });
    }

    /// Leaves out the invocations of the last workgroups that nobody asked
    /// for. Kernels that work together are only dispatched in whole groups.
    fn guard(b: &mut Builder, body: Vec<Statement>) {
        let is_collective = |s: &Statement| matches!(s, Statement::Barrier) || s.is_collective();
        let workgroup = b.kernel().workgroup;
        // Decided here, for the kernel and those who dispatch it: later the
        // operation may turn out to be unused.
        let collective = !b.kernel().shared.is_empty() || body.iter().any(|s| s.contains(&is_collective));
        b.set_collective(collective);
        if collective || workgroup == [1; 3] {
            body.into_iter().for_each(|s| b.push(s));
            return;
        }
        let mut inside = None;
        for axis in (0..3u8).filter(|axis| workgroup[*axis as usize] > 1) {
            let size = b.emit(Scalar::U32, Op::Argument(Kernel::dispatch_size(axis)));
            let group = b.group_id(axis);
            let local = b.emit(Scalar::U32, Op::Builtin(Builtin::LocalID(axis)));
            let width = b.u32(workgroup[axis as usize]);
            let first = b.binary(BinaryOp::Mul, group, width);
            let id = b.binary(BinaryOp::Add, first, local);
            let below = b.compare(CompareOp::Lt, id, size);
            inside = Some(match inside {
                Some(inside) => b.binary(BinaryOp::And, inside, below),
                None => below,
            });
        }
        match inside {
            Some(condition) => b.push(Statement::If { condition, then: body, otherwise: Vec::new() }),
            None => body.into_iter().for_each(|s| b.push(s)),
        }
    }
}
