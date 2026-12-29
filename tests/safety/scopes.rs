//! What belongs to a kernel or a block is not used outside of it, and panics end what they interrupt.

use super::*;
use mibri::ir::{Address, Op, Statement};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};

/// What was made in one kernel means something else in another.
#[test]
fn nothing_leaves_its_kernel() {
    Devices::each(|device| {
        let whole = device.buffer_from(&[7u32; 64]).unwrap();
        let bytes: Buffer<u8> = whole.cast().unwrap();
        let view = Arc::new(Mutex::new(None));
        let place = Arc::new(Mutex::new(None));
        let handle = Arc::new(Mutex::new(None));
        let texture = device.texture(TextureDescriptor::new(TextureFormat::RGBA8Unorm, 1, 1)).unwrap();
        let mut first = Invocation::new(Stage::Compute, "first", "tests/safety/scopes.rs, first");
        first.buffer(&whole, Access::ReadWrite);
        first.texture::<Texture2D>(&texture);
        let kept = (view.clone(), place.clone(), handle.clone());
        first.body(move || {
            let own = View::<u32>::parameter(Access::ReadWrite);
            *kept.0.lock().unwrap() = Some(own);
            *kept.1.lock().unwrap() = Some(own.at(1u32));
            *kept.2.lock().unwrap() = Some(Texture2D::parameter());
        });
        device.run(first, 1).unwrap();
        let uses: [Box<dyn Fn() + Send + Sync>; 5] = [
            Box::new({
                let view = view.clone();
                move || view.lock().unwrap().unwrap().at(40u32).set(1)
            }),
            Box::new({
                let view = view.clone();
                move || view.lock().unwrap().unwrap().slice(1u64, 2u32).at(0u32).set(1)
            }),
            Box::new({
                let place = place.clone();
                move || place.lock().unwrap().unwrap().set(1)
            }),
            Box::new({
                let place = place.clone();
                move || {
                    let _ = place.lock().unwrap().unwrap().atomic_add(1);
                }
            }),
            Box::new(move || {
                let _ = 0u64.constant();
                let texel = handle.lock().unwrap().unwrap().load(uint2(0, 0), 0);
                View::<u8>::parameter(Access::ReadWrite).at(0u32).set(texel.x().cast::<u8>());
            }),
        ];
        for (number, body) in uses.into_iter().enumerate() {
            let location: &'static str = ["0", "1", "2", "3", "4"][number];
            let mut second = Invocation::new(Stage::Compute, "second", location);
            second.buffer(&bytes.slice(..16), Access::ReadWrite);
            second.body(move || {
                if number < 4 {
                    View::<u8>::parameter(Access::ReadWrite);
                }
                body();
            });
            assert!(device.run(second, 1).is_err(), "{number}");
        }
        assert_eq!(whole.read().unwrap(), [7; 64]);
    });
}

/// A branch that is not taken is not even described, so nothing of it is left
/// that later values could be mistaken for.
#[test]
fn nothing_leaves_a_branch_that_is_not_taken() {
    Devices::each(|device| {
        let out = device.buffer::<u32>(1).unwrap();
        let mut invocation = Invocation::new(Stage::Compute, "stale", "tests/safety/scopes.rs, stale");
        invocation.buffer(&out, Access::ReadWrite);
        invocation.body(|| {
            let out = View::<u32>::parameter(Access::ReadWrite);
            let kept = std::cell::Cell::new(None);
            Flow::for_each(Flow::range::<u32>(0, 1), |_| {
                mibri::support::Support::if_else_leaving(true, true, Flow::break_loop, || {
                    kept.set(Some(out.slice(0u64, 1u32)))
                });
            });
            assert!(kept.get().is_none());
            out.at(0u32).set(1);
        });
        device.run(invocation, 1).unwrap();
        assert_eq!(out.read().unwrap(), [1]);
    });
}

#[kernel(workgroup = 4)]
fn smuggled_variable(texture: Texture2D, on: u32, out: &mut [f32]) {
    let slot = host!(std::cell::Cell::new(None));
    if on != 0 {
        host!(slot.set(Some(Flow::variable(texture))));
    }
    let texture = host!(slot.get().unwrap().get());
    out[Global::id().x] = texture.load(uint2(1, 1), 0).x;
}

#[kernel(workgroup = 4)]
fn smuggled_array(texture: Texture2D, on: u32, out: &mut [f32]) {
    let slot = host!(std::cell::Cell::new(None));
    if on != 0 {
        host!(slot.set(Some(Flow::array(texture, 4))));
    }
    let texture = host!(slot.get().unwrap().at(1u32).get());
    out[Global::id().x] = texture.load(uint2(1, 1), 0).x;
}

/// Where the block did not run they were never written, and a handle that is
/// zero, or left over, leads anywhere.
#[test]
fn variables_do_not_leave_their_block() {
    Devices::each(|device| {
        let texture = device.texture(TextureDescriptor::new(TextureFormat::R8Unorm, 4, 4)).unwrap();
        let out = device.buffer::<f32>(4).unwrap();
        for kernel in [smuggled_variable(&texture, 0, &out), smuggled_array(&texture, 0, &out)] {
            let error = device.run(kernel, 4).unwrap_err();
            assert!(matches!(&error, Error::Kernel(message) if message.contains("block")), "{error}");
        }
    });
}

/// What a panic leaves behind does not take the checks from what comes after it.
#[test]
fn caught_panics_leave_the_checks() {
    Devices::each(|device| {
        let build = |panics: bool| {
            let mut invocation = Invocation::new(Stage::Compute, "caught", "tests/safety/scopes.rs caught");
            invocation.body(move || {
                let (values, out) = (View::<u32>::parameter(Access::Read), View::<u32>::parameter(Access::ReadWrite));
                if panics {
                    // SAFETY: nothing is accessed.
                    let caught = catch_unwind(AssertUnwindSafe(|| unsafe { Language::unchecked(|| panic!("caught")) }));
                    assert!(caught.is_err());
                }
                let i = Global::id().x();
                Variable::set(&out.at(i), Variable::get(&values.at(i + 1000)));
            });
            let kernel = invocation.build(device.backend().target()).unwrap();
            let is_checked = |statement: &Statement| {
                matches!(statement, Statement::Let(_, Op::Load(Address { bound: Some(_), .. })))
            };
            kernel.contains(&is_checked)
        };
        assert!(build(false) && build(true));
    });
}

/// A branch that a panic ended is not a kernel.
#[test]
fn caught_panics_in_branches_are_errors() {
    let device = &Devices::all()[0];
    let mut invocation = Invocation::new(Stage::Compute, "half", "tests/safety/scopes.rs half");
    invocation.body(|| {
        let first = Global::id().x().compare(CompareOp::Eq, 0);
        let _ = catch_unwind(AssertUnwindSafe(|| Flow::if_then(first, || panic!("caught"))));
    });
    assert!(invocation.build(device.backend().target()).is_err());
}

/// A value says what type it has only as long as nobody claims another one. A store of it must not
/// reach what lies behind its element.
#[test]
fn values_do_not_change_their_type() {
    Devices::each(|device| {
        let whole = device.buffer_from(&[0x5au8; 24]).unwrap();
        let first = |kept: Arc<Mutex<Option<Expr<u8>>>>| {
            let own: Buffer<u8> = whole.slice(..8);
            let mut first = Invocation::new(Stage::Compute, "first", "tests/safety/scopes.rs, small");
            first.buffer(&own, Access::ReadWrite);
            first.body(move || {
                let value = View::<u8>::parameter(Access::ReadWrite).at(0u32).get();
                *kept.lock().unwrap() = Some(value);
            });
            device.run(first, 1).unwrap();
        };
        let kept = Arc::new(Mutex::new(None));
        first(kept.clone());
        let claimed = |value: Expr<u64>| Expr::<u8>::new(value.id());
        let carried = move |value: Expr<u64>| {
            // (The number of the value from the other kernel, if it is there, is that of a large one here.)
            let small: Expr<u8> = kept.lock().unwrap().unwrap();
            if small.id().0 <= value.id().0 { small } else { Expr::new(value.id()) }
        };
        let bodies: [Box<dyn Fn(Expr<u64>) -> Expr<u8> + Send + Sync>; 2] = [Box::new(claimed), Box::new(carried)];
        for (number, body) in bodies.into_iter().enumerate() {
            let location: &'static str = ["claimed", "carried"][number];
            let mut second = Invocation::new(Stage::Compute, "second", location);
            second.buffer(&whole.slice(..8), Access::ReadWrite);
            second.body(move || {
                let out = View::<u8>::parameter(Access::ReadWrite);
                let mut large = Global::id().x().cast::<u64>() + 0x1122_3344_5566_7788;
                for _ in 0..40 {
                    large = large * 3u64 + 1u64;
                }
                out.at(7u32).set(body(large));
            });
            assert!(matches!(device.run(second, 1), Err(Error::Kernel(_))), "{location}");
        }
        assert_eq!(whole.read().unwrap(), [0x5a; 24]);
    });
}

/// The same for tiles, which a kernel may not even have.
#[test]
fn tiles_do_not_leave_their_kernel() {
    Devices::each(|device| {
        let Some(shape) = device.backend().target().tiles.first().copied() else { return };
        if shape.accumulator != Scalar::F32 || shape.a != Scalar::F32 {
            return;
        }
        let kept = Arc::new(Mutex::new(None));
        let run = |location: &'static str, body: Box<dyn Fn() + Send + Sync>| {
            let mut invocation = Invocation::new(Stage::Compute, "tiles", location);
            invocation.workgroup(device.info().subgroup_size);
            invocation.body(move || {
                let _ = Subgroup::size();
                body();
            });
            invocation.build(device.backend().target())
        };
        let keep = kept.clone();
        run(
            "makes tiles",
            Box::new(move || {
                let tiles = (Tile::<f32>::accumulator(shape), Tile::<f32>::a(shape), Tile::<f32>::b(shape));
                *keep.lock().unwrap() = Some(tiles);
            }),
        )
        .unwrap();
        let error = run(
            "has none",
            Box::new(move || {
                let (sum, a, b) = kept.lock().unwrap().unwrap();
                sum.add_product(a, b);
            }),
        );
        assert!(matches!(error, Err(Error::Kernel(_))), "{error:?}");
    });
}

/// Only pixels have others beside them.
#[test]
fn a_vertex_has_no_derivatives() {
    let device = &Devices::all()[0];
    let shader = sloped();
    assert!(matches!(shader.build(device.backend().target()), Err(Error::Kernel(_))));
}

#[vertex]
fn sloped() -> Float4 {
    let slope = (Vertex::index() as f32).unary(UnaryOp::DerivativeX);
    float4(slope, slope, 0.0, 1.0)
}
