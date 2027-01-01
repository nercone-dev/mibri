//! Kernels that are written without the macros, from the parts that they use.

mod common;

use common::Devices;
use mibri::prelude::*;
use mibri::support::Support;

struct Axpy;

fn axpy(a: f32, x: &Buffer<f32>, y: &Buffer<f32>) -> Invocation {
    Invocation::new::<Axpy>().value(a).read(x).write(y).body(|| {
        let a = Support::value::<f32>();
        let x = Support::view::<f32>();
        let y = Support::view_mut::<f32>();
        let i = Grid::id().x;
        y.set(i, a * x.get(i) + y.get(i));
    })
}

struct Collatz;

fn collatz(numbers: &Buffer<u32>) -> Invocation {
    Invocation::new::<Collatz>().write(numbers).body(|| {
        let numbers = Support::view_mut::<u32>();
        let i = Grid::id().x;
        let mut n = numbers.get(i);
        let mut steps = Support::lift(0u32);
        let repeat = Support::repeat(&mut [&mut n, &mut steps]);
        repeat.test(Support::ne(&n, &1), &mut [&mut n, &mut steps]);
        n = {
            let mut branch = Support::branch(Support::eq(&(n % 2), &0), &mut [&mut n, &mut steps]);
            let then = branch.then().then(|| n / 2);
            let then = branch.otherwise(&mut [&mut n, &mut steps], then);
            let other = branch.other().then(|| 3 * n + 1);
            branch.finish(&mut [&mut n, &mut steps], then, other)
        };
        steps += 1;
        repeat.end(&mut [&mut n, &mut steps]);
        numbers.set(i, steps);
    })
}

#[test]
fn a_kernel_computes_each_element() -> mibri::Result<()> {
    let device = Devices::tested();
    let x = device.buffer_from(&[1.0f32, 2.0, 3.0])?;
    let y = device.buffer_from(&[10.0f32, 20.0, 30.0])?;
    device.run(axpy(2.0, &x, &y), 3)?;
    assert_eq!(y.read()?, [12.0, 24.0, 36.0]);
    // More invocations than elements: outside nothing is read or written.
    device.run(axpy(1.0, &x, &y), 1000)?;
    assert_eq!(y.read()?, [13.0, 26.0, 39.0]);
    Ok(())
}

#[test]
fn loops_and_branches_carry_variables() -> mibri::Result<()> {
    let device = Devices::tested();
    let numbers = device.buffer_from(&[1u32, 6, 27, 97])?;
    device.run(collatz(&numbers), 4)?;
    assert_eq!(numbers.read()?, [0, 8, 111, 118]);
    Ok(())
}
