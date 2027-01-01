//! The kernel language: what the macros make of Rust.

mod common;

use common::Devices;
use mibri::prelude::*;

#[kernel]
fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let i = Grid::id().x;
    y[i] = a * x[i] + y[i];
}

#[test]
fn a_kernel_computes_each_element() -> mibri::Result<()> {
    let device = Devices::tested();
    let x = device.buffer_from(&[1.0f32, 2.0, 3.0])?;
    let y = device.buffer_from(&[10.0f32, 20.0, 30.0])?;
    device.run(axpy(2.0, &x, &y), 3)?;
    assert_eq!(y.read()?, [12.0, 24.0, 36.0]);
    Ok(())
}

#[kernel]
fn collatz(numbers: &mut [u32]) {
    let i = Grid::id().x;
    let mut n = numbers[i];
    let mut steps = 0u32;
    while n != 1 {
        n = if n % 2 == 0 { n / 2 } else { 3 * n + 1 };
        steps += 1;
    }
    numbers[i] = steps;
}

#[test]
fn loops_carry_variables() -> mibri::Result<()> {
    let device = Devices::tested();
    let numbers = device.buffer_from(&[1u32, 6, 27, 97])?;
    device.run(collatz(&numbers), 4)?;
    assert_eq!(numbers.read()?, [0, 8, 111, 118]);
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Debug, KernelType)]
#[repr(C)]
struct Particle {
    position: Float3,
    mass: f32,
    velocity: Float3,
    age: f32,
}

#[kernel]
fn advance(particles: &mut [Particle], time: f32) {
    let i = Grid::id().x;
    let velocity = particles[i].velocity;
    particles[i].position += velocity * time;
    particles[i].age += time;
}

#[test]
fn structures_are_read_and_written_by_field() -> mibri::Result<()> {
    let device = Devices::tested();
    let particle =
        Particle { position: Float3::new(1.0, 2.0, 3.0), mass: 5.0, velocity: Float3::new(1.0, 0.0, -1.0), age: 0.5 };
    let particles = device.buffer_from(&[particle; 3])?;
    device.run(advance(&particles, 2.0), 3)?;
    let moved = Particle { position: Float3::new(3.0, 2.0, 1.0), age: 2.5, ..particle };
    assert_eq!(particles.read()?, [moved; 3]);
    Ok(())
}

#[function]
fn length(v: Float2) -> f32 {
    (v.x * v.x + v.y * v.y).sqrt()
}

#[function]
fn bump(value: &mut f32, by: f32) {
    if by > 0.0 {
        *value += by;
    }
}

#[kernel]
fn lengths(vectors: &[Float2], out: &mut [f32]) {
    let i = Grid::id().x;
    let mut result = length(vectors[i]);
    bump(&mut result, vectors[i].x);
    out[i] = result;
}

#[test]
fn functions_take_values_and_references() -> mibri::Result<()> {
    let device = Devices::tested();
    let vectors = device.buffer_from(&[Float2::new(3.0, 4.0), Float2::new(-6.0, 8.0)])?;
    let out = device.buffer::<f32>(2)?;
    device.run(lengths(&vectors, &out), 2)?;
    assert_eq!(out.read()?, [8.0, 10.0]);
    Ok(())
}

#[kernel]
fn power<T: Integer>(values: &mut [T], #[constant] exponent: u32) {
    let i = Grid::id().x;
    let base = values[i];
    let mut result = base;
    #[unroll]
    for _ in 1..exponent {
        result *= base;
    }
    values[i] = result;
}

#[test]
fn constants_and_types_give_kernels_of_their_own() -> mibri::Result<()> {
    let device = Devices::tested();
    let small = device.buffer_from(&[1u16, 2, 3])?;
    let large = device.buffer_from(&[1i64, -2, 3])?;
    device.run(power(&small, 2), 3)?;
    device.run(power(&large, 5), 3)?;
    device.run(power(&small, 3), 3)?;
    assert_eq!(small.read()?, [1, 64, 729]);
    assert_eq!(large.read()?, [1, -32, 243]);
    Ok(())
}

#[kernel]
fn classify(values: &[i32], out: &mut [u32]) {
    let i = Grid::id().x;
    let value = values[i];
    out[i] = match value {
        0 => 10u32,
        1 | 2 => 20u32,
        -1 => 30u32,
        _ => {
            if value > 100 && value % 2 == 0 || value < -100 {
                40u32
            } else {
                50u32
            }
        }
    };
}

#[test]
fn matches_on_literals_and_conditions_choose() -> mibri::Result<()> {
    let device = Devices::tested();
    let values = device.buffer_from(&[0, 1, 2, -1, 102, 103, -500, 7])?;
    let out = device.buffer::<u32>(8)?;
    device.run(classify(&values, &out), 8)?;
    assert_eq!(out.read()?, [10, 20, 20, 30, 40, 50, 40, 50]);
    Ok(())
}

/// The primes below each number, counted with a sieve in an array.
#[kernel]
fn primes(limits: &[u32], out: &mut [u32]) {
    let i = Grid::id().x;
    let limit = limits[i].min(64);
    let mut composite = [0u8; 64];
    let mut count = 0u32;
    for n in 2..limit {
        if composite[n] != 0 {
            continue;
        }
        count += 1;
        let mut multiple = n * n;
        loop {
            if multiple >= limit {
                break;
            }
            composite[multiple] = 1;
            multiple += n;
        }
    }
    out[i] = count;
}

#[test]
fn arrays_and_nested_loops_with_break_and_continue() -> mibri::Result<()> {
    let device = Devices::tested();
    let limits = device.buffer_from(&[0u32, 2, 3, 10, 30, 64, 1000])?;
    let out = device.buffer::<u32>(7)?;
    device.run(primes(&limits, &out), 7)?;
    assert_eq!(out.read()?, [0, 0, 1, 4, 10, 18, 18]);
    Ok(())
}

#[kernel]
fn histogram(values: &[u8], bins: &mut [u32], sum: &mut [f32]) {
    let value = values[Grid::id().x];
    if value == 255 {
        return;
    }
    bins.atomic_add(value as u32, 1);
    sum.atomic_add(0, value as f32);
}

#[test]
fn atomic_operations_count_across_invocations() -> mibri::Result<()> {
    let device = Devices::tested();
    let values: Vec<u8> = (0..100_000u32).map(|i| (i % 7) as u8).chain([255; 10]).collect();
    let bins = device.buffer::<u32>(7)?;
    let sum = device.buffer::<f32>(1)?;
    device.run(histogram(&device.buffer_from(&values)?, &bins, &sum), values.len() as u32)?;
    let counted = bins.read()?;
    assert_eq!(counted.iter().sum::<u32>(), 100_000);
    assert_eq!(counted[0], 14_286);
    assert_eq!(sum.read()?[0], values.iter().filter(|value| **value != 255).map(|value| *value as f32).sum::<f32>());
    Ok(())
}

#[kernel]
fn grid(out: &mut [u32]) {
    let (id, size) = (Grid::id(), Grid::size());
    out[(id.z * size.y + id.y) * size.x + id.x] = id.x + 10 * id.y + 100 * id.z + 1000 * size.z;
}

#[test]
fn invocations_have_positions_in_three_directions() -> mibri::Result<()> {
    let device = Devices::tested();
    let out = device.buffer::<u32>(4 * 3 * 2)?;
    device.run(grid(&out), [4, 3, 2])?;
    let expected: Vec<u32> = (0..24).map(|i| i % 4 + 10 * (i / 4 % 3) + 100 * (i / 12) + 2000).collect();
    assert_eq!(out.read()?, expected);
    Ok(())
}

/// Arrays of literals keep each element, also zeros of both signs, and work for
/// every type of number.
#[kernel]
fn elements<T: Float>(out: &mut [T]) {
    let mut zeros = [T::from_f64(0.0), T::from_f64(-0.0)];
    let mut threes = [T::from_f64(3.0); 2];
    let i = Grid::id().x;
    threes[1u32] += T::from_f64(1.0);
    out[i] = if i < 2 { zeros[i].recip() } else { threes[i - 2] };
}

#[test]
fn arrays_keep_each_of_their_literals() -> mibri::Result<()> {
    let device = Devices::tested();
    let out = device.buffer::<f32>(4)?;
    device.run(elements(&out), 4)?;
    assert_eq!(out.read()?, [f32::INFINITY, f32::NEG_INFINITY, 3.0, 4.0]);
    Ok(())
}

/// Types of parameters with generics in each other, and bounds that have an arrow.
#[function]
fn first<F: Fn(Expr<u32>) -> Expr<u32>>(
    #[constant] numbers: Option<Vec<u32>>,
    #[constant] change: F,
    value: u32,
) -> u32 {
    change(value + numbers.map_or(0, |numbers| numbers[0]))
}

#[kernel]
fn nested_types(source: &Image<Vector4<u8>>, out: &mut [u32]) {
    let i = Grid::id().x;
    out[i] = first(Some(vec![7, 8]), |value| value * 2, source.get(i, 0).y as u32);
}

#[test]
fn types_of_parameters_may_be_nested() -> mibri::Result<()> {
    let device = Devices::tested();
    let source = Image::from_pixels(&device, 2, 1, &[Rgba8::new(1, 2, 3, 4), Rgba8::new(5, 6, 7, 8)])?;
    let out = device.buffer::<u32>(2)?;
    device.run(nested_types(&source, &out), 2)?;
    assert_eq!(out.read()?, [18, 26]);
    Ok(())
}
