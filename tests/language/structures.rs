//! Structures and arrays.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, KernelType)]
#[repr(C)]
struct Particle {
    position: Float3,
    mass: f32,
    velocity: Float3,
    id: u32,
}

#[kernel]
fn step(particles: &mut [Particle], time: f32) {
    let i = Global::id().x;
    let mut particle = particles[i];
    if particle.mass > 1.0 {
        particle.velocity = particle.velocity + float3(0.0, -10.0, 0.0) * time;
    }
    particle.position += particle.velocity * time;
    particles[i] = particle;
    particles[i].id += 1;
}

#[test]
fn structures() {
    Devices::each(|device| {
        let before: Vec<Particle> = (0..100)
            .map(|i| Particle {
                position: Vector([i as f32, 0.0, 1.0]),
                mass: (i % 3) as f32,
                velocity: Vector([1.0, 2.0, 0.0]),
                id: i,
            })
            .collect();
        let buffer = device.buffer_from(&before).unwrap();
        device.run(step(&buffer, 0.5), 100).unwrap();
        for (after, before) in buffer.read().unwrap().iter().zip(&before) {
            let velocity_y = if before.mass > 1.0 { -3.0 } else { 2.0 };
            assert_eq!(after.velocity, Vector([1.0, velocity_y, 0.0]));
            assert_eq!(after.position, Vector([before.position.0[0] + 0.5, velocity_y * 0.5, 1.0]));
            assert_eq!(after.id, before.id + 1);
        }
    });
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, KernelType)]
struct Named {
    bar: f32,
    bag: f32,
    x: f32,
    ab: f32,
}

#[kernel]
fn fields(values: &mut [Named]) {
    let i = Global::id().x;
    values[i].bar = 1.0;
    values[i].bag += 2.0;
    values[i].x = values[i].bar + values[i].bag;
    values[i].ab = values[i].x;
}

#[test]
fn fields_may_have_names_like_components() {
    Devices::each(|device| {
        let values = device.buffer_from(&[Named { bar: 0.0, bag: 5.0, x: 0.0, ab: 0.0 }]).unwrap();
        device.run(fields(&values), 1).unwrap();
        assert_eq!(values.read().unwrap(), [Named { bar: 1.0, bag: 7.0, x: 8.0, ab: 8.0 }]);
    });
}

mod shapes {
    use mibri::prelude::*;

    /// Only this name leaves the module with it.
    #[derive(Clone, Copy, Debug, PartialEq, KernelType)]
    #[repr(C)]
    pub struct Span {
        pub start: u32,
        pub length: u32,
    }
}

use shapes::Span as Piece;

#[kernel]
fn spans(out: &mut [Piece]) {
    let i = Global::id().x;
    let first = Piece { start: i, length: 1 };
    out[i] = Piece { length: first.start + 2, ..first };
}

#[test]
fn structures_need_no_other_name() {
    Devices::each(|device| {
        let out = device.buffer::<Piece>(2).unwrap();
        device.run(spans(&out), 2).unwrap();
        assert_eq!(out.read().unwrap(), [Piece { start: 0, length: 2 }, Piece { start: 1, length: 3 }]);
    });
}

#[kernel]
fn private_array(out: &mut [f32]) {
    let i = Global::id().x;
    let mut a: [f32; 4] = [0.5; 4];
    a[i % 4] = i as f32;
    out[i] = a[0] + a[1] + a[2] + a[3];
}

#[test]
fn arrays_can_have_a_type() {
    Devices::each(|device| {
        let out = device.buffer::<f32>(8).unwrap();
        device.run(private_array(&out), 8).unwrap();
        assert_eq!(out.read().unwrap(), (0..8).map(|i| 1.5 + i as f32).collect::<Vec<_>>());
    });
}

#[derive(Clone, Copy, Debug, PartialEq, KernelType)]
#[repr(C)]
struct Raw {
    r#type: u32,
    r#move: f32,
}

#[kernel]
fn raw_names(raws: &mut [Raw]) {
    let i = Global::id().x;
    let raw = raws[i];
    raws[i] = Raw { r#type: raw.r#type + 1, r#move: raw.r#move * 2.0 };
}

/// Fields may have any name that Rust allows.
#[test]
fn fields_can_have_raw_names() {
    Devices::each(|device| {
        let raws = device.buffer_from(&[Raw { r#type: 1, r#move: 1.5 }]).unwrap();
        device.run(raw_names(&raws), 1).unwrap();
        assert_eq!(raws.read().unwrap(), [Raw { r#type: 2, r#move: 3.0 }]);
    });
}
