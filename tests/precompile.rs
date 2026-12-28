//! Kernels that are compiled ahead are the ones that devices ask for.

mod common;

use common::Devices;
use mibri::algorithm::{MatMul, Operation, Reduce, Scan, Sort};
use mibri::backend::{Backend, Backends};
use mibri::compile::processor::{Instructions, Processor};
use mibri::half::f16;
use mibri::precompile::{Format, Precompiled};
use mibri::prelude::*;
use mibri::{DeviceOptions, Engine, Engines, Error, Precompiler, Profile, Result};
use std::path::PathBuf;
use std::sync::Arc;

#[kernel]
fn scale(values: &mut [f32], factor: f32) {
    let i = Global::id().x;
    values[i] = values[i] * factor;
}

#[kernel(workgroup = 64)]
fn lanes(out: &mut [u32]) {
    let i = Global::id().x;
    out[i] = Subgroup::add(i) + Subgroup::size();
    Group::barrier();
    out[i] = out[i] + 1;
}

#[vertex]
fn corner() -> Float4 {
    let i = Vertex::index();
    float4((i & 1) as f32, (i >> 1) as f32, 0.0, 1.0)
}

#[fragment]
fn red() -> Float4 {
    float4(1.0, 0.0, 0.0, 1.0)
}

/// A directory that is gone after the test.
struct Directory(PathBuf);

impl Directory {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("mibri-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Program;

/// Devices whose kernels are built to be compiled, also if none are.
struct Compiling;

impl Compiling {
    fn open(device: &Device, options: DeviceOptions) -> Arc<dyn Backend> {
        let processors = vec![(Processor::of_host().instructions, Processor::LANES)].leak();
        // SAFETY: there is no code in it.
        let nothing: &'static Precompiled = Box::leak(Box::new(unsafe { Precompiled::new(processors, &[]) }));
        Backends::open(device.info(), &DeviceOptions { precompiled: vec![nothing], ..options }, true).unwrap()
    }
}

impl Program {
    /// Something of everything that brings kernels of its own.
    fn run(device: &Device) -> Result<()> {
        let values = device.buffer_from(&vec![1.0f32; 5000])?;
        let numbers = device.buffer_from(&vec![1u32; 5000])?;
        device.run(scale(&values, 2.0), 5000)?;
        device.run(lanes(&numbers), 64)?;
        let sum = device.buffer::<f32>(1)?;
        let halves = device.buffer_from(&vec![f16::from_f32(1.0); 64 * 64])?;
        let product = device.buffer::<f32>(64 * 64)?;
        let descriptor = TextureDescriptor::new(TextureFormat::RGBA8Unorm, 32, 32).target();
        let target = device.texture(descriptor)?;
        let mut commands = device.commands();
        Reduce::new(Operation::Sum).record(&mut commands, &values, &sum)?;
        Scan::inclusive(Operation::Sum).record(&mut commands, &numbers, &numbers)?;
        Sort::ascending().record(&mut commands, &numbers)?;
        MatMul::new(64, 64, 64).record(&mut commands, &halves, &halves, &product)?;
        commands.render(&Targets::new(&target, Load::Clear([0.0; 4])), |pass| {
            pass.draw(corner(), red(), DrawState::default().blend(Blend::Over), 0..3, 0..1)
        })?;
        commands.submit()?.wait()?;
        target.read(0).map(|_| ())
    }
}

/// A build script finds the same kernels without the device.
#[test]
fn nothing_is_missed_without_the_device() {
    Devices::each(|device| {
        let profile = device.profile().unwrap();
        // (That of a processor that interprets is what it would compile.)
        let mut idle = Precompiler::new("idle");
        idle.record(profile, Program::run).unwrap();

        let real = Precompiler::new("real");
        let backend = real.recorder(Compiling::open(device, DeviceOptions::default())).unwrap();
        // SAFETY: it does what Mibri's own backend does.
        let watched = unsafe { Device::from_backend(backend, &DeviceOptions::default()) }.unwrap();
        Program::run(&watched).unwrap();

        assert!(real.len() > 8);
        assert_eq!(idle.fingerprints(), real.fingerprints());
    });
}

/// The profiles that need no device are those of real ones.
#[test]
fn known_profiles_are_those_of_devices() {
    Devices::each(|device| {
        let own = device.profile().unwrap();
        let known = match &own.format {
            Format::Processor { .. } => return,
            // (Vulkan's drivers differ too much.)
            Format::SPIRV(_) => return,
            Format::Metal => Profile::metal(own.target.tiles.len() > 3),
            Format::PTX { architecture } => Profile::cuda(*architecture).unwrap(),
            Format::HIP { architecture, .. } => Profile::hip(architecture).unwrap(),
        };
        let kernels = |profile| {
            let mut precompiler = Precompiler::new("known");
            precompiler.record(profile, Program::run).unwrap();
            precompiler.fingerprints()
        };
        assert_eq!(kernels(known), kernels(own));
    });
}

/// The directory for kernels may have the name of something else.
#[test]
fn files_of_others_stay() {
    let directory = Directory::new("others");
    let code = directory.0.join("mibri");
    std::fs::create_dir_all(code.join("src")).unwrap();
    let name = "0123456789abcdef".repeat(4);
    let (own, kernel) = (code.join(&name), code.join(format!("{name}.rs")));
    let others = [code.join("notes"), code.join("src/lib.rs"), code.join("lib.rs")];
    [&own, &kernel].iter().for_each(|file| std::fs::write(file, "old").unwrap());
    others.iter().for_each(|file| std::fs::write(file, "precious").unwrap());
    Precompiler::new(&directory.0).finish().unwrap();
    assert!(others.iter().all(|file| std::fs::read(file).unwrap() == b"precious"));
    assert!(!own.exists() && !kernel.exists(), "what an earlier run left");
}

/// Every target of Rust gives processors, and they build all kernels.
#[test]
fn processors_of_targets() {
    let of = |arch, vendor, features| Processor::of_target(arch, vendor, features, "8,16,32,64,ptr");
    let desktop = of("x86_64", "unknown", "fxsr,sse,sse2");
    assert_eq!(desktop.iter().map(|p| p.instructions).collect::<Vec<_>>(), [Instructions::AVX2, Instructions::Usual]);
    assert_eq!(desktop.iter().map(|p| p.fma).collect::<Vec<_>>(), [true, false]);
    let others = [of("aarch64", "apple", "neon"), of("wasm32", "unknown", ""), of("arm", "unknown", "")];
    assert!(others.iter().all(|processors| processors.len() == 1));
    assert!(others[0][0].apple && others[0][0].fma && !others[1][0].fma);
    for processor in others.into_iter().flatten().chain(desktop) {
        for lanes in [4, 8, 16, 32] {
            let directory = Directory::new("targets");
            let mut precompiler = Precompiler::new(&directory.0);
            precompiler.record(Profile::processor(processor, lanes).unwrap(), Program::run).unwrap();
            precompiler.finish().unwrap();
            let read = || std::fs::read_to_string(directory.0.join("mibri/kernels.rs")).unwrap();
            let text = read();
            // Each has a file of its own.
            for fingerprint in precompiler.fingerprints() {
                assert!(text.contains(&format!("include!(\"{fingerprint}.rs\")")));
                let kernel = std::fs::read_to_string(directory.0.join(format!("mibri/{fingerprint}.rs"))).unwrap();
                assert_eq!(kernel.matches("fn run(").count(), 1);
            }
            assert_eq!(text.matches("ProcessorCode::new(").count(), precompiler.len());
            // The same again gives the same file, so that nothing is compiled anew.
            precompiler.finish().unwrap();
            assert_eq!(read(), text);
        }
    }
}

/// A device that has to have every kernel says which one is missing.
#[test]
fn engines_that_are_not_allowed_do_not_run() {
    for device in Devices::all() {
        let options = DeviceOptions { engines: Engines::only(Engine::Precompiled), ..DeviceOptions::default() };
        let backend = Compiling::open(device, options.clone());
        // SAFETY: it is Mibri's own backend.
        let device = unsafe { Device::from_backend(backend, &options) }.unwrap();
        let values = device.buffer::<f32>(1).unwrap();
        let error = device.run(scale(&values, 2.0), 1).unwrap_err();
        assert!(matches!(&error, Error::Compile { kernel, .. } if kernel == "scale"), "{error}");
    }
}

/// A library that the system refuses is no obstacle: the source is there, too.
#[test]
#[cfg(all(feature = "metal", target_os = "macos"))]
fn broken_libraries_are_replaced() {
    use mibri::precompile::{Fingerprint, PrecompiledCode, PrecompiledKernel};
    for device in Devices::all().iter().filter(|device| device.info().backend == BackendKind::Metal) {
        let mut noted = Precompiler::new("broken");
        let run = |device: &Device| {
            let values = device.buffer_from(&[1.0f32])?;
            device.run(scale(&values, 2.0), 1)?.wait()?;
            values.read()
        };
        noted.record(device.profile().unwrap(), |device| run(device).map(|_| ())).unwrap();
        let broken = |fingerprint: Fingerprint| PrecompiledKernel {
            fingerprint,
            code: PrecompiledCode::Bytes(b"MTLB but nothing else"),
        };
        let kernels = noted.fingerprints().into_iter().map(broken).collect::<Vec<_>>().leak();
        // SAFETY: Metal checks libraries, and refuses these.
        let precompiled = Box::leak(Box::new(unsafe { Precompiled::new(&[], kernels) }));
        let options = DeviceOptions { precompiled: vec![precompiled], ..DeviceOptions::default() };
        assert_eq!(run(&Device::open(device.info(), options.clone()).unwrap()).unwrap(), [2.0]);
        // Unless the driver may not compile it.
        let options = DeviceOptions { engines: Engines::only(Engine::Precompiled), ..options };
        let error = run(&Device::open(device.info(), options).unwrap()).unwrap_err();
        assert!(matches!(&error, Error::Compile { kernel, .. } if kernel == "scale"), "{error}");
    }
}

/// A build script reads what it wrote, whatever way it took.
#[test]
fn what_is_written_is_read_without_the_device() {
    let mut precompiler = Precompiler::new("written");
    for location in [mibri::MemoryLocation::Device, mibri::MemoryLocation::HostWrite] {
        precompiler
            .record(Profile::metal(false), |device| {
                let (values, copy) = (device.buffer_in::<u32>(4, location)?, device.buffer::<u32>(4)?);
                values.write(&[5; 4])?;
                let mut commands = device.commands();
                commands.write(&values.slice(1..), &[6])?.copy(&values, &copy)?.fill(&values.slice(3..), 9)?;
                commands.submit()?;
                assert_eq!((values.read()?, copy.read()?), (vec![5, 6, 5, 9], vec![5, 6, 5, 5]));
                let texture = device.texture(TextureDescriptor::new(TextureFormat::R8Unorm, 16, 1))?;
                texture.write(0, &[7; 16])?;
                assert_eq!(texture.read(0)?, [0; 16]);
                Ok(())
            })
            .unwrap();
    }
}

#[kernel(workgroup = 1)]
fn alone(values: &mut [f32]) {
    let i = Global::id().x;
    values[i] += 1.0;
}

/// A GPU runs small workgroups in another way if it reads their number from memory. A build script
/// that comes across one way finds the kernels of both.
#[test]
fn small_workgroups_are_compiled_for_every_dispatch() {
    let kernels = |size: fn(&Device) -> Result<Dispatch>| {
        let mut precompiler = Precompiler::new("alone");
        let run = |device: &Device| device.run(alone(&device.buffer::<f32>(1)?), size(device)?).map(|_| ());
        precompiler.record(Profile::metal(false), run).unwrap();
        precompiler.fingerprints()
    };
    let direct = kernels(|_| Ok(1.into()));
    let indirect = kernels(|device| Ok(Dispatch::Indirect(device.buffer_from(&[1u32, 1, 1])?)));
    assert_eq!(direct.len(), 2);
    assert_eq!(direct, indirect);
}

/// Without a compiler for a GPU its kernels are left to the device, and all others are there.
#[test]
#[cfg(not(all(feature = "hip", any(target_os = "linux", windows))))]
fn missing_compilers_do_not_end_the_build() {
    let directory = Directory::new("missing");
    let mut precompiler = Precompiler::new(&directory.0);
    let run = |device: &Device| device.run(scale(&device.buffer::<f32>(1)?, 2.0), 1).map(|_| ());
    precompiler.record(Profile::hip("gfx1200").unwrap(), run).unwrap();
    precompiler.record(Profile::cuda(80).unwrap(), run).unwrap();
    precompiler.finish().unwrap();
    let read = || std::fs::read_to_string(directory.0.join("mibri/kernels.rs")).unwrap();
    let text = read();
    assert_eq!((precompiler.len(), text.matches("include_bytes!").count()), (2, 1));
    // The second time nothing is left to try.
    precompiler.finish().unwrap();
    assert_eq!(read(), text);
}
