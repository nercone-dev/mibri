//! Pictures for a window that is not there, on every device that can do that. The validation
//! layers look on.

use super::*;
use crate::backend::vulkan::VulkanBackend;
use crate::prelude::*;
use crate::{DeviceOptions, Fence, Surface};

struct Windowless;

impl Windowless {
    const SIZE: [u32; 2] = [64, 32];

    fn surface(device: &Device) -> Option<Surface> {
        let backend = device.backend().as_any().downcast_ref::<VulkanBackend>()?;
        let context = &backend.context;
        let is_there =
            context.instance.extensions.has(ash::ext::headless_surface::NAME) && context.abilities.can_present();
        is_there.then(|| {
            let (entry, instance) = (&context.instance.entry, &context.instance.instance);
            let functions = ash::ext::headless_surface::Instance::new(entry, instance);
            // SAFETY: the extension is there, and there is no window that could go.
            let object = unsafe {
                let info = vk::HeadlessSurfaceCreateInfoEXT::default();
                VulkanSurface::of(context, functions.create_headless_surface(&info, None).unwrap()).unwrap()
            };
            let [width, height] = Self::SIZE;
            Surface::with_object(device, device.clone(), Box::new(object), Box::new(()), width, height).unwrap()
        })
    }

    fn each(test: impl Fn(&Device, Surface)) {
        for info in Device::list_of(BackendKind::Vulkan) {
            let device = Device::open(&info, DeviceOptions { validation: true, ..Default::default() }).unwrap();
            if let Some(surface) = Self::surface(&device) {
                test(&device, surface);
                device.wait().unwrap();
            }
        }
    }

    /// Clears the texture, or a part of it with what is kept around.
    fn clear(queue: Commands, texture: &Texture, load: Load<[f32; 4]>) -> Commands {
        let mut commands = queue;
        commands.render(&Targets::new(texture, load), |_| Ok(())).unwrap();
        commands
    }

    const WHITE: Load<[f32; 4]> = Load::Clear([1.0; 4]);
    const BLACK: Load<[f32; 4]> = Load::Clear([0.0, 0.0, 0.0, 1.0]);
}

/// What one submission drew is there for the next one, and frames can follow each other.
#[test]
fn frames_are_drawn_by_any_number_of_submissions() {
    Windowless::each(|device, mut surface| {
        for number in 0..12 {
            let frame = surface.frame().unwrap().unwrap();
            let color = if number % 2 == 0 { Windowless::WHITE } else { Windowless::BLACK };
            Windowless::clear(device.commands(), &frame.texture, color).submit().unwrap();
            for _ in 0..number % 3 {
                Windowless::clear(device.commands(), &frame.texture, Load::Keep).submit().unwrap();
            }
            let expected = if number % 2 == 0 { [255; 4] } else { [0, 0, 0, 255] };
            let texels = frame.texture.read(0).unwrap();
            assert!(texels.as_chunks::<4>().0.iter().all(|texel| *texel == expected), "frame {number}");
            surface.present(frame).unwrap();
        }
    });
}

#[test]
fn frames_without_a_picture_can_be_shown() {
    Windowless::each(|_, mut surface| {
        for _ in 0..6 {
            let frame = surface.frame().unwrap().unwrap();
            surface.present(frame).unwrap();
        }
    });
}

/// Other queues draw to a frame and read it, and need not be done when it is shown.
#[test]
fn frames_can_go_from_queue_to_queue() {
    Windowless::each(|device, mut surface| {
        let others = [crate::QueueKind::General, crate::QueueKind::Compute, crate::QueueKind::Copy];
        let others = others.map(|kind| device.queue(kind).unwrap());
        let bytes = (Windowless::SIZE[0] * Windowless::SIZE[1] * 4) as usize;
        let texels = vec![255u8; bytes];
        for number in 0..12 {
            let frame = surface.frame().unwrap().unwrap();
            let other = &others[number % others.len()];
            let copy = device.buffer::<u8>(bytes).unwrap();
            // Whoever is first gives the image its layout.
            let after = |commands: &mut Commands, fence: Option<&Fence>| {
                if let Some(fence) = fence {
                    commands.wait_for(fence);
                }
            };
            let draw = |fence: Option<&Fence>| {
                let mut commands = device.commands();
                after(&mut commands, fence);
                Windowless::clear(commands, &frame.texture, Windowless::WHITE).submit().unwrap()
            };
            let write = |fence: Option<&Fence>| {
                let mut commands = other.commands();
                after(&mut commands, fence);
                commands.write_texture(&frame.texture, 0, &texels).unwrap();
                commands.submit().unwrap()
            };
            let last = if number < 6 { write(Some(&draw(None))) } else { draw(Some(&write(None))) };
            let mut commands = other.commands();
            commands.wait_for(&last);
            commands.copy_texture_to_buffer(&frame.texture, 0, &copy).unwrap();
            let copied = commands.submit().unwrap();
            surface.present(frame).unwrap();
            copied.wait().unwrap();
            assert_eq!(copy.read().unwrap(), texels, "frame {number}");
        }
    });
}

/// The image of a frame may be destroyed while a list of commands still names it.
#[test]
fn lists_with_a_frame_that_is_gone_are_refused() {
    Windowless::each(|device, mut surface| {
        let [width, height] = Windowless::SIZE;
        let mut lists = Vec::new();
        for number in 0..4 {
            let frame = surface.frame().unwrap().unwrap();
            lists.push(Windowless::clear(device.commands(), &frame.texture, Windowless::WHITE));
            if number % 2 == 0 {
                surface.present(frame).unwrap();
            }
            surface.resize(width + number, height).unwrap();
        }
        let frame = surface.frame().unwrap().unwrap();
        lists.push(Windowless::clear(device.commands(), &frame.texture, Windowless::WHITE));
        drop((frame, surface));
        for list in lists {
            assert!(matches!(list.submit(), Err(Error::Invalid(_))));
        }
        let values = device.buffer_from(&[7u32; 4]).unwrap();
        assert_eq!(values.read().unwrap(), [7; 4]);
    });
}
