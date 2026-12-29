//! The extensions that Mibri turns on, and what each of them is for.
//!
//! An instance only has those that windows need. A device gets what is there of [`Extensions::OPTIONAL`], what windows need, and,
//! where it has no Vulkan 1.3, [`Extensions::PROMOTED`].

use ash::vk;
use std::ffi::{CStr, c_char};

/// The extensions of an instance or a device that are there and that Mibri uses.
#[derive(Clone)]
pub struct Extensions(Vec<&'static CStr>);

impl Extensions {
    /// Atomic sums of `f32`.
    pub(super) const FLOAT_ATOMICS: &CStr = ash::ext::shader_atomic_float::NAME;
    /// Matrix units.
    pub(super) const MATRIX: &CStr = ash::khr::cooperative_matrix::NAME;
    /// Buffers in memory of the host that belongs to someone else.
    pub(super) const IMPORT: &CStr = ash::ext::external_memory_host::NAME;
    /// Lanes that parted at a branch are together again after it.
    pub(super) const RECONVERGENCE: &CStr = c"VK_KHR_shader_maximal_reconvergence";
    /// An `Fma` that rounds once.
    pub(super) const FMA: &CStr = c"VK_KHR_shader_fma";
    /// How much memory is left.
    pub(super) const BUDGET: &CStr = ash::ext::memory_budget::NAME;
    /// Images that are as fast in the layout `GENERAL` as in any other.
    pub(super) const LAYOUTS: &CStr = c"VK_KHR_unified_image_layouts";
    /// Images for windows.
    pub(super) const SWAPCHAIN: &CStr = ash::khr::swapchain::NAME;
    /// A fence that tells when the window system is done with an image.
    pub(super) const PRESENT_FENCES: &CStr = ash::ext::swapchain_maintenance1::NAME;

    /// What Mibri uses if a device has it, and does without otherwise.
    const OPTIONAL: [&CStr; 7] =
        [Self::FLOAT_ATOMICS, Self::MATRIX, Self::IMPORT, Self::RECONVERGENCE, Self::FMA, Self::BUDGET, Self::LAYOUTS];

    /// What became a part of Vulkan 1.3. See [`Promoted`](super::features::Promoted) for what of it is needed.
    const PROMOTED: [&CStr; 6] = [
        ash::khr::synchronization2::NAME,
        ash::khr::dynamic_rendering::NAME,
        ash::ext::subgroup_size_control::NAME,
        ash::khr::shader_integer_dot_product::NAME,
        ash::ext::shader_demote_to_helper_invocation::NAME,
        ash::khr::maintenance4::NAME,
    ];

    /// What an instance needs for windows: a kind of surface for each window system, and the two that
    /// [`PRESENT_FENCES`](Self::PRESENT_FENCES) builds on.
    const INSTANCE: &[&CStr] = if cfg!(feature = "surface") {
        &[
            ash::khr::surface::NAME,
            ash::khr::xlib_surface::NAME,
            ash::khr::xcb_surface::NAME,
            ash::khr::wayland_surface::NAME,
            ash::khr::win32_surface::NAME,
            ash::khr::android_surface::NAME,
            // A surface without a window, for the tests.
            #[cfg(test)]
            ash::ext::headless_surface::NAME,
            ash::khr::get_surface_capabilities2::NAME,
            ash::ext::surface_maintenance1::NAME,
        ]
    } else {
        &[]
    };

    pub(super) fn of_instance(known: &[vk::ExtensionProperties]) -> Self {
        Self::found(known, Self::INSTANCE.iter())
    }

    pub(super) fn of_device(known: &[vk::ExtensionProperties], instance: &Self, is_1_3: bool) -> Self {
        let promoted = if is_1_3 { &[] } else { &Self::PROMOTED[..] };
        Self::found(known, Self::OPTIONAL.iter().chain(promoted).chain(instance.for_windows()))
    }

    fn found<'a>(known: &[vk::ExtensionProperties], wanted: impl Iterator<Item = &'a &'static CStr>) -> Self {
        let is_known = |name: &&CStr| known.iter().any(|e| e.extension_name_as_c_str() == Ok(*name));
        Self(wanted.copied().filter(is_known).collect())
    }

    /// The extensions of devices for windows that may be used beside these of the instance.
    fn for_windows(&self) -> &'static [&'static CStr] {
        const WANTED: [&CStr; 2] = [Extensions::SWAPCHAIN, Extensions::PRESENT_FENCES];
        let allows_fences =
            self.has(ash::khr::get_surface_capabilities2::NAME) && self.has(ash::ext::surface_maintenance1::NAME);
        match (self.has(ash::khr::surface::NAME), allows_fences) {
            (false, _) => &[],
            (true, false) => &WANTED[..1],
            (true, true) => &WANTED,
        }
    }

    /// Whether an extension is there. The functions of one that is not must not be called.
    pub fn has(&self, name: &CStr) -> bool {
        self.0.contains(&name)
    }

    pub(super) fn remove(&mut self, name: &CStr) {
        self.0.retain(|known| *known != name);
    }

    /// The names as Vulkan takes them. They are there for the whole life of the program.
    pub(super) fn names(&self) -> Vec<*const c_char> {
        self.0.iter().map(|name| name.as_ptr()).collect()
    }
}
