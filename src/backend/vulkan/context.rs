use super::api::{self, Code, Constant, StructureType};
use crate::compile::spirv::grammar::ExecutionMode;
use crate::error::{Error, Result};
use crate::system::Library;
use std::ffi::{CStr, c_char, c_void};
use std::io::Write;
use std::ptr::{null, null_mut};
use std::sync::{Mutex, PoisonError};

/// What the validation layer said about the use of Vulkan.
#[derive(Default, Debug)]
pub struct Reports(Mutex<Vec<String>>);

impl Reports {
    /// The most messages that are kept: one mistake is often reported again and
    /// again.
    const KEPT: usize = 16;

    fn add(&self, message: String) {
        let mut messages = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if messages.len() < Self::KEPT {
            messages.push(message);
        }
    }

    /// An error with the first message, if there is one.
    pub fn check(&self) -> Result<()> {
        match self.0.lock().unwrap_or_else(PoisonError::into_inner).first() {
            Some(message) => Err(Error::Invalid(format!("the validation layer of Vulkan reports: {message}"))),
            None => Ok(()),
        }
    }

    /// What the layer calls with each message: it is written to the standard
    /// error stream, and kept.
    unsafe extern "system" fn receive(
        _: api::Flags,
        _: api::Flags,
        data: *const api::MessengerCallbackData,
        user: *mut c_void,
    ) -> api::Bool32 {
        if data.is_null() || user.is_null() {
            return 0;
        }
        // SAFETY: the layer passes the message that it has, which is text that
        // ends with zero, and the pointer that the messenger was made with: these
        // reports, which live longer than the messenger.
        let (reports, message) = unsafe { (&*user.cast::<Self>(), CStr::from_ptr((*data).message)) };
        let message = message.to_string_lossy().into_owned();
        // (A stream that is closed must not end the program from inside the layer.)
        let _ = writeln!(std::io::stderr(), "mibri: Vulkan's validation layer: {message}");
        reports.add(message);
        0
    }
}

/// Vulkan as the loader of the system offers it.
#[derive(Debug)]
pub struct Instance {
    handle: api::Instance,
    functions: api::InstanceFunctions,
    /// What gives functions by their names.
    find: api::GetInstanceProcAddr,
    /// The functions for windows, where the system has the extension.
    surfaces: Option<api::SurfaceFunctions>,
    /// The functions and the messenger that pass on what the validation layer
    /// says.
    messenger: Option<(api::MessengerFunctions, api::DebugUtilsMessenger)>,
    /// (In a box: the layer keeps its address.)
    reports: Box<Reports>,
    /// Dropped last: everything above is code of the library.
    _library: Library,
}

// SAFETY: the handle names the instance, whose functions may be called from every
// thread. Those that Vulkan wants one caller at a time for are called while the
// instance is made and dropped only.
unsafe impl Send for Instance {}
// SAFETY: as above.
unsafe impl Sync for Instance {}

impl Instance {
    /// The names of the loader on the systems that have one.
    const LIBRARIES: [&'static str; 3] = ["libvulkan.so.1", "libvulkan.so", "vulkan-1.dll"];

    /// Loads Vulkan and makes an instance for version 1.2, with the validation
    /// layer if `validation` asks for it.
    pub fn new(validation: bool) -> Result<Self> {
        let library = Library::open(&Self::LIBRARIES)?;
        // SAFETY: this symbol of the loader is the function of that type.
        let find = unsafe { library.function::<api::GetInstanceProcAddr>(c"vkGetInstanceProcAddr") }?;
        // SAFETY: the loader takes a name that ends with zero, and no instance for
        // the functions that need none.
        let global = |name: &CStr| unsafe { find(null_mut(), name.as_ptr()) };
        // SAFETY: `global` gives the functions of Vulkan by their names.
        let global = unsafe { api::GlobalFunctions::load(global) }?;
        let layers = if validation { vec![Self::validation_layer(&global)?.as_ptr()] } else { Vec::new() };
        let mut extensions = Self::surface_extensions(&global);
        if validation {
            extensions.push(Constant::DEBUG_UTILS_EXTENSION.as_ptr());
        }
        let application = api::ApplicationInfo {
            structure: StructureType::APPLICATION_INFO,
            next: null(),
            application_name: null(),
            application_version: 0,
            engine_name: c"Mibri".as_ptr(),
            engine_version: 0,
            api_version: Constant::API_VERSION_1_2,
        };
        let info = api::InstanceCreateInfo {
            structure: StructureType::INSTANCE_CREATE_INFO,
            next: null(),
            flags: 0,
            application_info: &application,
            enabled_layer_count: layers.len() as u32,
            enabled_layer_names: layers.as_ptr(),
            enabled_extension_count: extensions.len() as u32,
            enabled_extension_names: extensions.as_ptr(),
        };
        let mut handle = null_mut();
        // SAFETY: the structures and the names that they point to live until the
        // call returns.
        unsafe { (global.create_instance)(&info, null(), &mut handle) }.check("vkCreateInstance")?;
        // SAFETY: the loader takes a name that ends with zero, and the instance
        // for its functions.
        let of_instance = |name: &CStr| unsafe { find(handle, name.as_ptr()) };
        // SAFETY: `of_instance` gives the functions of Vulkan by their names.
        let functions = match unsafe { api::InstanceFunctions::load(of_instance) } {
            Ok(functions) => functions,
            Err(error) => {
                // A loader for version 1.0 lacks some of them. All that is left
                // to do is to destroy the instance.
                if let Some(destroy) = of_instance(c"vkDestroyInstance") {
                    type Destroy = unsafe extern "system" fn(api::Instance, *const c_void);
                    // SAFETY: the function has this type, and the instance is used
                    // by nothing else.
                    unsafe { std::mem::transmute::<api::VoidFunction, Destroy>(destroy)(handle, null()) };
                }
                return Err(error);
            }
        };
        // SAFETY: as above. (Without the extension there are no such functions.)
        let surfaces = unsafe { api::SurfaceFunctions::load(of_instance) }.ok();
        let reports = Box::default();
        let mut instance = Self { handle, functions, find, surfaces, messenger: None, reports, _library: library };
        if validation {
            instance.listen()?;
        }
        Ok(instance)
    }

    /// The names of the extensions for windows that the system has.
    fn surface_extensions(global: &api::GlobalFunctions) -> Vec<*const c_char> {
        let name = "vkEnumerateInstanceExtensionProperties";
        // SAFETY: `list` gives the places that the function writes to; no name
        // asks for what the system has without layers.
        let installed = Code::list(name, api::ExtensionProperties::EMPTY, |count, place| unsafe {
            (global.enumerate_instance_extension_properties)(null(), count, place)
        });
        let installed = installed.unwrap_or_default();
        let known = Constant::SURFACE_EXTENSIONS.into_iter();
        known.filter(|name| installed.iter().any(|extension| extension.is(name))).map(CStr::as_ptr).collect()
    }

    /// Makes a surface of a window with the function `name`, which exists where
    /// the system has the extension for such windows.
    ///
    /// # Safety
    ///
    /// `info` is the structure that the function takes, and what it names is a
    /// window that outlives the surface.
    pub unsafe fn surface<I>(&self, name: &CStr, info: &I) -> Result<api::Surface> {
        // SAFETY: the loader takes a name that ends with zero, and the instance
        // for its functions.
        let create = unsafe { (self.find)(self.handle, name.as_ptr()) };
        let create = create.ok_or_else(|| {
            Error::Unavailable(format!(
                "the drivers of Vulkan reach no windows of this kind ({})",
                name.to_string_lossy()
            ))
        })?;
        let mut surface = 0;
        // SAFETY: all functions that make surfaces have this type, but for the
        // structure behind the pointer, which the caller says is the right one.
        unsafe {
            let create = std::mem::transmute::<api::VoidFunction, api::CreateSurface>(create);
            create(self.handle, (&raw const *info).cast(), null(), &mut surface)
        }
        .check(&name.to_string_lossy())?;
        Ok(surface)
    }

    /// Destroys a surface.
    ///
    /// # Safety
    ///
    /// The surface is one of this instance, and nothing uses it any more.
    pub unsafe fn destroy_surface(&self, surface: api::Surface) {
        if let Some(functions) = &self.surfaces {
            // SAFETY: the caller's promise.
            unsafe { (functions.destroy_surface)(self.handle, surface, null()) };
        }
    }

    /// The functions for windows.
    pub fn surfaces(&self) -> Option<&api::SurfaceFunctions> {
        self.surfaces.as_ref()
    }

    /// The name of the validation layer, if it is installed.
    fn validation_layer(global: &api::GlobalFunctions) -> Result<&'static CStr> {
        let empty = api::LayerProperties {
            layer_name: [0; 256],
            spec_version: 0,
            implementation_version: 0,
            description: [0; 256],
        };
        // SAFETY: `list` gives the places that the function writes to.
        let layers = Code::list("vkEnumerateInstanceLayerProperties", empty, |count, place| unsafe {
            (global.enumerate_instance_layer_properties)(count, place)
        })?;
        // SAFETY: the name of a layer is text in the array that ends with zero.
        let installed = layers
            .iter()
            .any(|layer| unsafe { CStr::from_ptr(layer.layer_name.as_ptr()) } == Constant::VALIDATION_LAYER);
        match installed {
            true => Ok(Constant::VALIDATION_LAYER),
            false => Err(Error::Unavailable(
                "Vulkan's validation layer (VK_LAYER_KHRONOS_validation) is not installed".to_owned(),
            )),
        }
    }

    /// Lets the validation layer pass its warnings and errors to the reports.
    fn listen(&mut self) -> Result<()> {
        let (find, handle) = (self.find, self.handle);
        // SAFETY: the loader takes a name that ends with zero, and the instance
        // for its functions.
        let of_instance = |name: &CStr| unsafe { find(handle, name.as_ptr()) };
        // SAFETY: `of_instance` gives the functions of Vulkan by their names.
        let functions = unsafe { api::MessengerFunctions::load(of_instance) }?;
        let info = api::MessengerCreateInfo {
            structure: StructureType::DEBUG_UTILS_MESSENGER_CREATE_INFO,
            next: null(),
            flags: 0,
            message_severity: Constant::DEBUG_UTILS_MESSAGE_SEVERITY_WARNING
                | Constant::DEBUG_UTILS_MESSAGE_SEVERITY_ERROR,
            message_type: Constant::DEBUG_UTILS_MESSAGE_TYPE_VALIDATION,
            callback: Reports::receive,
            user_data: (&raw const *self.reports).cast_mut().cast(),
        };
        let mut messenger = 0;
        // SAFETY: the reports stay where they are until the messenger is destroyed,
        // which `drop` does first.
        unsafe { (functions.create_debug_utils_messenger)(handle, &info, null(), &mut messenger) }
            .check("vkCreateDebugUtilsMessengerEXT")?;
        self.messenger = Some((functions, messenger));
        Ok(())
    }

    pub fn reports(&self) -> &Reports {
        &self.reports
    }

    /// The devices that Mibri can use, those with hardware first.
    pub fn devices(&self) -> Vec<Description> {
        // SAFETY: `list` gives the places that the function writes to.
        let devices = Code::list("vkEnumeratePhysicalDevices", null_mut(), |count, place| unsafe {
            (self.functions.enumerate_physical_devices)(self.handle, count, place)
        });
        let devices = devices.unwrap_or_default().into_iter();
        let mut devices: Vec<_> = devices.filter_map(|device| Description::of(self, device)).collect();
        // (The sort keeps the order of the driver among equals.)
        devices.sort_by_key(Description::rank);
        devices
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        if let Some((functions, messenger)) = self.messenger.take() {
            // SAFETY: the messenger is of this instance, and destroyed once.
            unsafe { (functions.destroy_debug_utils_messenger)(self.handle, messenger, null()) };
        }
        // SAFETY: everything that was made of the instance holds it, so nothing
        // of it is left.
        unsafe { (self.functions.destroy_instance)(self.handle, null()) };
    }
}

/// A device that Mibri can use, and what it is like.
#[derive(Clone, Debug)]
pub struct Description {
    pub handle: api::PhysicalDevice,
    pub name: String,
    /// `VkPhysicalDeviceType`.
    kind: u32,
    /// The bytes of the largest heap of the device itself.
    pub memory: u64,
    pub float64: bool,
    pub atomic64: bool,
    /// What modules have to say about floats for this device (`Module::declare`).
    pub modes: Vec<(ExecutionMode, u32)>,
    /// A family of queues that runs compute shaders.
    family: u32,
    /// The most workgroups of one dispatch along each axis.
    pub groups: [u32; 3],
    /// The most allocations of memory that the driver allows.
    pub allocations: u32,
    pub memories: api::PhysicalDeviceMemoryProperties,
}

impl Description {
    /// What a device is like, or `None` for one that lacks something that every
    /// kernel needs: Vulkan 1.2 with addresses of buffers, integers of 8, 16 and 64
    /// bits, also in buffers, and floats of 32 bits that are rounded to the
    /// nearest and may be infinite or NaN.
    fn of(instance: &Instance, handle: api::PhysicalDevice) -> Option<Self> {
        let functions = &instance.functions;
        // SAFETY: zeros are a value of every member, and the function fills them.
        let mut properties: api::PhysicalDeviceProperties = unsafe { std::mem::zeroed() };
        // SAFETY: the device is one of the instance. (This function is the one
        // that every version has; the others are asked for 1.2 only.)
        unsafe { (functions.get_physical_device_properties)(handle, &mut properties) };
        if properties.api_version < Constant::API_VERSION_1_2 {
            return None;
        }

        // SAFETY: zeros are a value of every member.
        let mut floats: api::FloatControlsProperties = unsafe { std::mem::zeroed() };
        floats.structure = StructureType::PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
        let mut properties = api::PhysicalDeviceProperties2 {
            structure: StructureType::PHYSICAL_DEVICE_PROPERTIES_2,
            next: (&raw mut floats).cast(),
            properties,
        };
        // SAFETY: the chain is made of structures that version 1.2 knows, which
        // live until the call returns.
        unsafe { (functions.get_physical_device_properties2)(handle, &mut properties) };
        let properties = properties.properties;

        let features = Features::of(instance, handle);
        let family = Self::family(instance, handle)?;
        let has = |feature: api::Bool32| feature == Constant::TRUE;
        // A module asks for the floats that its kernel has to be rounded to the
        // nearest. Some devices want to hear the same about all others then.
        let independent = |value: u32| {
            [Constant::SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY, Constant::SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL]
                .contains(&value)
        };
        let together = !independent(floats.rounding_mode_independence);
        let rounds_all =
            [floats.rounding_mode_rte_float16, floats.rounding_mode_rte_float32, floats.rounding_mode_rte_float64];
        let mut modes = Vec::new();
        if together {
            modes.extend([16, 32, 64].map(|bits| (ExecutionMode::RoundingModeRTE, bits)));
        }
        // Very small floats stay what they are where the device can do that.
        if has(floats.denorm_preserve_float32) && independent(floats.denorm_behavior_independence) {
            modes.push((ExecutionMode::DenormPreserve, 32));
        }
        let enough = has(features.core.features.shader_int64)
            && has(features.core.features.shader_int16)
            && has(features.small.shader_int8)
            && has(features.storage16.storage_buffer_16bit_access)
            && has(features.storage8.storage_buffer_8bit_access)
            && has(features.addresses.buffer_device_address)
            && has(floats.rounding_mode_rte_float32)
            && has(floats.signed_zero_inf_nan_preserve_float32)
            && (!together || rounds_all.into_iter().all(has));
        if !enough {
            return None;
        }
        let float64 = has(features.core.features.shader_float64)
            && has(floats.rounding_mode_rte_float64)
            && has(floats.rounding_mode_rte_float16)
            && has(floats.signed_zero_inf_nan_preserve_float64);

        let mut memories = api::PhysicalDeviceMemoryProperties::default();
        // SAFETY: the function fills the structure.
        unsafe { (functions.get_physical_device_memory_properties)(handle, &mut memories) };
        let heaps = memories.memory_heaps.iter().take(memories.memory_heap_count as usize);
        let own = heaps.filter(|heap| heap.flags & Constant::MEMORY_HEAP_DEVICE_LOCAL != 0);
        // SAFETY: the name is text in the array that ends with zero.
        let name = unsafe { CStr::from_ptr(properties.device_name.as_ptr()) };
        Some(Self {
            handle,
            name: name.to_string_lossy().into_owned(),
            kind: properties.device_type,
            memory: own.map(|heap| heap.size).max().unwrap_or(0),
            float64,
            modes,
            atomic64: has(features.atomics.shader_buffer_int64_atomics),
            family,
            groups: properties.limits.max_compute_work_group_count,
            allocations: properties.limits.max_memory_allocation_count,
            memories,
        })
    }

    /// A family of queues that runs compute shaders: one that does nothing else,
    /// where there is one. Kernels do not hold up the pictures of the system
    /// there, and drivers give its work more time.
    fn family(instance: &Instance, handle: api::PhysicalDevice) -> Option<u32> {
        let mut count = 0;
        // SAFETY: without a place for them, the function only counts the families.
        unsafe { (instance.functions.get_physical_device_queue_family_properties)(handle, &mut count, null_mut()) };
        let mut families = vec![api::QueueFamilyProperties::default(); count as usize];
        // SAFETY: there is room for `count` families.
        unsafe {
            (instance.functions.get_physical_device_queue_family_properties)(handle, &mut count, families.as_mut_ptr())
        };
        families.truncate(count as usize);
        let computes = |family: &api::QueueFamilyProperties| {
            family.queue_flags & Constant::QUEUE_COMPUTE != 0 && family.queue_count > 0
        };
        let alone = |family: &api::QueueFamilyProperties| {
            computes(family) && family.queue_flags & Constant::QUEUE_GRAPHICS == 0
        };
        let family = families.iter().position(alone).or_else(|| families.iter().position(computes));
        family.map(|family| family as u32)
    }

    /// Whether the device has an extension.
    fn has(&self, instance: &Instance, name: &CStr) -> bool {
        // SAFETY: `list` gives the places that the function writes to, and the
        // device is one of the instance.
        let extensions = Code::list(
            "vkEnumerateDeviceExtensionProperties",
            api::ExtensionProperties::EMPTY,
            |count, place| unsafe {
                (instance.functions.enumerate_device_extension_properties)(self.handle, null(), count, place)
            },
        );
        extensions.is_ok_and(|extensions| extensions.iter().any(|extension| extension.is(name)))
    }

    /// The place among the devices: graphics cards, then processors with graphics,
    /// then whatever else there is, and at last drivers that compute on the
    /// processor.
    fn rank(&self) -> u32 {
        match self.kind {
            Constant::PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 0,
            Constant::PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 1,
            Constant::PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 2,
            Constant::PHYSICAL_DEVICE_TYPE_CPU => 4,
            _ => 3,
        }
    }
}

/// The features of a device that Mibri asks about, and turns on.
struct Features {
    core: api::PhysicalDeviceFeatures2,
    storage16: api::Storage16Features,
    storage8: api::Storage8Features,
    addresses: api::BufferDeviceAddressFeatures,
    small: api::Float16Int8Features,
    atomics: api::AtomicInt64Features,
}

impl Features {
    /// All of them as `false`.
    fn none() -> Self {
        Self {
            core: api::PhysicalDeviceFeatures2 {
                structure: StructureType::PHYSICAL_DEVICE_FEATURES_2,
                next: null_mut(),
                features: api::PhysicalDeviceFeatures::default(),
            },
            storage16: api::Storage16Features {
                structure: StructureType::PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
                next: null_mut(),
                storage_buffer_16bit_access: 0,
                uniform_and_storage_buffer_16bit_access: 0,
                storage_push_constant_16: 0,
                storage_input_output_16: 0,
            },
            storage8: api::Storage8Features {
                structure: StructureType::PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
                next: null_mut(),
                storage_buffer_8bit_access: 0,
                uniform_and_storage_buffer_8bit_access: 0,
                storage_push_constant_8: 0,
            },
            addresses: api::BufferDeviceAddressFeatures {
                structure: StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
                next: null_mut(),
                buffer_device_address: 0,
                buffer_device_address_capture_replay: 0,
                buffer_device_address_multi_device: 0,
            },
            small: api::Float16Int8Features {
                structure: StructureType::PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
                next: null_mut(),
                shader_float16: 0,
                shader_int8: 0,
            },
            atomics: api::AtomicInt64Features {
                structure: StructureType::PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES,
                next: null_mut(),
                shader_buffer_int64_atomics: 0,
                shader_shared_int64_atomics: 0,
            },
        }
    }

    /// Runs `work` with the structures in a chain that starts with the first, and
    /// takes the chain apart again: its pointers lead nowhere once this moves.
    fn chained<R>(&mut self, work: impl FnOnce(&mut api::PhysicalDeviceFeatures2) -> R) -> R {
        self.core.next = (&raw mut self.storage16).cast();
        self.storage16.next = (&raw mut self.storage8).cast();
        self.storage8.next = (&raw mut self.addresses).cast();
        self.addresses.next = (&raw mut self.small).cast();
        self.small.next = (&raw mut self.atomics).cast();
        let result = work(&mut self.core);
        for next in [
            &mut self.core.next,
            &mut self.storage16.next,
            &mut self.storage8.next,
            &mut self.addresses.next,
            &mut self.small.next,
        ] {
            *next = null_mut();
        }
        result
    }

    /// Those that a device has.
    fn of(instance: &Instance, handle: api::PhysicalDevice) -> Self {
        let mut features = Self::none();
        // SAFETY: the chain is made of structures that version 1.2 knows, and the
        // device is one of the instance and has that version.
        features.chained(|chain| unsafe { (instance.functions.get_physical_device_features2)(handle, chain) });
        features
    }

    /// Those that Mibri uses on a device.
    fn used(description: &Description) -> Self {
        let mut features = Self::none();
        features.core.features.shader_int64 = Constant::TRUE;
        features.core.features.shader_int16 = Constant::TRUE;
        features.core.features.shader_float64 = description.float64 as api::Bool32;
        features.storage16.storage_buffer_16bit_access = Constant::TRUE;
        features.storage8.storage_buffer_8bit_access = Constant::TRUE;
        features.addresses.buffer_device_address = Constant::TRUE;
        features.small.shader_int8 = Constant::TRUE;
        features.atomics.shader_buffer_int64_atomics = description.atomic64 as api::Bool32;
        features
    }
}

/// A device that is open, with its one queue and what all kernels share.
#[derive(Debug)]
pub struct Context {
    pub description: Description,
    pub device: api::Device,
    pub functions: api::DeviceFunctions,
    /// The functions that show images in windows, where the device has the
    /// extension.
    pub swapchains: Option<api::SwapchainFunctions>,
    pub queue: api::Queue,
    pub family: u32,
    /// The layout of all pipelines: no descriptors, and one push constant.
    pub layout: api::PipelineLayout,
    /// Dropped last: the device is one of it.
    pub instance: Instance,
}

// SAFETY: the handles name the device and its queue. What Vulkan wants one caller
// at a time for (the queue, and the pools of commands) is used under the lock of
// `Queue`; all other functions of a device may be called from every thread.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

impl Context {
    /// The bytes of the push constant: the address of the arguments.
    pub const PUSHED: u32 = 8;

    /// Opens the device `index` of those that the instance lists.
    pub fn new(instance: Instance, index: u32, name: &str) -> Result<Self> {
        let description =
            instance.devices().into_iter().nth(index as usize).filter(|description| description.name == name);
        let description = description
            .ok_or_else(|| Error::Unavailable(format!("this machine has no device {index} named {name}")))?;

        let presents = instance.surfaces.is_some() && description.has(&instance, Constant::SWAPCHAIN_EXTENSION);
        let extensions = if presents { vec![Constant::SWAPCHAIN_EXTENSION.as_ptr()] } else { Vec::new() };

        let priority = 1.0f32;
        let queue = api::DeviceQueueCreateInfo {
            structure: StructureType::DEVICE_QUEUE_CREATE_INFO,
            next: null(),
            flags: 0,
            queue_family_index: description.family,
            queue_count: 1,
            queue_priorities: &priority,
        };
        let mut features = Features::used(&description);
        let mut device = null_mut();
        let code = features.chained(|chain| {
            let info = api::DeviceCreateInfo {
                structure: StructureType::DEVICE_CREATE_INFO,
                next: (&raw const *chain).cast(),
                flags: 0,
                queue_create_info_count: 1,
                queue_create_infos: &queue,
                enabled_layer_count: 0,
                enabled_layer_names: null(),
                enabled_extension_count: extensions.len() as u32,
                enabled_extension_names: extensions.as_ptr(),
                enabled_features: null(),
            };
            // SAFETY: the structures live until the call returns, and ask for
            // features that the device said it has.
            unsafe { (instance.functions.create_device)(description.handle, &info, null(), &mut device) }
        });
        code.check("vkCreateDevice")?;

        // SAFETY: the function takes a device of the instance and a name that ends
        // with zero.
        let find = |name: &CStr| unsafe { (instance.functions.get_device_proc_addr)(device, name.as_ptr()) };
        // SAFETY: `find` gives the functions of Vulkan by their names.
        let functions = match unsafe { api::DeviceFunctions::load(find) } {
            Ok(functions) => functions,
            Err(error) => {
                type Destroy = unsafe extern "system" fn(api::Device, *const c_void);
                if let Some(destroy) = find(c"vkDestroyDevice") {
                    // SAFETY: the function has this type, and nothing else uses
                    // the device.
                    unsafe { std::mem::transmute::<api::VoidFunction, Destroy>(destroy)(device, null()) };
                }
                return Err(error);
            }
        };
        // SAFETY: as above.
        let swapchains = if presents { unsafe { api::SwapchainFunctions::load(find) }.ok() } else { None };
        let (family, queue) = (description.family, null_mut());
        let mut context = Self { family, description, device, functions, swapchains, queue, layout: 0, instance };
        // SAFETY: the device was made with one queue of this family.
        unsafe { (functions.get_device_queue)(device, context.family, 0, &mut context.queue) };

        let range =
            api::PushConstantRange { stage_flags: Constant::SHADER_STAGE_COMPUTE, offset: 0, size: Self::PUSHED };
        let info = api::PipelineLayoutCreateInfo {
            structure: StructureType::PIPELINE_LAYOUT_CREATE_INFO,
            next: null(),
            flags: 0,
            set_layout_count: 0,
            set_layouts: null(),
            push_constant_range_count: 1,
            push_constant_ranges: &range,
        };
        // SAFETY: the structures live until the call returns. (If it fails, `drop`
        // destroys the device.)
        unsafe { (functions.create_pipeline_layout)(device, &info, null(), &mut context.layout) }
            .check("vkCreatePipelineLayout")?;
        Ok(context)
    }

    /// What the validation layer said, if it listens.
    pub fn reports(&self) -> &Reports {
        self.instance.reports()
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: everything that was made of the device holds this context, so
        // nothing of it is left but the layout, and no work is running.
        unsafe {
            (self.functions.destroy_pipeline_layout)(self.device, self.layout, null());
            (self.functions.destroy_device)(self.device, null());
        }
    }
}
