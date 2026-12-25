use crate::backend::{Allocation, Command, GroupCount, QueueObject, Resource};
use crate::buffer::Buffer;
use crate::device::{Device, Lock};
use crate::error::{Error, Result};
use crate::ir::Access;
use crate::kernel::{Element, UInt3, Vector};
use crate::program::Invocation;
use crate::render::{Pass, Targets};
use crate::texels::Texels;
use crate::texture::{Texture, TextureDescriptor, TextureFormat, TextureStorage};
use mibri_macros::kernel;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, Weak};
use std::time::Duration;

/// How many invocations of a kernel run.
#[derive(Clone, Debug)]
pub enum Dispatch {
    /// So many, per axis. A kernel whose invocations work together (it has a
    /// barrier, shared memory or subgroup operations) needs multiples of its
    /// workgroup size.
    Invocations([u32; 3]),
    /// So many workgroups, per axis.
    Groups([u32; 3]),
    /// As many workgroups as the first three elements say when the kernel
    /// starts. Unlike other dispatches they are not divided: more along an axis
    /// than the device starts at once, 65535 with some, are left out.
    Indirect(Buffer<u32>),
}

impl From<u32> for Dispatch {
    fn from(x: u32) -> Self {
        Self::Invocations([x, 1, 1])
    }
}

impl From<[u32; 1]> for Dispatch {
    fn from([x]: [u32; 1]) -> Self {
        Self::Invocations([x, 1, 1])
    }
}

impl From<[u32; 2]> for Dispatch {
    fn from([x, y]: [u32; 2]) -> Self {
        Self::Invocations([x, y, 1])
    }
}

impl From<[u32; 3]> for Dispatch {
    fn from(size: [u32; 3]) -> Self {
        Self::Invocations(size)
    }
}

/// All queues of a device, for the host to know when it can touch memory
/// itself.
#[derive(Default)]
pub(crate) struct Activity {
    queues: Mutex<Vec<Weak<Queue>>>,
    /// Held shared by whoever submits (see [`Turn`]), and alone by the host while it copies.
    memory: RwLock<()>,
}

impl Activity {
    fn queues(&self) -> Vec<Arc<Queue>> {
        let mut queues = Lock::get(&self.queues);
        queues.retain(|queue| queue.strong_count() > 0);
        queues.iter().filter_map(Weak::upgrade).collect()
    }

    /// Runs `copy` while no work runs or starts, or gives `None` if some does.
    pub fn while_idle<R>(&self, copy: impl FnOnce() -> R) -> Option<R> {
        let _alone = self.memory.write().unwrap_or_else(PoisonError::into_inner);
        self.queues().iter().all(|queue| queue.is_idle()).then(copy)
    }

    /// Lets go of what finished work used.
    pub fn release_finished(&self) {
        self.queues().iter().for_each(|queue| queue.release_finished());
    }
}

/// A queue and what its unfinished work uses.
pub(crate) struct Queue {
    activity: Arc<Activity>,
    /// Held while something is submitted, or several things that nothing may
    /// come between.
    turn: Mutex<()>,
    object: Arc<dyn QueueObject>,
    running: Mutex<VecDeque<(u64, Arc<Vec<Command>>)>>,
    /// The first failure of submitted work that `wait_all` has not reported.
    failure: Mutex<Option<Error>>,
}

impl Queue {
    pub fn new(object: Arc<dyn QueueObject>, activity: &Arc<Activity>) -> Arc<Self> {
        let activity = activity.clone();
        let queue = Arc::new(Self {
            activity,
            turn: Mutex::default(),
            object,
            running: Mutex::default(),
            failure: Mutex::default(),
        });
        Lock::get(&queue.activity.queues).push(Arc::downgrade(&queue));
        queue
    }

    pub fn object(&self) -> &Arc<dyn QueueObject> {
        &self.object
    }

    fn submit(&self, commands: Vec<Command>, waits: &[Fence]) -> Result<Fence> {
        self.turn().submit(commands, waits)
    }

    /// Keeps everyone else from submitting until it is dropped.
    pub fn turn(&self) -> Turn<'_> {
        let alone = Lock::get(&self.turn);
        let shared = self.activity.memory.read().unwrap_or_else(PoisonError::into_inner);
        Turn { queue: self, _shared: shared, _alone: alone }
    }

    /// Submits; for whoever has the [`Turn`].
    fn start(&self, commands: Vec<Command>, waits: &[Fence]) -> Result<Fence> {
        let commands = Arc::new(commands);
        let mut running = Lock::get(&self.running);
        // SAFETY: `Commands` only makes commands that were checked, and they
        // are kept until they are done.
        let submission = unsafe { self.object.submit(commands.clone(), waits) }?;
        running.push_back((submission, commands));
        let finished = self.finished(&mut running);
        drop(running);
        // Resources are freed here, without the lock.
        drop(finished);
        Ok(Fence { queue: self.object.clone(), submission })
    }

    /// Takes out the work that is over, and remembers if any of it failed.
    fn finished(&self, running: &mut VecDeque<(u64, Arc<Vec<Command>>)>) -> Vec<Arc<Vec<Command>>> {
        let mut out = Vec::new();
        while let Some((submission, _)) = running.front() {
            match self.object.is_done(*submission) {
                Ok(true) => {}
                Ok(false) => break,
                Err(error) => {
                    Lock::get(&self.failure).get_or_insert(error);
                }
            }
            out.extend(running.pop_front().map(|(_, commands)| commands));
        }
        out
    }

    /// Lets go of what finished work used.
    pub fn release_finished(&self) {
        let finished = self.finished(&mut Lock::get(&self.running));
        // Resources are freed here, without the lock.
        drop(finished);
    }

    pub fn is_idle(&self) -> bool {
        let last = Lock::get(&self.running).back().map(|(submission, _)| *submission);
        last.is_none_or(|submission| self.object.is_done(submission).unwrap_or(false))
    }

    /// Waits for everything submitted so far, and reports the first failure
    /// since the last call.
    pub fn wait_all(&self) -> Result<()> {
        let last = Lock::get(&self.running).back().map(|(submission, _)| *submission);
        let waited = last.map_or(Ok(()), |last| self.object.wait(last, None));
        self.release_finished();
        match Lock::get(&self.failure).take() {
            Some(failure) => Err(failure),
            None => waited,
        }
    }
}

/// The right to submit to a queue. What is submitted with one of them is done
/// without anything in between.
pub(crate) struct Turn<'a> {
    queue: &'a Queue,
    /// Also keeps the host from copying in between.
    _shared: RwLockReadGuard<'a, ()>,
    _alone: MutexGuard<'a, ()>,
}

impl Turn<'_> {
    fn submit(&self, commands: Vec<Command>, waits: &[Fence]) -> Result<Fence> {
        self.queue.start(commands, waits)
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // The work uses memory that is about to be freed.
        let _ = self.wait_all();
    }
}

/// Tells when submitted work is done.
#[derive(Clone)]
pub struct Fence {
    pub(crate) queue: Arc<dyn QueueObject>,
    pub(crate) submission: u64,
}

impl std::fmt::Debug for Fence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fence").field("submission", &self.submission).finish_non_exhaustive()
    }
}

impl Fence {
    /// Waits, and reports if the work failed.
    pub fn wait(&self) -> Result<()> {
        self.queue.wait(self.submission, None)
    }

    pub fn wait_for(&self, timeout: Duration) -> Result<()> {
        self.queue.wait(self.submission, Some(timeout))
    }

    pub fn is_done(&self) -> Result<bool> {
        self.queue.is_done(self.submission)
    }
}

/// What the commands since the last barrier touch.
#[derive(Default)]
struct Hazards {
    touched: Vec<(usize, u64, u64, Access)>,
}

impl Hazards {
    /// Beyond this many entries a barrier costs less than looking through
    /// them.
    const MOST: usize = 256;

    fn entry(resource: &Resource, access: Access) -> Option<(usize, u64, u64, Access)> {
        fn address<T: ?Sized>(object: &Arc<T>) -> usize {
            Arc::as_ptr(object).cast::<()>() as usize
        }
        match resource {
            Resource::Memory { memory, range } => {
                let (start, end) = range.unwrap_or((0, u64::MAX));
                Some((address(memory), start, end, access))
            }
            Resource::Texture(texture) => match &texture.storage {
                TextureStorage::Object(object) => Some((address(object), 0, u64::MAX, access)),
                TextureStorage::Memory { texels, .. } => Some((address(texels), 0, u64::MAX, access)),
            },
            Resource::Sampler(_) => None,
        }
    }

    /// Notes the resources of the next command and says whether a barrier has
    /// to come before it.
    fn add(&mut self, resources: &[(Resource, Access)]) -> bool {
        let entries: Vec<_> = resources.iter().filter_map(|(r, access)| Self::entry(r, *access)).collect();
        let conflict = self.touched.len() > Self::MOST
            || entries.iter().any(|(id, start, end, access)| {
                self.touched.iter().any(|(other, other_start, other_end, other_access)| {
                    id == other
                        && start < other_end
                        && other_start < end
                        && (*access == Access::ReadWrite || *other_access == Access::ReadWrite)
                })
            });
        if conflict {
            self.touched.clear();
        }
        self.touched.extend(entries);
        conflict
    }
}

/// Memory that small pieces are taken from, one after the other.
#[derive(Default)]
struct Room(Option<(Arc<dyn Allocation>, u64)>);

impl Room {
    /// `size` bytes and their offset, a multiple of 256. `make` gives new memory
    /// when there is too little left.
    fn take(
        &mut self,
        size: u64,
        make: impl FnOnce() -> Result<Arc<dyn Allocation>>,
    ) -> Result<(Arc<dyn Allocation>, u64)> {
        let (memory, offset) = match self.0.take() {
            Some((memory, used)) if memory.size() - used >= size => (memory, used),
            _ => (make()?, 0),
        };
        let used = (offset + size).next_multiple_of(256).min(memory.size());
        self.0 = Some((memory.clone(), used));
        Ok((memory, offset))
    }
}

/// A list of work for a queue. Commands take effect as if they ran one after
/// the other; those that do not touch the same memory may run at the same
/// time.
pub struct Commands {
    device: Device,
    queue: Arc<Queue>,
    list: Vec<Command>,
    hazards: Hazards,
    waits: Vec<Fence>,
    staging: Room,
    /// For the sizes of indirect dispatches.
    counts: Room,
}

impl Commands {
    /// Most parts a dispatch is divided into. All invocations that an axis can
    /// have need half as many, on devices that start 2^16 workgroups at once.
    pub(crate) const MOST_PARTS: u64 = 1 << 17;

    pub(crate) fn new(device: &Device, queue: Arc<Queue>) -> Self {
        Self {
            device: device.clone(),
            queue,
            list: Vec::new(),
            hazards: Hazards::default(),
            waits: Vec::new(),
            staging: Room::default(),
            counts: Room::default(),
        }
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub(crate) fn push(&mut self, command: Command, resources: &[(Resource, Access)]) {
        if self.hazards.add(resources) {
            self.list.push(Command::Barrier);
        }
        self.list.push(command);
    }

    /// Records several commands that belong together. If one fails, none of
    /// them stays in the list.
    pub(crate) fn together<R>(&mut self, record: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        let length = self.list.len();
        let result = record(self);
        if result.is_err() {
            self.list.truncate(length);
            // Barriers may be gone, too, that later commands rely on.
            self.hazards.touched.clear();
            if length > 0 {
                self.list.push(Command::Barrier);
            }
        }
        result
    }

    /// Starts this list only after the work of another queue is done.
    pub fn wait_for(&mut self, fence: &Fence) -> &mut Self {
        if !Arc::ptr_eq(&fence.queue, self.queue.object()) {
            self.waits.push(fence.clone());
        }
        self
    }

    /// Runs a kernel.
    pub fn dispatch(&mut self, mut invocation: Invocation, size: impl Into<Dispatch>) -> Result<&mut Self> {
        let compiled = self.device.compiled(&invocation)?;
        let workgroup = invocation.key.workgroup;
        let mut resources = std::mem::take(&mut invocation.resources);
        let too_many = || Error::Invalid(format!("{}: more than 2^32 invocations along an axis", invocation.name));
        let (groups, invocations) = match size.into() {
            Dispatch::Invocations(size) => {
                if size.contains(&0) {
                    return Ok(self);
                }
                if compiled.collective && size.iter().zip(workgroup).any(|(size, group)| size % group != 0) {
                    return Err(Error::Invalid(format!(
                        "{}: its invocations work together, so {size:?} of them must be whole workgroups of {workgroup:?}",
                        invocation.name,
                    )));
                }
                let groups = std::array::from_fn(|i| size[i].div_ceil(workgroup[i]));
                // The last workgroup's invocations have numbers too.
                if groups.iter().zip(workgroup).any(|(groups, size)| *groups as u64 * size as u64 > 1 << 32) {
                    return Err(too_many());
                }
                (GroupCount::Direct(groups), Some(size))
            }
            Dispatch::Groups(groups) => {
                if groups.contains(&0) {
                    return Ok(self);
                }
                let mut size = [0; 3];
                for axis in 0..3 {
                    size[axis] = groups[axis].checked_mul(workgroup[axis]).ok_or_else(too_many)?;
                }
                (GroupCount::Direct(groups), Some(size))
            }
            Dispatch::Indirect(buffer) => {
                self.check_device(&buffer.device)?;
                if buffer.len() < 3 {
                    return Err(Error::Invalid("an indirect dispatch reads three numbers".to_owned()));
                }
                let buffer = self.limited(buffer)?;
                let range = Some((buffer.offset, buffer.offset + 12));
                resources.push((Resource::Memory { memory: buffer.memory.clone(), range }, Access::Read));
                (GroupCount::Indirect(buffer.memory, buffer.offset), None)
            }
        };
        let program = compiled.program;
        let part = |arguments: Vec<u8>, groups: GroupCount, resources: Vec<(Resource, Access)>| Command::Dispatch {
            program: program.clone(),
            arguments,
            workgroup,
            groups,
            resources,
        };
        let most = self.device.backend().target().max_groups.map(|most| most.max(1));
        let parts = match &groups {
            GroupCount::Direct(groups) => {
                (0..3).fold(1u64, |parts, axis| parts.saturating_mul(groups[axis].div_ceil(most[axis]) as u64))
            }
            GroupCount::Indirect(..) => 1,
        };
        if parts > Self::MOST_PARTS {
            return Err(Error::Invalid(format!("{}: a dispatch of {parts} parts is too large", invocation.name)));
        }
        if self.hazards.add(&resources) {
            self.list.push(Command::Barrier);
        }
        let groups = match groups {
            GroupCount::Direct(groups) if parts > 1 => groups,
            whole => {
                let arguments = std::mem::take(invocation.arguments(invocations, [0; 3]));
                self.list.push(part(arguments, whole, resources));
                return Ok(self);
            }
        };
        // The parts belong to one dispatch, so nothing is between them.
        let starts = |axis: usize| (0..groups[axis]).step_by(most[axis] as usize);
        for z in starts(2) {
            for y in starts(1) {
                for x in starts(0) {
                    let first = [x, y, z];
                    let count = std::array::from_fn(|axis| (groups[axis] - first[axis]).min(most[axis]));
                    let arguments = invocation.arguments(invocations, first).clone();
                    self.list.push(part(arguments, GroupCount::Direct(count), resources.clone()));
                }
            }
        }
        Ok(self)
    }

    /// The three numbers of an indirect dispatch, held to what the device
    /// starts at once. Nobody else would check them.
    fn limited(&mut self, counts: Buffer<u32>) -> Result<Buffer<u32>> {
        let target = self.device.backend().target();
        let most = target.max_groups;
        if !target.checked || most == [u32::MAX; 3] {
            return Ok(counts);
        }
        const MANY: u64 = 1 << 14;
        let (memory, offset) = self.counts.take(12, || self.device.scratch(MANY))?;
        let start = offset as usize / size_of::<u32>();
        let limited = Buffer::from_memory(&self.device, memory, start + 3).slice(start..);
        self.dispatch(Self::limit(Vector(most), &counts, &limited), 1)?;
        Ok(limited)
    }

    #[kernel(workgroup = 1)]
    fn limit(most: UInt3, counts: &[u32], limited: &mut [u32]) {
        limited[0] = counts[0].min(most.x);
        limited[1] = counts[1].min(most.y);
        limited[2] = counts[2].min(most.z);
    }

    fn check_device(&self, device: &Device) -> Result<()> {
        if device.is(&self.device) { Ok(()) } else { Err(Error::Invalid("a resource of another device".to_owned())) }
    }

    /// Copies all of `from` to the start of `to`.
    pub fn copy<T: Element>(&mut self, from: &Buffer<T>, to: &Buffer<T>) -> Result<&mut Self> {
        self.check_device(&from.device)?;
        self.check_device(&to.device)?;
        if from.length > to.length {
            return Err(Error::Invalid(format!("copying {} elements to a buffer of {}", from.length, to.length)));
        }
        if from.overlaps(&to.slice(..from.length)) {
            return Err(Error::Invalid("the source and destination of a copy overlap".to_owned()));
        }
        self.copy_bytes((from.memory.clone(), from.offset), (to.memory.clone(), to.offset), from.size());
        Ok(self)
    }

    fn copy_bytes(&mut self, from: (Arc<dyn Allocation>, u64), to: (Arc<dyn Allocation>, u64), size: u64) {
        let resources = [
            (Resource::Memory { memory: from.0.clone(), range: Some((from.1, from.1 + size)) }, Access::Read),
            (Resource::Memory { memory: to.0.clone(), range: Some((to.1, to.1 + size)) }, Access::ReadWrite),
        ];
        self.push(Command::Copy { from, to, size }, &resources);
    }

    /// Copies `data`, as it is now, to the start of the buffer.
    pub fn write<T: Element>(&mut self, buffer: &Buffer<T>, data: &[T]) -> Result<&mut Self> {
        self.check_device(&buffer.device)?;
        if data.len() > buffer.length {
            return Err(Error::Invalid(format!("writing {} elements to a buffer of {}", data.len(), buffer.length)));
        }
        self.upload_bytes(buffer.memory.clone(), buffer.offset, bytemuck::cast_slice(data))?;
        Ok(self)
    }

    /// Puts bytes into memory the device can copy from.
    fn stage(&mut self, bytes: &[u8]) -> Result<(Arc<dyn Allocation>, u64)> {
        let size = bytes.len() as u64;
        let (memory, offset) = self.staging.take(size, || self.device.staging(size))?;
        let Some(mapped) = memory.mapped() else {
            return Err(Error::Invalid("host memory is not mapped".to_owned()));
        };
        // SAFETY: `size` bytes from `offset` on lie in the allocation, and no
        // one else uses them: the pool gives memory to one list at a time.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.add(offset as usize).as_ptr(), bytes.len());
        }
        Ok((memory, offset))
    }

    pub(crate) fn upload_bytes(&mut self, to: Arc<dyn Allocation>, offset: u64, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let from = self.stage(bytes)?;
        self.copy_bytes(from, (to, offset), bytes.len() as u64);
        Ok(())
    }

    /// Sets every byte to zero. The size must be a multiple of four bytes.
    pub fn clear<T: Element>(&mut self, buffer: &Buffer<T>) -> Result<&mut Self> {
        self.fill_words(buffer, 0)
    }

    /// Sets every four bytes to `value`.
    pub fn fill<T: Element>(&mut self, buffer: &Buffer<T>, value: u32) -> Result<&mut Self> {
        self.fill_words(buffer, value)
    }

    fn fill_words<T: Element>(&mut self, buffer: &Buffer<T>, value: u32) -> Result<&mut Self> {
        self.check_device(&buffer.device)?;
        if !buffer.offset.is_multiple_of(4) || !buffer.size().is_multiple_of(4) {
            return Err(Error::Invalid("only whole groups of four bytes can be filled".to_owned()));
        }
        self.fill_bytes(buffer.memory.clone(), buffer.offset, buffer.size(), value);
        Ok(self)
    }

    pub(crate) fn fill_bytes(&mut self, memory: Arc<dyn Allocation>, offset: u64, size: u64, value: u32) {
        let range = Some((offset, offset + size));
        let resources = [(Resource::Memory { memory: memory.clone(), range }, Access::ReadWrite)];
        self.push(Command::Fill { memory, offset, size, value }, &resources);
    }

    fn check_level(texture: &TextureDescriptor, level: u32, size: u64) -> Result<()> {
        if level >= texture.levels {
            return Err(Error::Invalid(format!("the texture has no level {level}")));
        }
        if texture.samples > 1 {
            return Err(Error::Invalid("a multisampled texture cannot be copied; resolve it".to_owned()));
        }
        let expected = texture.level_size(level);
        if size != expected {
            return Err(Error::Invalid(format!("level {level} takes {expected} bytes, not {size}")));
        }
        Ok(())
    }

    /// Replaces a level of a texture: rows from the top, layer after layer,
    /// packed.
    pub fn write_texture(&mut self, texture: &Texture, level: u32, texels: &[u8]) -> Result<&mut Self> {
        self.check_device(&texture.device)?;
        Self::check_level(texture.descriptor(), level, texels.len() as u64)?;
        let from = self.stage(texels)?;
        self.texture_from(from, texture, level);
        Ok(self)
    }

    pub fn copy_buffer_to_texture(&mut self, from: &Buffer<u8>, texture: &Texture, level: u32) -> Result<&mut Self> {
        self.check_device(&texture.device)?;
        self.check_device(&from.device)?;
        Self::check_level(texture.descriptor(), level, from.size())?;
        Self::check_offset(from.offset, texture.descriptor().format)?;
        self.texture_from((from.memory.clone(), from.offset), texture, level);
        Ok(self)
    }

    fn check_offset(offset: u64, format: TextureFormat) -> Result<()> {
        if offset.is_multiple_of(format.size().max(4) as u64) {
            return Ok(());
        }
        Err(Error::Invalid("texels in a buffer start at a multiple of their size and of 4".to_owned()))
    }

    fn texture_from(&mut self, from: (Arc<dyn Allocation>, u64), texture: &Texture, level: u32) {
        let size = texture.descriptor().level_size(level);
        if let TextureStorage::Memory { texels, .. } = &texture.memory.storage {
            let offset = Texels::layout(texture.descriptor()).1[level as usize];
            return self.copy_bytes(from, (texels.clone(), offset), size);
        }
        let memory = Resource::Memory { memory: from.0.clone(), range: Some((from.1, from.1 + size)) };
        let resources = [(memory, Access::Read), (Resource::Texture(texture.memory.clone()), Access::ReadWrite)];
        self.push(Command::CopyToTexture { from, texture: texture.memory.clone(), level }, &resources);
    }

    pub fn copy_texture_to_buffer(&mut self, texture: &Texture, level: u32, to: &Buffer<u8>) -> Result<&mut Self> {
        self.check_device(&texture.device)?;
        self.check_device(&to.device)?;
        Self::check_level(texture.descriptor(), level, to.size())?;
        Self::check_offset(to.offset, texture.descriptor().format)?;
        let to = (to.memory.clone(), to.offset);
        let size = texture.descriptor().level_size(level);
        if let TextureStorage::Memory { texels, .. } = &texture.memory.storage {
            let offset = Texels::layout(texture.descriptor()).1[level as usize];
            self.copy_bytes((texels.clone(), offset), to, size);
            return Ok(self);
        }
        let memory = Resource::Memory { memory: to.0.clone(), range: Some((to.1, to.1 + size)) };
        let resources = [(Resource::Texture(texture.memory.clone()), Access::Read), (memory, Access::ReadWrite)];
        self.push(Command::CopyFromTexture { texture: texture.memory.clone(), level, to }, &resources);
        Ok(self)
    }

    /// Draws to textures: `draw` gets the pass and gives it what to draw.
    pub fn render(
        &mut self,
        targets: &Targets<'_>,
        draw: impl FnOnce(&mut Pass<'_>) -> Result<()>,
    ) -> Result<&mut Self> {
        for texture in targets.textures() {
            self.check_device(&texture.device)?;
        }
        let device = self.device.clone();
        let mut pass = Pass::new(&device, targets)?;
        draw(&mut pass)?;
        self.together(|commands| pass.finish(commands))?;
        Ok(self)
    }

    /// Whether nothing was recorded.
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// Hands the work to the queue, which starts it at once.
    ///
    /// It sees everything that was written with [`Buffer::write`],
    /// [`Texture::write`] or while creating a resource, on any queue.
    pub fn submit(mut self) -> Result<Fence> {
        if !Arc::ptr_eq(&self.queue, self.device.own_queue()) {
            let mut last = Lock::get(self.device.last_upload());
            // Once it is over, also if it failed, nobody has to ask again.
            if let Some(upload) = last.take()
                && !upload.is_done()?
            {
                self.waits.push(upload.clone());
                *last = Some(upload);
            }
        }
        self.queue.submit(self.list, &self.waits)
    }

    /// Submits something that other queues have to see without being told.
    pub(crate) fn submit_upload(self) -> Result<()> {
        let device = self.device.clone();
        let mut last = Lock::get(device.last_upload());
        *last = Some(self.queue.submit(self.list, &self.waits)?);
        Ok(())
    }

    /// Submits to the queue that the turn is for, which has to be the list's.
    pub(crate) fn submit_in(self, turn: &Turn<'_>) -> Result<Fence> {
        debug_assert!(std::ptr::eq(&*self.queue, turn.queue), "a turn of another queue");
        turn.submit(self.list, &self.waits)
    }
}
