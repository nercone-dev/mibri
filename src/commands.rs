use crate::backend::{Allocation, Command, GroupCount, QueueObject, Resource, TextureObject};
use crate::buffer::Buffer;
use crate::device::{Device, Lock, QueueKind};
use crate::error::{Error, Result};
use crate::ir::Access;
use crate::kernel::{Element, Global, Integer, UInt2, UInt3, Vector};
use crate::program::Invocation;
use crate::render::{Load, Pass, RenderPass, Targets};
use crate::texels::Texels;
use crate::texture::{Texture, TextureDescriptor, TextureFormat, TextureMemory, TextureRegion, TextureStorage};
use mibri_macros::kernel;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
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

/// A part of a resource that a command reads or writes: bytes of memory, or
/// levels of a texture object.
struct Place<'a> {
    /// Tells resources apart, as long as they exist.
    id: usize,
    owner: Owner<'a>,
    start: u64,
    end: u64,
}

#[derive(Clone, Copy)]
enum Owner<'a> {
    Memory(&'a Arc<dyn Allocation>),
    Texture(&'a Arc<dyn TextureObject>),
}

impl<'a> Place<'a> {
    fn address<T: ?Sized>(object: &Arc<T>) -> usize {
        Arc::as_ptr(object).cast::<()>() as usize
    }

    fn memory(memory: &'a Arc<dyn Allocation>, start: u64, end: u64) -> Self {
        Self { id: Self::address(memory), owner: Owner::Memory(memory), start, end }
    }

    /// Levels of a texture. (Where it is memory, all of it.)
    fn texture(texture: &'a TextureMemory, levels: Range<u32>) -> Self {
        match &texture.storage {
            TextureStorage::Object(object) => {
                let (start, end) = (levels.start.into(), levels.end.into());
                Self { id: Self::address(object), owner: Owner::Texture(object), start, end }
            }
            TextureStorage::Memory { texels, .. } => Self::memory(texels, 0, texels.size()),
        }
    }

    /// `None` for what nobody writes to.
    fn of(resource: &'a Resource) -> Option<Self> {
        match resource {
            Resource::Memory { memory, range } => {
                let (start, end) = range.unwrap_or((0, memory.size()));
                Some(Self::memory(memory, start, end))
            }
            Resource::Texture(texture) => Some(Self::texture(texture, 0..texture.descriptor.levels)),
            Resource::Sampler(_) => None,
        }
    }
}

/// What a command does to a place.
#[derive(Clone, Copy, PartialEq)]
enum Usage {
    Read,
    /// Writes there, perhaps not everywhere.
    Change,
    /// Writes all of it anew, as far as anyone can tell.
    Replace,
}

impl Command {
    /// Calls `visit` for everything the command touches.
    fn places<'a>(&'a self, visit: &mut dyn FnMut(Place<'a>, Usage)) {
        let mut resources = |list: &'a [(Resource, Access)], written: Usage| {
            for (resource, access) in list {
                if let Some(place) = Place::of(resource) {
                    visit(place, if *access == Access::ReadWrite { written } else { Usage::Read });
                }
            }
        };
        let replaced = |is_all: bool| if is_all { Usage::Replace } else { Usage::Change };
        match self {
            // A copy of rows leaves out what lies between them.
            Self::Dispatch { resources: list, copies, .. } => resources(list, replaced(!copies)),
            Self::Render(pass) => {
                resources(&pass.resources, Usage::Change);
                for color in &pass.colors {
                    let is_all = matches!(color.load, Load::Clear(_)) && color.texture.descriptor.depth == 1;
                    visit(Place::texture(&color.texture, color.level..color.level + 1), replaced(is_all));
                    if let Some(resolve) = &color.resolve {
                        visit(Place::texture(resolve, 0..1), replaced(resolve.descriptor.depth == 1));
                    }
                }
                if let Some((texture, load)) = &pass.depth {
                    let is_all = matches!(load, Load::Clear(_)) && texture.descriptor.depth == 1;
                    visit(Place::texture(texture, 0..1), replaced(is_all));
                }
            }
            Self::Copy { from, to, size } => {
                visit(Place::memory(&from.0, from.1, from.1 + size), Usage::Read);
                visit(Place::memory(&to.0, to.1, to.1 + size), Usage::Replace);
            }
            Self::Fill { memory, offset, size, .. } => {
                visit(Place::memory(memory, *offset, offset + size), Usage::Replace);
            }
            Self::CopyToTexture { from, texture, region } => {
                let is_all = *region == texture.descriptor.level(region.level);
                let size = texture.descriptor.region_size(region);
                visit(Place::memory(&from.0, from.1, from.1 + size), Usage::Read);
                visit(Place::texture(texture, region.level..region.level + 1), replaced(is_all));
            }
            Self::CopyFromTexture { texture, region, to } => {
                let size = texture.descriptor.region_size(region);
                visit(Place::texture(texture, region.level..region.level + 1), Usage::Read);
                visit(Place::memory(&to.0, to.1, to.1 + size), Usage::Replace);
            }
            Self::Barrier => {}
        }
    }

    /// Whether what it writes is just what it reads.
    fn is_copy(&self) -> bool {
        match self {
            Self::Copy { .. } | Self::CopyToTexture { .. } | Self::CopyFromTexture { .. } => true,
            Self::Dispatch { copies, .. } => *copies,
            _ => false,
        }
    }
}

/// Keeps an address from being used again, not the resource.
enum Shadow {
    Memory(Weak<dyn Allocation>),
    Texture(Weak<dyn TextureObject>),
}

impl Shadow {
    fn exists(&self) -> bool {
        match self {
            Self::Memory(memory) => memory.strong_count() > 0,
            Self::Texture(texture) => texture.strong_count() > 0,
        }
    }
}

/// What failed work should have written, and why it did not. Whoever reads
/// that gets the error; nobody else's reading takes it away.
#[derive(Default)]
struct Losses(Vec<Loss>);

struct Loss {
    id: usize,
    shadow: Arc<Shadow>,
    start: u64,
    end: u64,
    error: Error,
}

impl Losses {
    fn find(&self, place: &Place<'_>) -> Option<&Error> {
        let meets = |loss: &&Loss| loss.id == place.id && loss.start < place.end && place.start < loss.end;
        self.0.iter().find(meets).map(|loss| &loss.error)
    }

    /// Forgets a place, as all of it was written anew. What lies around it
    /// stays lost.
    fn heal(&mut self, place: &Place<'_>) {
        if self.find(place).is_none() {
            return;
        }
        for loss in std::mem::take(&mut self.0) {
            if loss.id != place.id {
                self.0.push(loss);
                continue;
            }
            for (start, end) in [(loss.start, loss.end.min(place.start)), (loss.start.max(place.end), loss.end)] {
                if start < end {
                    self.0.push(Loss { shadow: loss.shadow.clone(), error: loss.error.clone(), start, end, ..loss });
                }
            }
        }
    }

    fn add(&mut self, place: &Place<'_>, error: Error) {
        self.heal(place);
        let shadow = Arc::new(match place.owner {
            Owner::Memory(memory) => Shadow::Memory(Arc::downgrade(memory)),
            Owner::Texture(texture) => Shadow::Texture(Arc::downgrade(texture)),
        });
        self.0.push(Loss { id: place.id, shadow, start: place.start, end: place.end, error });
    }

    /// Gives the error of a place to someone who reads it, once: whoever goes on
    /// after that knows.
    fn take(&mut self, place: &Place<'_>) -> Option<Error> {
        let error = self.find(place).cloned()?;
        self.heal(place);
        Some(error)
    }

    /// Takes the end of some work into account. Copies of what is lost are
    /// lost, too. What a kernel makes of it is up to the kernel.
    fn settle(&mut self, commands: &[Command], failure: Option<&Error>) {
        if failure.is_none() && self.0.is_empty() {
            return;
        }
        self.0.retain(|loss| loss.shadow.exists());
        for command in commands {
            let mut error = failure.cloned();
            if error.is_none() && command.is_copy() {
                command.places(&mut |place, usage| {
                    if usage == Usage::Read && error.is_none() {
                        error = self.find(&place).cloned();
                    }
                });
            }
            command.places(&mut |place, usage| match (&error, usage) {
                (_, Usage::Read) | (None, Usage::Change) => {}
                (Some(error), _) => self.add(&place, error.clone()),
                (None, Usage::Replace) => self.heal(&place),
            });
        }
    }
}

/// Who is about to change what the device works with.
#[derive(Default)]
struct Presence {
    /// How many [`Turn`]s there are.
    submitting: usize,
    /// The memory that the host copies from or to.
    copying: Vec<usize>,
}

/// All queues of a device, for the host to know when it can touch memory
/// itself.
#[derive(Default)]
pub(crate) struct Activity {
    queues: Mutex<Vec<Weak<Queue>>>,
    presence: Mutex<Presence>,
    /// Somebody in `presence` is gone.
    changed: Condvar,
    losses: Mutex<Losses>,
}

/// Memory that the host copies from or to, until this is dropped.
struct Copying<'a> {
    activity: &'a Activity,
    id: usize,
}

impl Drop for Copying<'_> {
    fn drop(&mut self) {
        Lock::get(&self.activity.presence).copying.retain(|id| *id != self.id);
        self.activity.changed.notify_all();
    }
}

impl Activity {
    fn queues(&self) -> Vec<Arc<Queue>> {
        let mut queues = Lock::get(&self.queues);
        queues.retain(|queue| queue.strong_count() > 0);
        queues.iter().filter_map(Weak::upgrade).collect()
    }

    /// Runs `copy`, which touches this memory, if no work runs. Work that is
    /// submitted meanwhile waits for it only if it uses the same memory.
    /// `None` if something runs, or is about to: who submits may take long.
    pub fn while_idle<R>(&self, memory: &Arc<dyn Allocation>, copy: impl FnOnce() -> R) -> Option<R> {
        let id = Place::address(memory);
        let _copying = {
            let mut presence = Lock::get(&self.presence);
            while presence.copying.contains(&id) {
                presence = self.changed.wait(presence).unwrap_or_else(PoisonError::into_inner);
            }
            if presence.submitting > 0 || !self.queues().iter().all(|queue| queue.is_idle()) {
                return None;
            }
            presence.copying.push(id);
            Copying { activity: self, id }
        };
        Some(copy())
    }

    /// Waits until the host copies nothing that these commands use.
    fn wait_for_host(&self, commands: &[Command]) {
        let mut presence = Lock::get(&self.presence);
        while !presence.copying.is_empty() && Self::uses_any(commands, &presence.copying) {
            presence = self.changed.wait(presence).unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn uses_any(commands: &[Command], memory: &[usize]) -> bool {
        let mut any = false;
        commands.iter().for_each(|command| command.places(&mut |place, _| any |= memory.contains(&place.id)));
        any
    }

    /// Lets go of what finished work used.
    pub fn release_finished(&self) {
        self.queues().iter().for_each(|queue| queue.release_finished());
    }

    /// The error of the work that should have written these bytes, if it failed
    /// and nobody who read them was told.
    pub fn check(&self, memory: &Arc<dyn Allocation>, start: u64, end: u64) -> Result<()> {
        self.release_finished();
        let error = Lock::get(&self.losses).take(&Place::memory(memory, start, end));
        error.map_or(Ok(()), Err)
    }

    /// Says that the host wrote these bytes, after all work that is done.
    pub fn written(&self, memory: &Arc<dyn Allocation>, start: u64, end: u64) {
        self.release_finished();
        Lock::get(&self.losses).heal(&Place::memory(memory, start, end));
    }
}

/// Work that was not over when somebody last asked.
struct Running {
    submission: u64,
    commands: Arc<Vec<Command>>,
    /// The work of other queues that it began after.
    waits: Vec<Fence>,
}

/// A queue and what its unfinished work uses.
pub(crate) struct Queue {
    activity: Arc<Activity>,
    kind: QueueKind,
    /// Held while something is submitted, or several things that nothing may
    /// come between.
    turn: Mutex<()>,
    object: Arc<dyn QueueObject>,
    running: Mutex<VecDeque<Running>>,
    /// For fences.
    this: Weak<Queue>,
    /// The first failure of submitted work that `wait_all` has not reported.
    failure: Mutex<Option<Error>>,
}

impl Queue {
    pub fn new(object: Arc<dyn QueueObject>, kind: QueueKind, activity: &Arc<Activity>) -> Arc<Self> {
        let activity = activity.clone();
        let queue = Arc::new_cyclic(|this| Self {
            this: this.clone(),
            activity,
            kind,
            turn: Mutex::default(),
            object,
            running: Mutex::default(),
            failure: Mutex::default(),
        });
        let mut queues = Lock::get(&queue.activity.queues);
        queues.retain(|queue| queue.strong_count() > 0);
        queues.push(Arc::downgrade(&queue));
        drop(queues);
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
        Lock::get(&self.activity.presence).submitting += 1;
        Turn { queue: self, _alone: alone }
    }

    /// Submits; for whoever has the [`Turn`].
    fn start(&self, commands: Vec<Command>, waits: &[Fence]) -> Result<Fence> {
        self.activity.wait_for_host(&commands);
        // What others did before this counts as done before it.
        self.activity.release_finished();
        let commands = Arc::new(commands);
        // Without the lock of `running`: some backends wait here, and others
        // may ask how far the work is. The turn keeps the order.
        // SAFETY: `Commands` only makes commands that were checked, and they
        // are kept until they are done.
        let submission = unsafe { self.object.submit(commands.clone(), waits) }?;
        let waits = waits.to_vec();
        Lock::get(&self.running).push_back(Running { submission, commands, waits });
        self.release_finished();
        Ok(Fence { queue: self.object.clone(), owner: self.this.clone(), submission })
    }

    /// Lets go of what finished work used, and remembers if any of it failed.
    pub fn release_finished(&self) {
        self.release_until(u64::MAX);
    }

    /// The same for the work up to a submission.
    fn release_until(&self, last: u64) {
        while let Some((submission, waits)) = self.first_finished(last) {
            // Their failures come first. Not with the lock: the queue of a fence
            // may look at this one at the same time. It cannot go on for ever, as
            // each looks only at what began earlier.
            for fence in waits {
                if let Some(queue) = fence.owner.upgrade() {
                    queue.release_until(fence.submission);
                }
            }
            let finished = self.finish(submission);
            // Resources are freed here, without the lock.
            drop(finished);
        }
    }

    /// The oldest work, if it is over, and what it waited for.
    fn first_finished(&self, last: u64) -> Option<(u64, Vec<Fence>)> {
        let running = Lock::get(&self.running);
        let first = running.front().filter(|first| first.submission <= last)?;
        // An error says that it is over, too.
        self.object.is_done(first.submission).unwrap_or(true).then(|| (first.submission, first.waits.clone()))
    }

    /// Takes out the oldest work, unless another thread was faster.
    fn finish(&self, submission: u64) -> Option<Running> {
        let mut running = Lock::get(&self.running);
        let first = running.pop_front_if(|first| first.submission == submission)?;
        let failure = self.object.is_done(submission).err();
        Lock::get(&self.activity.losses).settle(&first.commands, failure.as_ref());
        if let Some(failure) = failure {
            Lock::get(&self.failure).get_or_insert(failure);
        }
        Some(first)
    }

    pub fn is_idle(&self) -> bool {
        let last = Lock::get(&self.running).back().map(|last| last.submission);
        // An error says that it is over, too.
        last.is_none_or(|submission| self.object.is_done(submission).unwrap_or(true))
    }

    /// Waits for everything submitted so far, and gives the result of the last
    /// work. Failures stay for those they concern.
    pub fn settle(&self) -> Result<()> {
        let last = Lock::get(&self.running).back().map(|last| last.submission);
        let waited = last.map_or(Ok(()), |last| self.object.wait(last, None));
        self.release_finished();
        waited
    }

    /// Waits for everything submitted so far, and reports the first failure
    /// since the last call.
    pub fn wait_all(&self) -> Result<()> {
        let waited = self.settle();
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
    _alone: MutexGuard<'a, ()>,
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        Lock::get(&self.queue.activity.presence).submitting -= 1;
    }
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
    owner: Weak<Queue>,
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
        Place::of(resource).map(|place| (place.id, place.start, place.end, access))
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
    /// when there is too little left, of the size it is asked for: twice as
    /// much each time, so that a list with little to take gets little.
    fn take(
        &mut self,
        size: u64,
        make: impl FnOnce(u64) -> Result<Arc<dyn Allocation>>,
    ) -> Result<(Arc<dyn Allocation>, u64)> {
        const LARGE: u64 = 1 << 20;
        let (memory, offset) = match self.0.take() {
            Some((memory, used)) if memory.size() - used >= size => (memory, used),
            Some((memory, _)) => (make(size.max(LARGE.min(memory.size().saturating_mul(2))))?, 0),
            None => (make(size)?, 0),
        };
        let used = (offset + size).next_multiple_of(256).min(memory.size());
        self.0 = Some((memory.clone(), used));
        Ok((memory, offset))
    }
}

/// Where rows of texels are in memory. All but `row` and `image` are bytes.
struct Rows {
    offset: u64,
    /// From the first texel to the end of the last.
    span: u64,
    /// Texels from one row to the next.
    row: u32,
    /// Texels from one layer to the next.
    image: u32,
}

impl Rows {
    /// A region of a texture that lives in memory: packed from an offset on, and
    /// in the texture.
    fn of(texture: &TextureDescriptor, region: &TextureRegion, offset: u64) -> (Self, Self) {
        let texel = texture.format.size() as u64;
        let [width, height, depth] = region.size;
        let rows = |offset: u64, row: u32, image: u32| {
            let last = (depth as u64 - 1) * image as u64 + (height as u64 - 1) * row as u64;
            Self { offset, span: (last + width as u64) * texel, row, image }
        };
        // Textures in memory have less than 2^32 bytes, so nothing overflows.
        let [row, lines, _] = texture.extent(region.level);
        let [x, y, z] = region.origin.map(u64::from);
        let first = (z * lines as u64 + y) * row as u64 + x;
        let inside = Texels::layout(texture).1[region.level as usize] + first * texel;
        (rows(offset, width, width * height), rows(inside, row, row * lines))
    }
}

/// What a dispatch is for.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Kernel,
    /// What it writes is just what it reads.
    Copy,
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

    pub(crate) fn push_pass(&mut self, pass: RenderPass) {
        if self.hazards.add(&pass.resources) {
            self.list.push(Command::Barrier);
        }
        self.list.push(Command::Render(pass));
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
    pub fn dispatch(&mut self, invocation: Invocation, size: impl Into<Dispatch>) -> Result<&mut Self> {
        if self.queue.kind == QueueKind::Copy {
            // Some devices could do it, others only fail when it is submitted.
            return Err(Error::Invalid(format!("{}: a copy queue runs no kernels", invocation.name)));
        }
        self.start(invocation, size, Kind::Kernel)
    }

    /// The same on any queue. Copies are made of kernels only where every queue
    /// runs them.
    fn start(&mut self, mut invocation: Invocation, size: impl Into<Dispatch>, kind: Kind) -> Result<&mut Self> {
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
                let buffer = self.limited(buffer, workgroup)?;
                let range = Some((buffer.offset, buffer.offset + 12));
                resources.push((Resource::Memory { memory: buffer.memory.clone(), range }, Access::Read));
                (GroupCount::Indirect(buffer.memory, buffer.offset), None)
            }
        };
        let program = compiled.program;
        let copies = kind == Kind::Copy;
        let part = |arguments: Vec<u8>, groups: GroupCount, resources: Vec<(Resource, Access)>| Command::Dispatch {
            program: program.clone(),
            arguments,
            workgroup,
            groups,
            resources,
            copies,
        };
        let most = self.device.backend().target().groups_at_once(workgroup);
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
    fn limited(&mut self, counts: Buffer<u32>, workgroup: [u32; 3]) -> Result<Buffer<u32>> {
        let target = self.device.backend().target();
        let most = target.groups_at_once(workgroup);
        if !target.checked || most == [u32::MAX; 3] {
            return Ok(counts);
        }
        const MANY: u64 = 1 << 14;
        let (memory, offset) = self.counts.take(12, |size| self.device.scratch(size.max(MANY)))?;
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
        let (memory, offset) = self.staging.take(size, |size| self.device.staging(size))?;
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

    fn check_region(texture: &TextureDescriptor, region: &TextureRegion, size: u64) -> Result<()> {
        texture.check_region(region)?;
        let expected = texture.region_size(region);
        if size != expected {
            return Err(Error::Invalid(format!("{region:?} takes {expected} bytes, not {size}")));
        }
        Ok(())
    }

    /// Replaces a level of a texture: rows from the top, layer after layer,
    /// packed.
    pub fn write_texture(&mut self, texture: &Texture, level: u32, texels: &[u8]) -> Result<&mut Self> {
        self.write_texture_region(texture, texture.descriptor().level(level), texels)
    }

    /// Replaces a part of a level, packed in the same way.
    pub fn write_texture_region(
        &mut self,
        texture: &Texture,
        region: TextureRegion,
        texels: &[u8],
    ) -> Result<&mut Self> {
        self.check_device(&texture.device)?;
        Self::check_region(texture.descriptor(), &region, texels.len() as u64)?;
        let from = self.stage(texels)?;
        self.texture_from(from, texture, region)?;
        Ok(self)
    }

    pub fn copy_buffer_to_texture(&mut self, from: &Buffer<u8>, texture: &Texture, level: u32) -> Result<&mut Self> {
        self.copy_buffer_to_region(from, texture, texture.descriptor().level(level))
    }

    /// Copies packed texels to a part of a level.
    pub fn copy_buffer_to_region(
        &mut self,
        from: &Buffer<u8>,
        texture: &Texture,
        region: TextureRegion,
    ) -> Result<&mut Self> {
        self.check_device(&texture.device)?;
        self.check_device(&from.device)?;
        Self::check_region(texture.descriptor(), &region, from.size())?;
        Self::check_offset(from.offset, texture.descriptor().format)?;
        self.texture_from((from.memory.clone(), from.offset), texture, region)?;
        Ok(self)
    }

    fn check_offset(offset: u64, format: TextureFormat) -> Result<()> {
        if offset.is_multiple_of(format.size().max(4) as u64) {
            return Ok(());
        }
        Err(Error::Invalid("texels in a buffer start at a multiple of their size and of 4".to_owned()))
    }

    fn texture_from(
        &mut self,
        from: (Arc<dyn Allocation>, u64),
        texture: &Texture,
        region: TextureRegion,
    ) -> Result<()> {
        if let TextureStorage::Memory { texels, .. } = &texture.memory.storage {
            let (packed, inside) = Rows::of(texture.descriptor(), &region, from.1);
            return self.copy_rows((from.0, packed), (texels.clone(), inside), texture.descriptor(), region);
        }
        let size = texture.descriptor().region_size(&region);
        let memory = Resource::Memory { memory: from.0.clone(), range: Some((from.1, from.1 + size)) };
        let resources = [(memory, Access::Read), (Resource::Texture(texture.memory.clone()), Access::ReadWrite)];
        self.push(Command::CopyToTexture { from, texture: texture.memory.clone(), region }, &resources);
        Ok(())
    }

    pub fn copy_texture_to_buffer(&mut self, texture: &Texture, level: u32, to: &Buffer<u8>) -> Result<&mut Self> {
        self.copy_region_to_buffer(texture, texture.descriptor().level(level), to)
    }

    /// Copies a part of a level to a buffer, packed.
    pub fn copy_region_to_buffer(
        &mut self,
        texture: &Texture,
        region: TextureRegion,
        to: &Buffer<u8>,
    ) -> Result<&mut Self> {
        self.check_device(&texture.device)?;
        self.check_device(&to.device)?;
        Self::check_region(texture.descriptor(), &region, to.size())?;
        Self::check_offset(to.offset, texture.descriptor().format)?;
        let to = (to.memory.clone(), to.offset);
        if let TextureStorage::Memory { texels, .. } = &texture.memory.storage {
            let (packed, inside) = Rows::of(texture.descriptor(), &region, to.1);
            self.copy_rows((texels.clone(), inside), (to.0, packed), texture.descriptor(), region)?;
            return Ok(self);
        }
        let size = texture.descriptor().region_size(&region);
        let memory = Resource::Memory { memory: to.0.clone(), range: Some((to.1, to.1 + size)) };
        let resources = [(Resource::Texture(texture.memory.clone()), Access::Read), (memory, Access::ReadWrite)];
        self.push(Command::CopyFromTexture { texture: texture.memory.clone(), region, to }, &resources);
        Ok(self)
    }

    /// Copies texels between two places in memory.
    fn copy_rows(
        &mut self,
        from: (Arc<dyn Allocation>, Rows),
        to: (Arc<dyn Allocation>, Rows),
        texture: &TextureDescriptor,
        region: TextureRegion,
    ) -> Result<()> {
        let size = texture.region_size(&region);
        if from.1.span == size && to.1.span == size {
            self.copy_bytes((from.0, from.1.offset), (to.0, to.1.offset), size);
            return Ok(());
        }
        match texture.format.size() {
            1 => self.copy_elements::<u8>(from, to, region.size, 1),
            2 => self.copy_elements::<u16>(from, to, region.size, 1),
            size => self.copy_elements::<u32>(from, to, region.size, size / 4),
        }
    }

    /// Copies rows of texels that are `parts` elements each.
    fn copy_elements<T: Integer>(
        &mut self,
        from: (Arc<dyn Allocation>, Rows),
        to: (Arc<dyn Allocation>, Rows),
        [width, height, depth]: [u32; 3],
        parts: u32,
    ) -> Result<()> {
        let view = |(memory, rows): (Arc<dyn Allocation>, Rows)| {
            let (start, end) = (rows.offset as usize / size_of::<T>(), (rows.offset + rows.span) as usize);
            let buffer = Buffer::<T>::from_memory(&self.device, memory, end / size_of::<T>()).slice(start..);
            (buffer, Vector([rows.row, rows.image].map(|texels| texels * parts)))
        };
        let ((from, from_rows), (to, to_rows)) = (view(from), view(to));
        self.start(Self::rows(&from, from_rows, &to, to_rows), [width * parts, height, depth], Kind::Copy)?;
        Ok(())
    }

    /// `x` of the rows is how far they are from each other, `y` the same of
    /// layers.
    #[kernel]
    fn rows<T: Integer>(from: &[T], from_rows: UInt2, to: &mut [T], to_rows: UInt2) {
        let id = Global::id();
        to[id.z * to_rows.y + id.y * to_rows.x + id.x] = from[id.z * from_rows.y + id.y * from_rows.x + id.x];
    }

    /// Draws to textures: `draw` gets the pass and gives it what to draw.
    pub fn render(
        &mut self,
        targets: &Targets<'_>,
        draw: impl FnOnce(&mut Pass<'_>) -> Result<()>,
    ) -> Result<&mut Self> {
        if self.queue.kind != QueueKind::General {
            return Err(Error::Invalid("render passes need a general queue".to_owned()));
        }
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
            // Once it is over, nobody has to ask again. If it failed, those who
            // read what it should have written get to know.
            if let Some(upload) = last.take()
                && !upload.is_done().unwrap_or(true)
            {
                self.waits.push(upload.clone());
                *last = Some(upload);
            }
        }
        self.queue.submit(self.list, &self.waits)
    }

    /// Submits something that other queues have to see without being told.
    pub(crate) fn submit_upload(self) -> Result<()> {
        let (device, queue) = (self.device.clone(), self.queue.clone());
        // The turn keeps the order of uploads. The lock is only held to note this
        // one: other queues need it to submit anything.
        let turn = queue.turn();
        let fence = self.submit_in(&turn)?;
        *Lock::get(device.last_upload()) = Some(fence);
        Ok(())
    }

    /// Submits to the queue that the turn is for, which has to be the list's.
    pub(crate) fn submit_in(self, turn: &Turn<'_>) -> Result<Fence> {
        debug_assert!(std::ptr::eq(&*self.queue, turn.queue), "a turn of another queue");
        turn.submit(self.list, &self.waits)
    }
}
