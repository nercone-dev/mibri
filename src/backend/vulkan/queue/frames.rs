//! The images of windows in a submission.
//!
//! They come from the window in no layout, and go back to it after any submission, as nobody knows which one is the
//! last. So the first submission takes them over, and each leaves them ready to be shown: with submissions of their own
//! for that, a picture took three.

use crate::backend::vulkan::context::Context;
use crate::backend::vulkan::encoder::{ImageUse, Transition};
use crate::backend::vulkan::texture::VulkanTexture;
use crate::backend::vulkan::timeline::{FrameUse, Timeline};
use crate::error::Result;
use crate::system::Lock;
use ash::vk;
use std::sync::{Arc, MutexGuard, PoisonError, RwLockReadGuard};

/// The images of windows that a submission uses, each of them once.
#[derive(Clone, Copy)]
pub enum Frames<'a> {
    /// Those that a program draws to or reads. If one was shown or replaced, the submission is
    /// refused.
    Open(&'a [&'a VulkanTexture]),
    /// One that nobody else gets any more, but whose image is still there: it is about to be shown.
    #[cfg_attr(not(feature = "surface"), allow(dead_code))]
    Closed(&'a VulkanTexture),
}

/// The same images while they are submitted. One submission at a time changes their layout, after all
/// others that did.
pub struct LockedFrames<'a> {
    frames: Vec<(&'a VulkanTexture, MutexGuard<'a, Vec<FrameUse>>)>,
    /// Keeps the images there. (Given up after the locks of the frames.)
    _images: RwLockReadGuard<'a, ()>,
}

impl<'a> LockedFrames<'a> {
    pub fn new(context: &'a Context, frames: Frames<'a>) -> Result<Self> {
        let images = context.images.read().unwrap_or_else(PoisonError::into_inner);
        let mut frames = match frames {
            Frames::Open(frames) => {
                // Their images may be destroyed already.
                frames.iter().try_for_each(|frame| frame.check())?;
                frames.to_vec()
            }
            Frames::Closed(frame) => vec![frame],
        };
        // In one order for all, so that nobody waits for a lock of somebody who waits for theirs.
        frames.sort_by_key(|frame| std::ptr::from_ref::<VulkanTexture>(frame).addr());
        let frames = frames.into_iter().map(|frame| (frame, Lock::get(&frame.uses)));
        Ok(Self { frames: frames.collect(), _images: images })
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// The submissions that used them so far.
    pub fn uses(&self) -> impl Iterator<Item = &FrameUse> {
        self.frames.iter().flat_map(|(_, uses)| uses.iter())
    }

    /// The changes that take the images over from the window.
    pub fn arrivals(&self) -> impl Iterator<Item = Transition<'a>> {
        self.frames.iter().map(|(frame, uses)| {
            // (Whoever used them before left them ready to be shown.)
            let from = if uses.is_empty() { ImageUse::any(vk::ImageLayout::UNDEFINED) } else { ImageUse::SHOWN };
            Transition { texture: frame, range: frame.range(), from, to: ImageUse::between(frame) }
        })
    }

    /// The changes that leave the images ready to be shown.
    pub fn departures(&self) -> impl Iterator<Item = Transition<'a>> {
        self.frames.iter().map(|(frame, _)| Transition::start(frame, frame.range(), ImageUse::SHOWN))
    }

    /// Notes that a submission uses them.
    pub fn note(&mut self, timeline: &Arc<Timeline>, submission: u64) {
        for (_, uses) in &mut self.frames {
            // (The last one of a queue is over after all others.)
            match uses.iter_mut().find(|usage| Arc::ptr_eq(&usage.timeline, timeline)) {
                Some(usage) => usage.submission = submission,
                None => uses.push(FrameUse { timeline: timeline.clone(), submission }),
            }
        }
    }
}
