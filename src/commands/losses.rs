//! What failed work should have written.

use super::hazards::{Owner, Place, Usage};
use crate::backend::{Allocation, Command, TextureObject};
use crate::error::Error;
use std::collections::HashMap;
use std::sync::{Arc, Weak};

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

/// What failed work should have written, and why it did not, by the resource it
/// belongs to. Whoever reads that gets the error; nobody else's reading takes it
/// away.
#[derive(Default)]
pub(super) struct Losses(HashMap<usize, Vec<Loss>>);

struct Loss {
    shadow: Arc<Shadow>,
    start: u64,
    end: u64,
    error: Error,
}

impl Losses {
    fn find(&self, place: &Place<'_>) -> Option<&Error> {
        let meets = |loss: &&Loss| loss.start < place.end && place.start < loss.end;
        self.0.get(&place.id)?.iter().find(meets).map(|loss| &loss.error)
    }

    /// Forgets a place, as all of it was written anew. What lies around it
    /// stays lost.
    pub(super) fn heal(&mut self, place: &Place<'_>) {
        if self.find(place).is_none() {
            return;
        }
        let Some(losses) = self.0.get_mut(&place.id) else { return };
        for loss in std::mem::take(losses) {
            for (start, end) in [(loss.start, loss.end.min(place.start)), (loss.start.max(place.end), loss.end)] {
                if start < end {
                    losses.push(Loss { shadow: loss.shadow.clone(), error: loss.error.clone(), start, end });
                }
            }
        }
        if losses.is_empty() {
            self.0.remove(&place.id);
        }
    }

    fn add(&mut self, place: &Place<'_>, error: Error) {
        self.heal(place);
        let shadow = Arc::new(match place.owner {
            Owner::Memory(memory) => Shadow::Memory(Arc::downgrade(memory)),
            Owner::Texture(texture) => Shadow::Texture(Arc::downgrade(texture)),
        });
        self.0.entry(place.id).or_default().push(Loss { shadow, start: place.start, end: place.end, error });
    }

    /// Gives the error of a place to someone who reads it, once: whoever goes on
    /// after that knows.
    pub(super) fn take(&mut self, place: &Place<'_>) -> Option<Error> {
        let error = self.find(place).cloned()?;
        self.heal(place);
        Some(error)
    }

    /// Takes the end of some work into account. Copies of what is lost are
    /// lost, too. What a kernel makes of it is up to the kernel.
    pub(super) fn settle(&mut self, commands: &[Command], failure: Option<&Error>) {
        if failure.is_none() && self.0.is_empty() {
            return;
        }
        // (An address is not used again while there is a loss with it.)
        self.0.retain(|_, losses| losses.iter().any(|loss| loss.shadow.exists()));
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
