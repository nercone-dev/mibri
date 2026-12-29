//! Which submissions failed.

use crate::error::{Error, Result};

/// Which submissions of a queue failed, and why. They are never forgotten, as
/// somebody may still have the fence. Those that follow each other with the same
/// error, as after a device is lost, take the room of one.
#[derive(Default)]
pub(crate) struct Failures(Vec<(std::ops::RangeInclusive<u64>, Error)>);

impl Failures {
    /// Notes a failure, after those of earlier submissions.
    pub fn add(&mut self, submission: u64, error: Error) {
        match self.0.last_mut() {
            Some((range, known)) if range.end() + 1 == submission && *known == error => {
                *range = *range.start()..=submission;
            }
            _ => self.0.push((submission..=submission, error)),
        }
    }

    /// The error of a submission, if it failed.
    pub fn check(&self, submission: u64) -> Result<()> {
        let index = self.0.partition_point(|(range, _)| *range.end() < submission);
        match self.0.get(index) {
            Some((range, error)) if range.contains(&submission) => Err(error.clone()),
            _ => Ok(()),
        }
    }
}
