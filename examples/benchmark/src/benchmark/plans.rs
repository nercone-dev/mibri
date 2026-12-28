//! Recording and replay.

use super::Benchmark;
use super::basics::axpy;
use mibri::{Commands, Result};
use std::time::Instant;

impl Benchmark {
    /// Two dependent dispatches per slice and no dependencies between slices.
    /// Measure the end-to-end cost of recording each time versus replaying.
    pub(super) fn plans(&self) -> Result<()> {
        const CHAINS: usize = 512;
        const LANES: usize = 64;
        let x = self.device.buffer_from(&[1.0f32; LANES])?;
        let y = self.device.buffer_from(&vec![0.0f32; LANES * CHAINS])?;
        let record = || -> Result<Commands> {
            let mut commands = self.device.commands();
            for i in 0..CHAINS {
                let slice = y.slice(i * LANES..(i + 1) * LANES);
                for _ in 0..2 {
                    commands.dispatch(axpy(0.5, &x, &slice), LANES as u32)?;
                }
            }
            Ok(commands)
        };
        if self.is_rehearsal {
            // Only one specialization is needed for either path.
            self.device.run(axpy(0.5, &x, &y), LANES as u32)?;
            return Ok(());
        }
        record()?.submit()?.wait()?;
        let start = Instant::now();
        let plan = record()?.finish();
        let setup = start.elapsed();
        plan.submit()?.wait()?;

        const RUNS: usize = 11;
        let times = Self::alternate::<2, RUNS>(0, |mode| {
            let fence = if mode == 0 { record()?.submit()? } else { plan.submit()? };
            fence.wait()
        })?;
        assert!(y.read()?.iter().all(|value| *value == (2 + 2 * RUNS) as f32));
        println!(
            "  {CHAINS} chains of two dispatches, {} batches, {:.3} ms to record and schedule",
            plan.batches(),
            setup.as_secs_f64() * 1e3
        );
        for (name, samples) in ["record and run", "replay"].into_iter().zip(times) {
            Self::report(name, (2 * CHAINS) as f64 * 1e-6, "M/s   ", samples[RUNS / 2] * 1e-3);
        }
        Ok(())
    }
}
