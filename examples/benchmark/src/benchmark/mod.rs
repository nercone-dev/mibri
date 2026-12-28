//! What is measured. The build script goes through it, too, to find the kernels.

mod basics;
mod many;
mod matrices;
mod plans;
mod triangles;
mod video;
mod workloads;

use mibri::{Commands, Device, Result};
use std::time::Instant;

pub struct Benchmark {
    pub device: Device,
    /// Whether nothing is measured, and everything done once.
    pub is_rehearsal: bool,
}

impl Benchmark {
    /// What can be asked for by name, in the order of a full run.
    const PARTS: [(&str, fn(&Self) -> Result<()>); 7] = [
        ("basics", Self::basics),
        ("workloads", Self::workloads),
        ("video", Self::video),
        ("matrices", Self::matrices),
        ("many", Self::many),
        ("plans", Self::plans),
        ("triangles", Self::triangles),
    ];
    /// How often alternatives are measured for their latency, and how often they run before.
    const ROUNDS: usize = 101;
    const WARMING: usize = 10;

    /// Measures the parts that the arguments of the program name, or all.
    pub fn run(&self) -> Result<()> {
        let is_any = Self::PARTS.iter().any(|(name, _)| Self::is_asked(name));
        let parts = Self::PARTS.iter().filter(|(name, _)| !is_any || Self::is_asked(name));
        parts.into_iter().try_for_each(|(_, part)| part(self))
    }

    /// Whether the program was given this argument.
    pub fn is_asked(what: &str) -> bool {
        std::env::args().skip(1).any(|argument| argument == what)
    }

    /// Seconds a list of commands takes: the best of the runs in a third of a
    /// second, as devices need some work before they are at full speed. The
    /// first run compiles the kernels.
    fn time(&self, record: impl Fn(&mut Commands) -> Result<()>) -> Result<f64> {
        let mut best = f64::INFINITY;
        if self.is_rehearsal {
            let mut commands = self.device.commands();
            record(&mut commands)?;
            commands.submit()?;
            return Ok(best);
        }
        let (first, mut runs) = (Instant::now(), 0);
        while runs < 4 || first.elapsed().as_secs_f64() < 0.3 {
            runs += 1;
            let mut commands = self.device.commands();
            record(&mut commands)?;
            let start = Instant::now();
            commands.submit()?.wait()?;
            best = best.min(start.elapsed().as_secs_f64());
        }
        Ok(best)
    }

    /// Milliseconds of `RUNS` runs of each of `N` alternatives, sorted. They take turns, so that a
    /// change of clock or temperature does not favour one of them. The first `warming` are not
    /// counted.
    fn alternate<const N: usize, const RUNS: usize>(
        warming: usize,
        mut run: impl FnMut(usize) -> Result<()>,
    ) -> Result<[[f64; RUNS]; N]> {
        let mut times = [[0.0; RUNS]; N];
        for round in 0..warming + RUNS {
            for turn in 0..N {
                let alternative = (round + turn) % N;
                let start = Instant::now();
                run(alternative)?;
                if let Some(counted) = round.checked_sub(warming) {
                    times[alternative][counted] = start.elapsed().as_secs_f64() * 1e3;
                }
            }
        }
        times.iter_mut().for_each(|times| times.sort_by(f64::total_cmp));
        Ok(times)
    }

    /// Compares how long alternatives take from being submitted to their end.
    fn latency<const N: usize>(&self, cases: [(&str, Commands); N]) -> Result<()> {
        if self.is_rehearsal {
            return cases.into_iter().try_for_each(|(_, commands)| commands.submit().map(|_| ()));
        }
        let plans = cases.map(|(name, commands)| (name, commands.finish()));
        let times = Self::alternate::<N, { Self::ROUNDS }>(Self::WARMING, |i| plans[i].1.submit()?.wait())?;
        for ((name, _), times) in plans.iter().zip(&times) {
            Self::report_latency(name, times);
        }
        Ok(())
    }

    fn report(name: &str, amount: f64, unit: &str, seconds: f64) {
        if seconds == f64::INFINITY {
            return;
        }
        println!("  {name:<28} {:>10.1} {unit}  ({:.3} ms)", amount / seconds, seconds * 1e3);
    }

    fn report_latency(name: &str, times: &[f64; Self::ROUNDS]) {
        let (median, late) = (times[Self::ROUNDS / 2], times[Self::ROUNDS * 95 / 100]);
        println!("  {name:<31} median {median:.3} ms, p95 {late:.3} ms");
    }
}
