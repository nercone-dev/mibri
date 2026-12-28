//! Products of matrices.

use super::Benchmark;
use mibri::Result;
use mibri::algorithm::MatMul;
use mibri::half::f16;

impl Benchmark {
    /// Products of large matrices, those with a vector, as language models need
    /// for each word, and those with a few columns.
    pub(super) fn matrices(&self) -> Result<()> {
        let n = 2048u32;
        let [x, y, z] = [(); 3].map(|()| self.device.buffer_from(&vec![0.5f32; (n * n) as usize]));
        let (x, y, z) = (x?, y?, z?);
        let operations = 2.0 * (n as f64).powi(3) * 1e-9;
        let seconds = self.time(|commands| MatMul::new(n, n, n).record(commands, &x, &y, &z))?;
        Self::report("matrices, 2048 x 2048, f32", operations, "GFLOPS", seconds);
        if self.device.info().float16 {
            let halves = vec![f16::from_f32(0.5); (n * n) as usize];
            let (x, y) = (self.device.buffer_from(&halves)?, self.device.buffer_from(&halves)?);
            let seconds = self.time(|commands| MatMul::new(n, n, n).record(commands, &x, &y, &z))?;
            Self::report("matrices, 2048 x 2048, f16", operations, "GFLOPS", seconds);
        }

        let n = 4096u32;
        let matrix = self.device.buffer_from(&vec![f16::from_f32(0.5); (n * n) as usize])?;
        let vector = self.device.buffer_from(&vec![f16::from_f32(0.5); (n * 16) as usize])?;
        let result = self.device.buffer::<f32>((n * 16) as usize)?;
        let bytes = (n * n) as f64 * 2e-9;
        let seconds = self.time(|commands| MatMul::new(n, n, 1).record(commands, &matrix, &vector, &result))?;
        Self::report("matrix x vector, 4096, f16", bytes, "GB/s  ", seconds);
        let seconds = self.time(|commands| MatMul::new(1, n, n).record(commands, &vector, &matrix, &result))?;
        Self::report("vector x matrix, 4096, f16", bytes, "GB/s  ", seconds);
        let operations = (n * n) as f64 * 16.0 * 2e-9;
        let seconds = self.time(|commands| MatMul::new(n, n, 16).record(commands, &matrix, &vector, &result))?;
        Self::report("matrix x 16 columns, f16", operations, "GFLOPS", seconds);
        let seconds = self.time(|commands| MatMul::new(16, n, n).record(commands, &vector, &matrix, &result))?;
        Self::report("16 rows x matrix, f16", operations, "GFLOPS", seconds);
        let turned = MatMul::new(1, n, n).transposed(false, true);
        let seconds = self.time(|commands| turned.record(commands, &vector, &matrix, &result))?;
        Self::report("vector x transposed, f16", bytes, "GB/s  ", seconds);
        let turned = MatMul::new(16, n, n).transposed(false, true);
        let seconds = self.time(|commands| turned.record(commands, &vector, &matrix, &result))?;
        Self::report("16 rows x transposed, f16", operations, "GFLOPS", seconds);
        Ok(())
    }
}
