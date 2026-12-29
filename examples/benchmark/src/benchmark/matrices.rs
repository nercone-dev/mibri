//! Products of matrices.

use super::Benchmark;
use mibri::Result;
use mibri::algorithm::MatMul;
use mibri::half::f16;

impl Benchmark {
    /// Products of large matrices, those with a vector, as language models need
    /// for each word, and those with a few columns.
    pub(super) fn matrices(&self) -> Result<()> {
        self.large_matrices()?;
        self.thin_matrices()
    }

    fn large_matrices(&self) -> Result<()> {
        const N: u32 = 2048;
        const LENGTH: usize = (N * N) as usize;
        let operations = 2.0 * (N as f64).powi(3) * 1e-9;
        let product = MatMul::new(N, N, N);
        let (a, b) = (self.device.buffer_from(&vec![0.5f32; LENGTH])?, self.device.buffer_from(&vec![0.5f32; LENGTH])?);
        let c = self.device.buffer::<f32>(LENGTH)?;
        self.measure("matrices, 2048 x 2048, f32", operations, "GFLOPS", |commands| {
            product.record(commands, &a, &b, &c)
        })?;
        if self.device.info().float16 {
            let halves = vec![f16::from_f32(0.5); LENGTH];
            let (a, b) = (self.device.buffer_from(&halves)?, self.device.buffer_from(&halves)?);
            self.measure("matrices, 2048 x 2048, f16", operations, "GFLOPS", |commands| {
                product.record(commands, &a, &b, &c)
            })?;
        }
        Ok(())
    }

    fn thin_matrices(&self) -> Result<()> {
        const N: u32 = 4096;
        const FEW: u32 = 16;
        let half = f16::from_f32(0.5);
        let matrix = self.device.buffer_from(&vec![half; (N * N) as usize])?;
        let vectors = self.device.buffer_from(&vec![half; (N * FEW) as usize])?;
        let results = self.device.buffer::<f32>((N * FEW) as usize)?;
        // With one vector, reading the matrix is what takes time.
        let read = ((N * N) as f64 * 2e-9, "GB/s");
        let computed = ((N * N) as f64 * FEW as f64 * 2e-9, "GFLOPS");
        for (name, columns, (amount, unit)) in
            [("matrix x vector, 4096, f16", 1, read), ("matrix x 16 columns, f16", FEW, computed)]
        {
            self.measure(name, amount, unit, |commands| {
                MatMul::new(N, N, columns).record(commands, &matrix, &vectors, &results)
            })?;
        }
        for (name, rows, is_turned, (amount, unit)) in [
            ("vector x matrix, 4096, f16", 1, false, read),
            ("16 rows x matrix, f16", FEW, false, computed),
            ("vector x transposed, f16", 1, true, read),
            ("16 rows x transposed, f16", FEW, true, computed),
        ] {
            self.measure(name, amount, unit, |commands| {
                MatMul::new(rows, N, N).transposed(false, is_turned).record(commands, &vectors, &matrix, &results)
            })?;
        }
        Ok(())
    }
}
