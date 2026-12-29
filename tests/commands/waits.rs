//! Threads that wait for work.

use super::*;

#[kernel]
fn collatz(numbers: &mut [u32]) {
    let i = Global::id().x;
    let mut n = numbers[i];
    let mut steps = 0u32;
    while n != 1 {
        if n % 2 == 0 {
            n /= 2;
        } else {
            n = 3 * n + 1;
        }
        steps += 1;
    }
    numbers[i] = steps;
}

/// Times below a millisecond are waited for, and the longest is no overflow.
#[test]
fn waiting_has_a_limit() {
    Devices::each(|device| {
        let numbers = device.buffer_from(&[27u32; 64]).unwrap();
        // The first run compiles the kernel.
        device.run(collatz(&numbers), 64).unwrap().wait_timeout(Duration::MAX).unwrap();
        let in_time = (0..100).any(|round| {
            // (111 steps, and 7 for processors that take long, as emulated ones.)
            numbers.write(&[if round < 50 { 27u32 } else { 3 }; 64]).unwrap();
            let fence = device.run(collatz(&numbers), 64).unwrap();
            let result = fence.wait_timeout(Duration::from_micros(900));
            fence.wait().unwrap();
            result.is_ok()
        });
        assert!(in_time, "no wait of 0.9 ms saw the end of a small kernel");
    });
}

/// The longest times are no shorter than others.
#[test]
fn waits_can_be_very_long() {
    Devices::each(|device| {
        let values = device.buffer::<u32>(1 << 20).unwrap();
        for seconds in [3600, 1 << 40, u64::MAX] {
            let mut commands = device.commands();
            commands.fill(&values, 7).unwrap().fill(&values, seconds as u32 | 1).unwrap();
            commands.submit().unwrap().wait_timeout(Duration::from_secs(seconds)).unwrap();
        }
    });
}

/// Waits when its thread ends, after what others keep for the thread is gone.
struct Late(Option<Fence>);

impl Drop for Late {
    fn drop(&mut self) {
        if let Some(fence) = self.0.take() {
            fence.wait().unwrap();
        }
    }
}

#[test]
fn threads_that_end_can_wait() {
    thread_local! {
        static LATE: std::cell::RefCell<Late> = const { std::cell::RefCell::new(Late(None)) };
    }
    Devices::each(|device| {
        for _ in 0..20 {
            let (x, y) = (device.buffer_from(&[1.0f32; 4096]).unwrap(), device.buffer_from(&[2.0f32; 4096]).unwrap());
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    LATE.with(|late| late.borrow_mut().0 = None);
                    device.run(axpy(1.0, &x, &y), 1).unwrap().wait().unwrap();
                    let fence = device.run(axpy(1.0, &x, &y), 4096).unwrap();
                    LATE.with(|late| late.borrow_mut().0 = Some(fence));
                });
            });
            assert_eq!(y.read().unwrap()[4095], 3.0);
        }
    });
}

/// A program may let its threads take subnormal numbers for zero.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "x86", target_feature = "sse")))]
#[test]
fn the_processor_computes_the_same_whoever_waits() {
    Devices::each_processor(|device| {
        let smallest = f32::from_bits(1);
        for _ in 0..50 {
            let x = device.buffer_from(&[smallest; 256]).unwrap();
            let y = device.buffer_from(&[0.0f32; 256]).unwrap();
            let fence = device.run(axpy(1.0, &x, &y), 256).unwrap();
            // SAFETY: the thread computes nothing until the mode is back.
            #[cfg(target_arch = "aarch64")]
            unsafe {
                let mode: u64;
                std::arch::asm!("mrs {}, fpcr", out(reg) mode);
                std::arch::asm!("msr fpcr, {}", in(reg) mode | (1 << 24));
                let result = fence.wait();
                std::arch::asm!("msr fpcr, {}", in(reg) mode);
                result.unwrap();
            }
            // SAFETY: as above.
            #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
            unsafe {
                let (mode, flushing) = (0x1f80u32, 0x9fc0u32);
                std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const flushing);
                let result = fence.wait();
                std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const mode);
                result.unwrap();
            }
            assert!(y.read().unwrap().iter().all(|value| value.to_bits() == 1));
        }
    });
}
