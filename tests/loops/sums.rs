//! Loops that carry something from round to round: engines may do several rounds, or the loops of
//! several invocations, at once, and the results must not show it.

use super::*;

/// Numbers whose sums and products are exact in every order.
fn small_numbers(count: u32) -> Vec<f32> {
    (0..count).map(|i| (i * 37 % 101) as f32 - 50.0).collect()
}

#[kernel(workgroup = 1)]
fn ordered_sum(from: &[f32], to: &mut [f32], width: u32) {
    let row = Group::id().x;
    let mut sum = 0.0f32;
    for i in 0..width {
        sum += from[row * width + i];
    }
    to[row] = sum;
}

/// Sums whose numbers differ so much that each order gives another result.
#[test]
fn sums_of_floats_keep_their_order() {
    Devices::each(|device| {
        for rows in LENGTHS {
            for width in [1u32, 7, 16, 33] {
                let from: Vec<f32> =
                    (0..rows * width).map(|i| f32::powi(-3.7, (i * 7 % 23) as i32 - 6) + i as f32).collect();
                let to = Walled::new(device, &vec![0.0f32; rows as usize]);
                device
                    .run(ordered_sum(&Walled::new(device, &from), &to, width), Dispatch::Groups([rows, 1, 1]))
                    .unwrap();
                let expected: Vec<_> =
                    from.chunks(width as usize).map(|row| row.iter().fold(0.0f32, |sum, x| sum + x)).collect();
                assert_eq!(to.read(), expected, "{rows} rows of {width}");
            }
        }
    });
}

/// Everything that may come in any order, with other work beside it.
#[kernel(workgroup = 1)]
fn free_sums(a: &[f32], b: &[f32], to: &mut [f32], scaled: &mut [f32], width: u32) {
    let row = Global::id().x * width;
    let (mut sum, mut dot, mut rest) = (1.0f32, 0.0f32, 5.0f32);
    let (mut least, mut most) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut product = 1.0f32;
    Language::any_order(|| {
        for i in 0..width {
            sum += a[row + i];
        }
        for i in 0..width {
            let x = a[row + i];
            dot += x * b[i];
            rest -= x;
        }
        for i in 0..width {
            least = least.min(a[row + i]);
            most = most.max(a[row + i]);
        }
        for i in 0..width {
            product *= if a[row + i] > 0.0 { 2.0 } else { 0.5 };
        }
        // Several in a round, and results that others can see on the way.
        for i in 0..width {
            let x = a[row + i] * 2.0;
            sum += x;
            sum += 1.0;
            scaled[row + i] = x;
        }
    });
    let to_row = Global::id().x * 6;
    to[to_row] = sum;
    to[to_row + 1] = dot;
    to[to_row + 2] = rest;
    to[to_row + 3] = least;
    to[to_row + 4] = most;
    to[to_row + 5] = product;
}

#[test]
fn sums_in_any_order_have_all_numbers_once() {
    Devices::each(|device| {
        for rows in [1u32, 5, 8, 19] {
            for width in LENGTHS.into_iter().filter(|width| *width <= 100) {
                let a = small_numbers(rows * width);
                let b: Vec<f32> = small_numbers(width).into_iter().map(|x| x * 0.5).collect();
                let to = Walled::new(device, &vec![0.0f32; 6 * rows as usize]);
                let scaled = Walled::new(device, &vec![0.0f32; a.len()]);
                let kernel = free_sums(&Walled::new(device, &a), &Walled::new(device, &b), &to, &scaled, width);
                device.run(kernel, rows).unwrap();
                let expected = a.chunks(width as usize).flat_map(|row| {
                    let sum: f32 = row.iter().sum();
                    let above = row.iter().filter(|x| **x > 0.0).count() as i32;
                    [
                        1.0 + 3.0 * sum + width as f32,
                        row.iter().zip(&b).map(|(a, b)| a * b).sum(),
                        5.0 - sum,
                        row.iter().copied().fold(f32::INFINITY, f32::min),
                        row.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                        f32::powi(2.0, 2 * above - width as i32),
                    ]
                });
                assert_eq!(to.read(), expected.collect::<Vec<_>>(), "{rows} rows of {width}");
                assert_eq!(scaled.read(), a.iter().map(|x| x * 2.0).collect::<Vec<_>>(), "{rows} rows of {width}");
            }
        }
    });
}

/// A NaN loses, wherever it is, and without any number there is nothing else.
#[test]
fn extremes_in_any_order_ignore_nan() {
    Devices::each(|device| {
        for width in [1u32, 16, 40, 65] {
            for place in [0, width / 2, width - 1] {
                let mut row = small_numbers(width);
                row[place as usize] = f32::NAN;
                let all = [row.clone(), vec![f32::NAN; width as usize]].concat();
                let ones = Walled::new(device, &vec![1.0f32; width as usize]);
                let to = Walled::new(device, &[0.0f32; 12]);
                let scaled = Walled::new(device, &vec![0.0f32; all.len()]);
                device.run(free_sums(&Walled::new(device, &all), &ones, &to, &scaled, width), 2).unwrap();
                let numbers = || row.iter().copied().filter(|x| !x.is_nan());
                let to = to.read();
                assert!(to[0].is_nan() && to[1].is_nan() && to[2].is_nan(), "{width} {place}");
                assert_eq!(to[3], numbers().fold(f32::INFINITY, f32::min), "{width} {place}");
                assert_eq!(to[4], numbers().fold(f32::NEG_INFINITY, f32::max), "{width} {place}");
                assert_eq!(to[9..11], [f32::INFINITY, f32::NEG_INFINITY], "{width} {place}");
            }
        }
    });
}

/// Reads and writes the same memory, a few elements apart: rounds must see what others wrote.
#[kernel(workgroup = 1)]
fn echo(from: &[f32], to: &mut [f32], sums: &mut [f32], width: u32) {
    let row = Global::id().x * width;
    let mut sum = 0.0f32;
    Language::any_order(|| {
        for i in 0..width {
            let x = from[row + i] + 1.0;
            to[row + i] = x;
            sum += x;
        }
    });
    sums[Global::id().x] = sum;
}

#[test]
fn sums_in_any_order_see_what_the_loop_wrote() {
    Devices::each_processor(|device| {
        for distance in [1usize, 3, 8, 16, 50] {
            let width = 120usize;
            let memory = device.buffer_from(&vec![2.0f32; width + distance]).unwrap();
            let sums = Walled::new(device, &[0.0f32]);
            let kernel = echo(&memory.slice(..width), &memory.slice(distance..), &sums, width as u32);
            device.run(kernel, 1).unwrap();
            let mut expected = vec![2.0f32; width + distance];
            let mut sum = 0.0;
            for i in 0..width {
                expected[i + distance] = expected[i] + 1.0;
                sum += expected[i + distance];
            }
            assert_eq!((memory.read().unwrap(), sums.read()), (expected, vec![sum]), "{distance}");
        }
    });
}

/// Long chains through floats, integers and memory, for which an invocation in each lane is best, and
/// a different number of rounds for each.
#[kernel(workgroup = 1)]
fn chains(table: &[u32], to: &mut [u32], squares: &mut [f32], height: u32) {
    let id = Global::id();
    let place = id.y * Global::size().x + id.x;
    let (mut hash, mut at) = (place + 1, place);
    let (mut x, mut rounds) = (0.5f32, 0u32);
    for i in 0..place % 13 + 3 {
        hash = (hash ^ table[(place + i) % table.len()]) * 0x85eb_ca77;
        hash = hash << 13 | hash >> 19;
        at = table[at % table.len()] >> 3;
        x = x * x + 0.25;
    }
    while at > 5 && rounds < height {
        at /= 3;
        rounds += 1;
        if at % 7 == 6 {
            break;
        }
    }
    to[place] = hash ^ at ^ rounds << 8;
    squares[place] = x;
}

#[test]
fn every_invocation_gets_its_own_chain() {
    let table = Host::numbers(97);
    Devices::each(|device| {
        let buffer = Walled::new(device, &table);
        let grids = LENGTHS.into_iter().map(|width| [width, 1]).chain([[3, 5], [8, 4], [17, 3], [16, 16]]);
        for [width, height] in grids {
            let count = (width * height) as usize;
            let (to, squares) = (Walled::new(device, &vec![0u32; count]), Walled::new(device, &vec![0.0f32; count]));
            device.run(chains(&buffer, &to, &squares, 9), [width, height]).unwrap();
            let expected = (0..count as u32).map(|place| {
                let (mut hash, mut at, mut x, mut rounds) = (place + 1, place, 0.5f32, 0u32);
                for i in 0..place % 13 + 3 {
                    hash = (hash ^ table[(place + i) as usize % table.len()]).wrapping_mul(0x85eb_ca77).rotate_left(13);
                    at = table[at as usize % table.len()] >> 3;
                    x = x * x + 0.25;
                }
                while at > 5 && rounds < 9 {
                    at /= 3;
                    rounds += 1;
                    if at % 7 == 6 {
                        break;
                    }
                }
                (hash ^ at ^ rounds << 8, x)
            });
            let (hashes, floats): (Vec<_>, Vec<_>) = expected.unzip();
            assert_eq!(to.read(), hashes, "{width} {height}");
            let differ = squares.read().iter().zip(&floats).any(|(a, b)| (a - b).abs() > 1e-6);
            assert!(!differ, "{width} {height}");
        }
    });
}

/// Divides by numbers that are only known when the kernel runs, but stay the same meanwhile.
#[kernel]
fn divide(numbers: &[u32], to: &mut [UInt2], in_loop: &mut [u32], by: u32) {
    let i = Global::id().x;
    let n = numbers[i];
    to[i] = uint2(n / by, n % by);
    let mut sum = 0u32;
    for j in 0..5u32 {
        // One that changes from invocation to invocation, too.
        sum = sum * 31 + (n - j) / (by ^ i) + (n + j) % (by + i);
    }
    in_loop[i] = sum;
}

#[test]
fn divisions_by_numbers_that_stay_the_same() {
    let edges = [0u32, 1, 2, 3, 5, 6, 7, 10, 25, 641, 1920, 65535, 65536, 0x7fff_ffff, 0x8000_0000, 0x8000_0001];
    let edges: Vec<u32> = edges.into_iter().chain([u32::MAX / 3, u32::MAX - 1, u32::MAX]).collect();
    let mut numbers: Vec<u32> = edges.iter().flat_map(|n| [n.wrapping_sub(1), *n, n.wrapping_add(1)]).collect();
    numbers.extend(Host::numbers(100));
    Devices::each(|device| {
        let from = Walled::new(device, &numbers);
        for by in edges.iter().copied().chain([12_345, 0xc000_0000, 0xffff_fff1]) {
            // (Multiples, and what is right before them, show an inverse that is too large or too small.)
            let to = Walled::new(device, &vec![UInt2::default(); numbers.len()]);
            let in_loop = Walled::new(device, &vec![0u32; numbers.len()]);
            device.run(divide(&from, &to, &in_loop, by), numbers.len() as u32).unwrap();
            let quotient = |a: u32, b: u32| a.checked_div(b).unwrap_or(0);
            let rest = |a: u32, b: u32| a.checked_rem(b).unwrap_or(0);
            let expected: Vec<_> = numbers.iter().map(|n| UInt2::new(quotient(*n, by), rest(*n, by))).collect();
            assert_eq!(to.read(), expected, "by {by}");
            let expected = (0u32..).zip(&numbers).map(|(i, n)| {
                (0..5u32).fold(0u32, |sum, j| {
                    let quotient = quotient(n.wrapping_sub(j), by ^ i);
                    sum.wrapping_mul(31)
                        .wrapping_add(quotient)
                        .wrapping_add(rest(n.wrapping_add(j), by.wrapping_add(i)))
                })
            });
            assert_eq!(in_loop.read(), expected.collect::<Vec<_>>(), "by {by}");
        }
        for by in [3u32, 7, 641, 1920, 0x8000_0001] {
            let near: Vec<u32> = (0..150u32)
                .flat_map(|i| {
                    let whole = (u32::MAX / by).wrapping_sub(i * 7919 % (u32::MAX / by)) * by;
                    [whole.wrapping_sub(1), whole]
                })
                .collect();
            let to = Walled::new(device, &vec![UInt2::default(); near.len()]);
            let in_loop = Walled::new(device, &vec![0u32; near.len()]);
            device.run(divide(&Walled::new(device, &near), &to, &in_loop, by), near.len() as u32).unwrap();
            let expected: Vec<_> = near.iter().map(|n| UInt2::new(n / by, n % by)).collect();
            assert_eq!(to.read(), expected, "by {by}");
        }
    });
}
