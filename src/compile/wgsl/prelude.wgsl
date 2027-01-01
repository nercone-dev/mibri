// The same number, of which the compiler knows nothing: what it is combined with is
// zero in every run.
fn hidden(a: u32) -> u32 {
    return a ^ arguments[1][3];
}

// Divisors that leave the result open are replaced before the division: the compiler of
// Apple takes a choice after it away, where it can see through it. And it divides a
// number that it knows to be 2^32 - 128 or more wrongly.
fn word_div(a: u32, b: u32) -> u32 {
    return select(hidden(a), 0u, b == 0u) / select(b, 1u, b == 0u);
}

fn word_rem(a: u32, b: u32) -> u32 {
    return hidden(a) % select(b, 1u, b == 0u);
}

// The quotient by one is the dividend: zero for a divisor of zero, and the negative for
// one of -1. Anything has the remainder zero by one.
fn word_div_s(a: i32, b: i32) -> i32 {
    return select(select(a, 0i - a, b == -1i), 0i, b == 0i) / select(b, 1i, b == 0i || b == -1i);
}

fn word_rem_s(a: i32, b: i32) -> i32 {
    return a % select(b, 1i, b == 0i || b == -1i);
}

// It counts the bits of a number that it made of a smaller one in the bits of the
// smaller one.
fn word_ones(a: u32) -> u32 {
    return countOneBits(hidden(a));
}

fn word_leading(a: u32) -> u32 {
    return countLeadingZeros(hidden(a));
}

fn word_trailing(a: u32) -> u32 {
    return countTrailingZeros(hidden(a));
}

// Floats come as their bits and leave as such: WGSL lets a compiler take it for granted
// that no float is a NaN or infinite, and it does so for each that a function takes.
// Bits are hidden where they are looked at: a comparison of the bits of a float with those
// of infinity is known to compilers as the question for a NaN, and answered with no.
fn float_is_nan(a: u32) -> bool {
    return (hidden(a) & 2147483647u) > 2139095040u;
}

// The place of a number in the order of floats. Zeros of both signs have one.
fn float_order(a: u32) -> i32 {
    let bits = bitcast<i32>(hidden(a));
    return select(bits, -2147483647 - 1 - bits, bits < 0);
}

fn float_eq(a: u32, b: u32) -> bool {
    return float_order(a) == float_order(b) && !float_is_nan(a) && !float_is_nan(b);
}

fn float_lt(a: u32, b: u32) -> bool {
    return float_order(a) < float_order(b) && !float_is_nan(a) && !float_is_nan(b);
}

fn float_le(a: u32, b: u32) -> bool {
    return float_order(a) <= float_order(b) && !float_is_nan(a) && !float_is_nan(b);
}

fn float_min(a: u32, b: u32) -> u32 {
    return select(a, b, float_lt(b, a) || float_is_nan(a));
}

fn float_max(a: u32, b: u32) -> u32 {
    return select(a, b, float_lt(a, b) || float_is_nan(a));
}

// A rounded number with the sign of what it was made of, also where it is zero.
fn float_signed(rounded: u32, a: u32) -> u32 {
    return (rounded & 2147483647u) | (a & 2147483648u);
}
