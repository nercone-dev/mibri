// Integers of 64 bits, which WGSL lacks, as two words: the low one first.
//
// Each function has one `return`, at its end: where a large kernel used one that returned
// early, the compiler of Apple took the way of another case (Firefox 162, macOS 27.2).

fn long_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let low = a.x + b.x;
    return vec2<u32>(low, a.y + b.y + u32(low < a.x));
}

fn long_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - u32(a.x < b.x));
}

fn long_neg(a: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(0u - a.x, ~a.y + u32(a.x == 0u));
}

fn long_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let a0 = a.x & 65535u;
    let a1 = a.x >> 16u;
    let b0 = b.x & 65535u;
    let b1 = b.x >> 16u;
    let middle = a1 * b0 + ((a0 * b0) >> 16u);
    let other = a0 * b1 + (middle & 65535u);
    return vec2<u32>(a.x * b.x, a1 * b1 + (middle >> 16u) + (other >> 16u) + a.x * b.y + a.y * b.x);
}

fn long_eq(a: vec2<u32>, b: vec2<u32>) -> bool {
    return ((a.x ^ b.x) | (a.y ^ b.y)) == 0u;
}

fn long_lt_u(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

fn long_lt_s(a: vec2<u32>, b: vec2<u32>) -> bool {
    return bitcast<i32>(a.y) < bitcast<i32>(b.y) || (a.y == b.y && a.x < b.x);
}

// The distance counts modulo 64. (A word is shifted by 32 in two steps.)
fn long_shl(a: vec2<u32>, by: u32) -> vec2<u32> {
    let n = by & 31u;
    let carried = (a.x >> 1u) >> (31u - n);
    return select(vec2<u32>(a.x << n, (a.y << n) | carried), vec2<u32>(0u, a.x << n), (by & 32u) != 0u);
}

fn long_shr_u(a: vec2<u32>, by: u32) -> vec2<u32> {
    let n = by & 31u;
    let carried = (a.y << 1u) << (31u - n);
    return select(vec2<u32>((a.x >> n) | carried, a.y >> n), vec2<u32>(a.y >> n, 0u), (by & 32u) != 0u);
}

fn long_shr_s(a: vec2<u32>, by: u32) -> vec2<u32> {
    let n = by & 31u;
    let carried = (a.y << 1u) << (31u - n);
    let high = bitcast<u32>(bitcast<i32>(a.y) >> n);
    let sign = bitcast<u32>(bitcast<i32>(a.y) >> 31u);
    return select(vec2<u32>((a.x >> n) | carried, high), vec2<u32>(high, sign), (by & 32u) != 0u);
}

fn long_leading(a: vec2<u32>) -> u32 {
    return select(word_leading(a.y), 32u + word_leading(a.x), a.y == 0u);
}

fn long_trailing(a: vec2<u32>) -> u32 {
    return select(word_trailing(a.x), 32u + word_trailing(a.y), a.x == 0u);
}

// The quotient in the first two parts, and the remainder in the others. Both are
// zero for a divisor of zero.
fn long_divide(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
    var quotient = vec2<u32>();
    var left = a;
    if (a.y | b.y) == 0u {
        quotient.x = word_div(a.x, b.x);
        left.x = a.x - quotient.x * b.x;
    } else if !long_lt_u(a, b) && (b.x | b.y) != 0u {
        let distance = long_leading(b) - long_leading(a);
        var divisor = long_shl(b, distance);
        for (var i = 0u; i <= distance; i++) {
            quotient = vec2<u32>(quotient.x << 1u, (quotient.y << 1u) | (quotient.x >> 31u));
            if !long_lt_u(left, divisor) {
                left = long_sub(left, divisor);
                quotient.x |= 1u;
            }
            divisor = vec2<u32>((divisor.x >> 1u) | (divisor.y << 31u), divisor.y >> 1u);
        }
    }
    return select(vec4<u32>(quotient, left), vec4<u32>(), (b.x | b.y) == 0u);
}

fn long_abs(a: vec2<u32>) -> vec2<u32> {
    return select(a, long_neg(a), (a.y >> 31u) != 0u);
}

fn long_div_u(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return long_divide(a, b).xy;
}

fn long_rem_u(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return long_divide(a, b).zw;
}

fn long_div_s(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let quotient = long_divide(long_abs(a), long_abs(b)).xy;
    return select(quotient, long_neg(quotient), ((a.y ^ b.y) >> 31u) != 0u);
}

fn long_rem_s(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let left = long_divide(long_abs(a), long_abs(b)).zw;
    return select(left, long_neg(left), (a.y >> 31u) != 0u);
}

// The bits of the nearest float, and of the even one of two that are as near.
fn long_to_float_bits(a: vec2<u32>) -> u32 {
    let zeros = long_leading(a);
    let all = long_shl(a, zeros);
    let fraction = all.y >> 8u;
    let rest = (all.y << 24u) | (all.x >> 8u) | (all.x & 255u);
    let up = rest > 2147483648u || (rest == 2147483648u && (fraction & 1u) == 1u);
    // (A fraction that is rounded up beyond its end carries into the exponent.)
    return select(((189u - zeros) << 23u) + fraction + u32(up), 0u, (a.x | a.y) == 0u);
}

fn long_to_float_bits_s(a: vec2<u32>) -> u32 {
    return long_to_float_bits(long_abs(a)) | (a.y & 2147483648u);
}

// The whole part of a float between 0 and 2^64, by its bits without the sign.
fn long_from_bits(bits: u32) -> vec2<u32> {
    let exponent = bits >> 23u;
    let fraction = vec2<u32>((bits & 8388607u) | 8388608u, 0u);
    let whole = select(long_shl(fraction, exponent - 150u), long_shr_u(fraction, 150u - exponent), exponent < 150u);
    return select(whole, vec2<u32>(), exponent < 127u);
}

fn long_from_float_u(float: u32) -> vec2<u32> {
    let bits = hidden(float);
    let whole = select(long_from_bits(bits), vec2<u32>(4294967295u, 4294967295u), bits >= 1602224128u);
    // Negative numbers, and NaNs of both signs.
    return select(whole, vec2<u32>(), bits > 2139095040u);
}

fn long_from_float_s(float: u32) -> vec2<u32> {
    let bits = hidden(float);
    let size = bits & 2147483647u;
    let whole = long_from_bits(size);
    let signed = select(whole, long_neg(whole), bits != size);
    let most = select(vec2<u32>(4294967295u, 2147483647u), vec2<u32>(0u, 2147483648u), bits != size);
    return select(select(signed, most, size >= 1593835520u), vec2<u32>(), size > 2139095040u);
}
