//! Lengths whose transforms are fast.

/// Calls `f` with every product of powers of `primes` times `base`, up to the first of each power
/// that reaches `limit`.
fn products(primes: &[u128], base: u128, limit: u128, f: &mut impl FnMut(u128)) {
    let Some((&p, rest)) = primes.split_first() else {
        return f(base);
    };
    let mut x = base;
    loop {
        products(rest, x, limit, f);
        if x >= limit {
            break;
        }
        x *= p;
    }
}

/// The odd primes that the factors of a fast length can have.
fn odd_primes(real: bool) -> &'static [u128] {
    if real { &[3, 5] } else { &[3, 5, 7, 11] }
}

/// The smallest length from `target` on whose prime factors are at most 11, or at most 5 for
/// transforms of `real` numbers. 0 for 0, and `usize::MAX` if no such length fits.
///
/// ```
/// use sciers::fft::next_fast_len;
///
/// assert_eq!(next_fast_len(13, false), 14);
/// assert_eq!(next_fast_len(13, true), 15);
/// ```
pub fn next_fast_len(target: usize, real: bool) -> usize {
    if target == 0 {
        return 0;
    }
    let n = target as u128;
    let mut best = u128::MAX;
    products(odd_primes(real), 1, n, &mut |mut x| {
        while x < n {
            x *= 2;
        }
        best = best.min(x);
    });
    usize::try_from(best).unwrap_or(usize::MAX)
}

/// The largest length up to `target` whose prime factors are at most 11, or at most 5 for
/// transforms of `real` numbers. 0 for 0.
pub fn prev_fast_len(target: usize, real: bool) -> usize {
    let n = target as u128;
    let mut best = 0;
    products(odd_primes(real), 1, n, &mut |mut x| {
        if x <= n {
            while 2 * x <= n {
                x *= 2;
            }
            best = best.max(x);
        }
    });
    // At most `target`.
    best as usize
}
