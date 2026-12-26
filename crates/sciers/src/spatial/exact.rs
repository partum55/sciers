//! Exact signs of the determinants that [`super::polytope`] asks for, in integers wide enough to hold them.
//!
//! Every double is an integer times a power of two, so the determinant of a few of them is one too. Sums and products are
//! taken modulo `2^(64 N)`, where only the result has to fit.

/// An integer modulo `2^(64 N)`, in two's complement, the lowest word first.
#[derive(Clone, Copy)]
struct Wide<const N: usize>([u64; N]);

impl<const N: usize> Wide<N> {
    const ZERO: Self = Wide([0; N]);

    fn is_zero(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    fn is_negative(&self) -> bool {
        self.0[N - 1] >> 63 == 1
    }

    fn sub(mut self, other: &Self) -> Self {
        let mut borrow = false;
        for (a, &b) in self.0.iter_mut().zip(&other.0) {
            let (s, c) = a.overflowing_sub(b);
            let (s, d) = s.overflowing_sub(u64::from(borrow));
            (*a, borrow) = (s, c | d);
        }
        self
    }

    fn magnitude(&self) -> Self {
        if self.is_negative() {
            Self::ZERO.sub(self)
        } else {
            *self
        }
    }

    /// Adds `x * other` in the words below `end`; `x` is given by its words and not negative.
    fn add_product(&mut self, x: &[u64], other: &Self, end: usize) {
        // Of coordinates of very different sizes, most words are 0.
        let start = other.0[..end].iter().position(|&w| w != 0).unwrap_or(end);
        for (i, &a) in x.iter().enumerate().take(end - start) {
            if a == 0 {
                continue;
            }
            let mut carry = 0;
            for (o, &b) in self.0[i + start..end].iter_mut().zip(&other.0[start..end]) {
                let t = u128::from(a) * u128::from(b) + u128::from(*o) + carry;
                (*o, carry) = (t as u64, t >> 64);
            }
        }
    }

    fn from_i128(x: i128) -> Self {
        let mut out = [if x < 0 { u64::MAX } else { 0 }; N];
        out[0] = x as u64;
        if N > 1 {
            out[1] = (x >> 64) as u64;
        }
        Wide(out)
    }

    /// `m * 2^shift`.
    fn shifted(m: i64, shift: u32) -> Self {
        let (word, bit) = (shift as usize / 64, shift % 64);
        let magnitude = u128::from(m.unsigned_abs()) << bit;
        let mut out = [0; N];
        for (o, w) in out[word..]
            .iter_mut()
            .zip([magnitude as u64, (magnitude >> 64) as u64])
        {
            *o = w;
        }
        if m < 0 {
            Self::ZERO.sub(&Wide(out))
        } else {
            Wide(out)
        }
    }

    /// The number as `f * 2^e` with `|f|` below 1.
    fn to_f64(self) -> (f64, i64) {
        let magnitude = self.magnitude();
        let Some(top) = magnitude.0.iter().rposition(|&w| w != 0) else {
            return (0.0, 0);
        };
        let word = |i: usize| magnitude.0[i] as f64;
        let mut f = word(top);
        for below in 1..=2.min(top) {
            f += word(top - below) * 0.5_f64.powi(64 * below as i32);
        }
        let f = f * 0.5_f64.powi(64);
        (
            if self.is_negative() { -f } else { f },
            64 * (top as i64 + 1),
        )
    }
}

/// `x` as `m * 2^e` with an odd `m`, or 0.
fn decode(x: f64) -> (i64, i32) {
    let bits = x.to_bits();
    let (exponent, fraction) = ((bits >> 52 & 0x7ff) as i32, bits & ((1 << 52) - 1));
    let (m, e) = if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | 1 << 52, exponent - 1075)
    };
    if m == 0 {
        return (0, i32::MAX);
    }
    let zeros = m.trailing_zeros();
    let m = (m >> zeros) as i64;
    (if x < 0.0 { -m } else { m }, e + zeros as i32)
}

/// The rows of a determinant: points minus `base`, or the direction to infinity where there is none.
pub(super) struct Rows<'a> {
    pub base: &'a [f64],
    pub rows: &'a [Option<&'a [f64]>],
    /// The sign of the last column, the squared norm of the row, or 0 for no such column.
    pub lift: f64,
}

/// The leading minors of `k` rows and any `k` of the `width` columns, which are the bits of the index. Those of `k` rows fit
/// in `words[k]` words.
fn table<const N: usize>(a: &[Wide<N>], width: usize, words: &[usize]) -> Vec<Wide<N>> {
    let rows = a.len() / width;
    let sizes: Vec<(Wide<N>, usize)> = (a.iter())
        .map(|x| {
            let size = x.magnitude();
            (
                size,
                size.0.iter().rposition(|&w| w != 0).map_or(0, |i| i + 1),
            )
        })
        .collect();
    let mut minors = vec![Wide::ZERO; 1 << width];
    minors[0].0[0] = 1;
    for set in 1..minors.len() {
        let row = set.count_ones() as usize - 1;
        if row >= rows {
            continue;
        }
        let end = words[row + 1].min(N);
        let (mut sums, mut left, mut minus) = ([Wide::ZERO; 2], set, false);
        while left != 0 {
            let column = left.ilog2() as usize;
            left ^= 1 << column;
            let at = row * width + column;
            let (x, len) = &sizes[at];
            if *len > 0 {
                let side = usize::from(minus != a[at].is_negative());
                sums[side].add_product(&x.0[..*len], &minors[set ^ 1 << column], end);
            }
            minus = !minus;
        }
        let mut sum = sums[0].sub(&sums[1]);
        let sign = if sum.0[end - 1] >> 63 == 1 {
            u64::MAX
        } else {
            0
        };
        sum.0[end..].fill(sign);
        minors[set] = sum;
    }
    minors
}

/// The coordinates as integers `m * 2^shift`, by rows with the base first, the exponent that each column lost, and
/// bounds for the bits of each number and of a determinant.
struct Integers {
    x: Vec<(i64, u32)>,
    exponents: Vec<i32>,
    bits: u32,
    /// The words that the minors of this many rows need.
    words: Vec<usize>,
}

impl Integers {
    fn new(of: &Rows) -> Self {
        let dim = of.base.len();
        let mut x = Vec::with_capacity(dim * (of.rows.len() + 1));
        x.extend(of.base.iter().map(|&v| decode(v)));
        for row in of.rows {
            match row {
                Some(p) => x.extend(p.iter().map(|&v| decode(v))),
                None => x.extend_from_within(..dim),
            }
        }
        let mut exponents = vec![i32::MAX; dim];
        for (i, &(_, e)) in x.iter().enumerate() {
            exponents[i % dim] = exponents[i % dim].min(e);
        }
        if of.lift != 0.0 {
            // The squares have to be in one unit.
            let least = exponents.iter().copied().min().unwrap_or(0);
            exponents.fill(least);
        }
        let mut bits = vec![1; dim];
        let x: Vec<(i64, u32)> = x
            .iter()
            .enumerate()
            .map(|(i, &(m, e))| {
                let shift = if m == 0 {
                    0
                } else {
                    (e - exponents[i % dim]) as u32
                };
                bits[i % dim] = bits[i % dim].max(shift + 65 - m.unsigned_abs().leading_zeros());
                (m, shift)
            })
            .collect();
        let widest = bits.iter().copied().max().unwrap_or(1);
        if widest <= 126 {
            // Near points have much smaller differences than coordinates.
            bits.fill(1);
            for (i, &(m, s)) in x.iter().enumerate() {
                let (m0, s0) = x[i % dim];
                let d = (i128::from(m) << s) - (i128::from(m0) << s0);
                bits[i % dim] = bits[i % dim].max(128 - d.unsigned_abs().leading_zeros());
            }
        }
        let width = dim + usize::from(of.lift != 0.0);
        if of.lift != 0.0 {
            bits.push(2 * bits.iter().max().unwrap_or(&1) + dim.ilog2() + 1);
        }
        // Of `k!` products at most, and the sign.
        bits.sort_unstable_by(|a, b| b.cmp(a));
        let bound = |k: usize| bits[..k].iter().sum::<u32>() + k as u32 * (width.ilog2() + 1) + 2;
        let words = (0..=width)
            .map(|k| bound(k).div_ceil(64) as usize)
            .collect();
        Integers {
            x,
            exponents,
            bits: widest,
            words,
        }
    }

    fn minors<const N: usize>(&self, of: &Rows) -> Vec<Wide<N>> {
        let dim = of.base.len();
        let width = dim + usize::from(of.lift != 0.0);
        let mut a = vec![Wide::<N>::ZERO; of.rows.len() * width];
        for (i, out) in a.chunks_exact_mut(width).enumerate() {
            if of.rows[i].is_none() {
                out[dim] = Wide::from_i128(1);
                continue;
            }
            let mut norm = Wide::ZERO;
            for (j, out) in out[..dim].iter_mut().enumerate() {
                let ((m, s), (m0, s0)) = (self.x[(i + 1) * dim + j], self.x[j]);
                *out = if self.bits <= 126 {
                    Wide::from_i128((i128::from(m) << s) - (i128::from(m0) << s0))
                } else {
                    Wide::shifted(m, s).sub(&Wide::shifted(m0, s0))
                };
                if of.lift != 0.0 {
                    let size = out.magnitude();
                    norm.add_product(&size.0, &size, N);
                }
            }
            if of.lift != 0.0 {
                out[dim] = if of.lift < 0.0 {
                    Wide::ZERO.sub(&norm)
                } else {
                    norm
                };
            }
        }
        table(&a, width, &self.words)
    }
}

/// Runs `$body` with the least of some constants `$N` that is `$words` or more.
macro_rules! with_words {
    ($words:expr, $N:ident => $body:expr) => {{
        macro_rules! arm {
            ($n:literal) => {{
                const $N: usize = $n;
                $body
            }};
        }
        match $words {
            0..=1 => arm!(1),
            2 => arm!(2),
            3 => arm!(3),
            4 => arm!(4),
            5 => arm!(5),
            6..=8 => arm!(8),
            9..=16 => arm!(16),
            17..=48 => arm!(48),
            49..=160 => arm!(160),
            // 18 columns of 2100 bits: more than doubles in 16 dimensions can need.
            _ => arm!(640),
        }
    }};
}

/// The sign of the determinant of as many rows as columns.
pub(super) fn sign(of: &Rows) -> i32 {
    let integers = Integers::new(of);
    with_words!(integers.words[integers.words.len() - 1], N => {
        let minors = integers.minors::<N>(of);
        let last = &minors[minors.len() - 1];
        if last.is_zero() { 0 } else if last.is_negative() { -1 } else { 1 }
    })
}

/// The minors of one row less than columns that leave out each of the columns, all divided by one power of two such that
/// the largest is of the order of 1.
pub(super) fn normal(of: &Rows) -> Vec<f64> {
    let integers = Integers::new(of);
    let mut out: Vec<(f64, i64)> = with_words!(integers.words[integers.words.len() - 1], N => {
        let minors = integers.minors::<N>(of);
        let width = minors.len().ilog2() as usize;
        (0..width).map(|j| minors[(minors.len() - 1) ^ 1 << j].to_f64()).collect()
    });
    // Without a lift each column has a unit of its own, and the minors without it all but that.
    for (n, &e) in out.iter_mut().zip(&integers.exponents) {
        n.1 -= if e == i32::MAX { 0 } else { i64::from(e) };
    }
    if of.lift != 0.0 {
        let e = integers.exponents[0];
        out[of.base.len()].1 -= if e == i32::MAX { 0 } else { 2 * i64::from(e) };
    }
    let exponent = |&(f, e): &(f64, i64)| {
        if f == 0.0 {
            i64::MIN
        } else {
            e + f.abs().log2() as i64
        }
    };
    let top = out.iter().map(exponent).max().unwrap_or(0);
    out.iter()
        .map(|&(f, e)| {
            if f == 0.0 {
                0.0
            } else {
                f * 2_f64.powi((e - top).max(-2000) as i32)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signs_of_degenerate_and_nearly_degenerate_determinants() {
        let orient = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
            sign(&Rows {
                base: &a,
                rows: &[Some(&b), Some(&c)],
                lift: 0.0,
            })
        };
        for scale in [1.0, 0.5_f64.powi(1000), 2.0_f64.powi(1000)] {
            let s = |x: f64| x * scale;
            assert_eq!(
                orient([s(0.0), s(0.0)], [s(1.0), s(1.0)], [s(3.0), s(3.0)]),
                0
            );
            assert_eq!(
                orient(
                    [s(0.0), s(0.0)],
                    [s(1.0), s(1.0)],
                    [s(3.0), s(3.0f64.next_up())]
                ),
                1
            );
            assert_eq!(
                orient(
                    [s(0.0), s(0.0)],
                    [s(1.0), s(1.0)],
                    [s(3.0f64.next_up()), s(3.0)]
                ),
                -1
            );
        }
        // Numbers of all sizes at once: 2^(2 * 1074) between them.
        let least = f64::from_bits(1);
        assert_eq!(orient([0.0, 0.0], [f64::MAX, 0.0], [f64::MAX, least]), 1);
        assert_eq!(orient([0.0, 0.0], [f64::MAX, least], [f64::MAX, least]), 0);
        // Corners of a rectangle are on a circle whatever its sides are; one a little off is not.
        let (x, y) = (0.1_f64, 1.0_f64 / 3.0);
        for (corner, expected) in [([x, y], 0), ([x, y.next_up()], 1), ([x, y.next_down()], -1)] {
            let rows = [Some(&[x, 0.7][..]), Some(&[0.9, y][..]), Some(&corner[..])];
            let found = sign(&Rows {
                base: &[0.9, 0.7],
                rows: &rows,
                lift: 1.0,
            });
            assert_eq!(found.abs(), i32::abs(expected));
        }
    }

    #[test]
    fn normals_are_those_of_the_plane() {
        // The plane x / 6 + y / 4 + z / 3 = 1 in units of each axis.
        for (a, b) in [(1.0, 1.0), (1e-100, 1e100)] {
            let points = [[6.0 * a, 0.0, 0.0], [0.0, 4.0 * b, 0.0], [0.0, 0.0, 3.0]];
            let n = normal(&Rows {
                base: &points[0],
                rows: &[Some(&points[1]), Some(&points[2])],
                lift: 0.0,
            });
            // The minors have alternating signs.
            assert!(
                (n[1] / n[0] * (b / a) + 1.5).abs() < 1e-14
                    && (n[2] / n[0] / a - 2.0).abs() < 1e-14
            );
        }
    }
}
