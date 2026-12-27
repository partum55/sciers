//! Spline interpolation and the geometric transforms, after `ni_interpolation.c` and
//! `ni_splines.c` of SciPy.

use faer::Par;
use numers::{Array, DType, Error, Order, Result};
use rayon::prelude::*;

use super::{Boundary, Mode, cast, check_axis, lines, load, step, strides, wrap};

/// The elements that are added around an array before its spline filter in the modes that
/// continue it by itself.
const PADDING: usize = 12;

/// The highest order of a spline.
const ORDER: usize = 5;

/// How an array is interpolated.
#[derive(Clone, Copy, Debug)]
pub struct Interpolation {
    /// The order of the spline, from 0 to 5.
    pub order: usize,
    /// How the array is continued.
    pub mode: Mode,
    /// The value beyond the edges in the constant modes.
    pub cval: f64,
    /// Whether the input holds values, which the spline filter turns into coefficients first.
    pub prefilter: bool,
}

impl Default for Interpolation {
    /// Cubic splines that pass through the values, with 0 beyond the edges.
    fn default() -> Self {
        Interpolation {
            order: 3,
            mode: Mode::Constant,
            cval: 0.0,
            prefilter: true,
        }
    }
}

fn check_order(order: usize) -> Result<()> {
    if order > ORDER {
        return Err(Error::Runtime("spline order not supported".into()));
    }
    Ok(())
}

fn poles(order: usize) -> &'static [f64] {
    match order {
        2 => &[-0.171_572_875_253_809_9],
        3 => &[-0.267_949_192_431_122_7],
        4 => &[-0.361_341_225_900_220_2, -0.013_725_429_297_339_121],
        5 => &[-0.430_575_347_099_973_8, -0.043_096_288_203_264_65],
        _ => &[],
    }
}

/// Turns the values of a line, of more than one element, into the coefficients of the spline
/// through them.
fn filter_line(c: &mut [f64], poles: &[f64], mode: Mode) {
    let n = c.len();
    let gain: f64 = poles
        .iter()
        .fold(1.0, |g, &z| g * (1.0 - z) * (1.0 - 1.0 / z));
    for x in c.iter_mut() {
        *x *= gain;
    }
    for &z in poles {
        // The first value of the pass forward.
        let mut power = z;
        match mode {
            Mode::GridWrap => {
                for i in 1..n {
                    c[0] += power * c[n - i];
                    power *= z;
                }
                c[0] /= 1.0 - power;
            }
            Mode::Nearest | Mode::Reflect => {
                let z_n = z.powf(n as f64);
                let mut sum = c[0] + z_n * c[n - 1];
                for i in 1..n {
                    sum += power * (c[i] + z_n * c[n - 1 - i]);
                    power *= z;
                }
                c[0] += sum * z / (1.0 - z_n * z_n);
            }
            _ => {
                let z_n_1 = z.powf((n - 1) as f64);
                c[0] += z_n_1 * c[n - 1];
                for i in 1..n - 1 {
                    c[0] += power * (c[i] + z_n_1 * c[n - 1 - i]);
                    power *= z;
                }
                c[0] /= 1.0 - z_n_1 * z_n_1;
            }
        }
        for i in 1..n {
            c[i] += z * c[i - 1];
        }
        // The first value of the pass backward.
        match mode {
            Mode::GridWrap => {
                let mut power = z;
                for i in 0..n - 1 {
                    c[n - 1] += power * c[i];
                    power *= z;
                }
                c[n - 1] *= z / (power - 1.0);
            }
            Mode::Nearest | Mode::Reflect => c[n - 1] *= z / (z - 1.0),
            _ => c[n - 1] = (z * c[n - 2] + c[n - 1]) * z / (z * z - 1.0),
        }
        for i in (0..n - 1).rev() {
            c[i] = z * (c[i + 1] - c[i]);
        }
    }
}

fn filtered(
    data: Vec<f64>,
    shape: &[usize],
    axis: usize,
    order: usize,
    mode: Mode,
) -> Result<Vec<f64>> {
    if order < 2 || shape[axis] < 2 {
        return Ok(data);
    }
    let poles = poles(order);
    lines(&data, shape, axis, (0, 0), Boundary::default(), |x, y| {
        y.copy_from_slice(x);
        filter_line(y, poles, mode);
        Ok(())
    })
}

/// The coefficients of the splines through the values along `axis`. Orders 0 and 1 copy them.
pub fn spline_filter1d(
    input: &Array,
    order: usize,
    axis: usize,
    mode: Mode,
    output: DType,
) -> Result<Array> {
    check_order(order)?;
    let shape = input.shape();
    check_axis(axis, shape.len())?;
    cast(
        filtered(load(input)?, shape, axis, order, mode)?,
        shape,
        output,
    )
}

/// [`spline_filter1d`] along each axis in turn.
pub fn spline_filter(input: &Array, order: usize, mode: Mode, output: DType) -> Result<Array> {
    check_order(order)?;
    let shape = input.shape();
    let mut data = load(input)?;
    for axis in 0..shape.len() {
        data = filtered(data, shape, axis, order, mode)?;
        // As SciPy, each pass rounds to the type of the output.
        if order > 1 && output != DType::F64 {
            data = load(&cast(data, shape, output)?)?;
        }
    }
    cast(data, shape, output)
}

/// The coordinate inside `-1 ..= len` where the spline takes the value that it has at `x`.
fn map_coordinate(mut x: f64, len: usize, mode: Mode) -> f64 {
    let n = len as f64;
    let last = n - 1.0;
    if x < 0.0 {
        match mode {
            Mode::Mirror if len > 1 => {
                let twice = 2.0 * n - 2.0;
                x += twice * (-x / twice).trunc();
                x = if x <= 1.0 - n { x + twice } else { -x };
            }
            Mode::Reflect if len > 1 => {
                let twice = 2.0 * n;
                if x < -twice {
                    x += twice * (-x / twice).trunc();
                }
                // Not to give -1 for a tiny negative number.
                x = if x < -n {
                    x + twice
                } else {
                    (if x > -1e-15 { 1e-15 } else { -x }) - 1.0
                };
            }
            Mode::Wrap if len > 1 => x += last * ((-x / last).trunc() + 1.0),
            Mode::GridWrap if len > 1 => x += n * (((-1.0 - x) / n).trunc() + 1.0),
            Mode::Constant => x = -1.0,
            Mode::GridConstant => {}
            _ => x = 0.0,
        }
    } else if x > last {
        match mode {
            Mode::Mirror if len > 1 => {
                let twice = 2.0 * n - 2.0;
                x -= twice * (x / twice).trunc();
                if x >= n {
                    x = twice - x;
                }
            }
            Mode::Reflect if len > 1 => {
                let twice = 2.0 * n;
                x -= twice * (x / twice).trunc();
                if x >= n {
                    x = twice - x - 1.0;
                }
            }
            Mode::Wrap if len > 1 => x -= last * (x / last).trunc(),
            Mode::GridWrap if len > 1 => x -= n * (x / n).trunc(),
            Mode::Nearest => x = last,
            Mode::Constant => x = -1.0,
            Mode::GridConstant => {}
            _ => x = 0.0,
        }
    }
    x
}

/// The values at `x` of the B-splines of `order` around it.
fn weights(mut x: f64, order: usize) -> [f64; ORDER + 1] {
    x -= (if order % 2 == 1 { x } else { x + 0.5 }).floor();
    let mut w = [0.0; ORDER + 1];
    let (mut y, mut z) = (x, 1.0 - x);
    match order {
        1 => w[0] = 1.0 - x,
        2 => {
            w[1] = 0.75 - x * x;
            y = 0.5 - x;
            w[0] = 0.5 * y * y;
        }
        3 => {
            w[1] = (y * y * (y - 2.0) * 3.0 + 4.0) / 6.0;
            w[2] = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0;
            w[0] = z * z * z / 6.0;
        }
        4 => {
            let t = x * x;
            w[2] = t * (t * 0.25 - 0.625) + 115.0 / 192.0;
            y = 1.0 + x;
            w[1] = y * (y * (y * (5.0 - y) / 6.0 - 1.25) + 5.0 / 24.0) + 55.0 / 96.0;
            w[3] = z * (z * (z * (5.0 - z) / 6.0 - 1.25) + 5.0 / 24.0) + 55.0 / 96.0;
            y = 0.5 - x;
            let t = y * y;
            w[0] = t * t / 24.0;
        }
        _ => {
            let t = y * y;
            w[2] = t * (t * (0.25 - y / 12.0) - 0.5) + 0.55;
            let t = z * z;
            w[3] = t * (t * (0.25 - z / 12.0) - 0.5) + 0.55;
            y += 1.0;
            w[1] = y * (y * (y * (y * (y / 24.0 - 0.375) + 1.25) - 1.75) + 0.625) + 0.425;
            z += 1.0;
            w[4] = z * (z * (z * (z * (z / 24.0 - 0.375) + 1.25) - 1.75) + 0.625) + 0.425;
            y = 1.0 - x;
            let t = y * y;
            w[0] = y * t * t / 120.0;
        }
    }
    // They add up to 1.
    w[order] = 1.0;
    for i in 0..order {
        w[order] -= w[i];
    }
    w
}

macro_rules! data {
    ($($dtype:ident $t:ty),*) => {
        /// Coefficients in row-major order. Those that are the elements of an array are read in place, as a copy of a
        /// large one takes a lot of memory only to look at some of them.
        enum Data<'a> {
            Own(Vec<f64>),
            $($dtype(&'a [$t]),)*
        }

        impl<'a> Data<'a> {
            fn new(a: &'a Array) -> Result<Self> {
                $(if let Some(a) = a.as_slice::<$t>() {
                    return Ok(Data::$dtype(a));
                })*
                load(a).map(Data::Own)
            }
        }

        /// Runs `$body` with `$a` as the slice of the coefficients.
        macro_rules! with_slice {
            ($data:expr, $a:ident => $body:expr) => {
                match $data {
                    Data::Own($a) => $body,
                    $(Data::$dtype($a) => $body,)*
                }
            };
        }
    };
}
data!(F64 f64, F32 f32, I64 i64, I32 i32, I16 i16, I8 i8, U64 u64, U32 u32, U16 u16, U8 u8);

/// The coefficients of an array, ready to be evaluated anywhere.
struct Spline<'a> {
    data: Data<'a>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    padding: usize,
    how: Interpolation,
}

/// What one evaluation needs, kept from one to the next.
#[derive(Default)]
struct Scratch {
    weights: Vec<[f64; ORDER + 1]>,
    /// Where each element along each axis is; `None` for the constant.
    offsets: Vec<[Option<usize>; ORDER + 1]>,
    index: Vec<usize>,
}

impl<'a> Spline<'a> {
    fn new(input: &'a Array, how: Interpolation) -> Result<Self> {
        check_order(how.order)?;
        if !(how.prefilter && how.order > 1) {
            let shape = input.shape().to_vec();
            return Ok(Spline {
                data: Data::new(input)?,
                strides: strides(&shape),
                shape,
                padding: 0,
                how,
            });
        }
        let mut shape = input.shape().to_vec();
        let mut data = load(input)?;
        let mut padding = 0;
        if matches!(how.mode, Mode::Nearest | Mode::GridConstant) {
            padding = PADDING;
            let outer: Vec<usize> = shape.iter().map(|n| n + 2 * PADDING).collect();
            let inner = strides(&shape);
            // As `numpy.pad` casts it, by which SciPy adds these elements.
            let cval = match input.dtype().is_bool() {
                true => f64::from(u8::from(how.cval != 0.0)),
                false => wrap(how.cval, input.dtype()),
            };
            let mut index = vec![0; shape.len()];
            data = (0..outer.iter().product())
                .map(|_| {
                    let mut from = Some(0);
                    for ((&i, &n), &stride) in index.iter().zip(&shape).zip(&inner) {
                        let k = how.mode.extend(i as isize - PADDING as isize, n);
                        from = from.zip(k).map(|(at, k)| at + k * stride);
                    }
                    step(&mut index, &outer);
                    from.map_or(cval, |i| data[i])
                })
                .collect();
            shape = outer;
        }
        for axis in 0..shape.len() {
            data = filtered(data, &shape, axis, how.order, how.mode)?;
        }
        let strides = strides(&shape);
        Ok(Spline {
            data: Data::Own(data),
            shape,
            strides,
            padding,
            how,
        })
    }

    /// The value at the coordinates `at` of the input.
    fn at(&self, at: &[f64], s: &mut Scratch) -> f64 {
        #[allow(clippy::unnecessary_cast)] // for the slice of `f64`
        let sum =
            with_slice!(&self.data, data => self.sum(at, s, data.is_empty(), |i| data[i] as f64));
        sum
    }

    /// The sum of the `coefficient`s around `at`, each times its weights.
    #[inline(always)]
    fn sum(
        &self,
        at: &[f64],
        s: &mut Scratch,
        empty: bool,
        coefficient: impl Fn(usize) -> f64,
    ) -> f64 {
        let Interpolation {
            order, mode, cval, ..
        } = self.how;
        // Modes without a matching spline filter continue the coefficients as `Mirror` does.
        let inner = match mode {
            Mode::Constant | Mode::Wrap => Mode::Mirror,
            m => m,
        };
        let ndim = self.shape.len();
        s.weights.resize(ndim, [0.0; ORDER + 1]);
        s.offsets.resize(ndim, [None; ORDER + 1]);
        if empty {
            return cval;
        }
        for d in 0..ndim {
            let n = self.shape[d];
            let mut x = at[d] + self.padding as f64;
            let everywhere = matches!(mode, Mode::GridConstant | Mode::Nearest);
            if !everywhere {
                x = map_coordinate(x, n, mode);
                if x <= -1.0 || x.is_nan() {
                    return cval;
                }
            }
            let nearest = if order % 2 == 1 { x } else { x + 0.5 };
            // As x86 converts for SciPy: NaN and what no integer holds are far below the array.
            let whole = if nearest.abs() < 9e18 {
                nearest.floor() as isize
            } else {
                isize::MIN
            };
            let start = whole.saturating_sub(order as isize / 2);
            for (l, offset) in s.offsets[d][..=order].iter_mut().enumerate() {
                let i = start.saturating_add(l as isize);
                let i = if (0..n as isize).contains(&i) {
                    Some(i as usize)
                } else if mode == Mode::GridConstant {
                    None
                } else {
                    let i = map_coordinate(i as f64, n, inner) as isize;
                    Some(i.clamp(0, n as isize - 1) as usize)
                };
                *offset = i.map(|i| i * self.strides[d]);
            }
            if order > 0 {
                s.weights[d] = weights(x, order);
            }
        }
        s.index.clear();
        s.index.resize(ndim, 0);
        let mut total = 0.0;
        for _ in 0..(order + 1).pow(ndim as u32) {
            let mut from = Some(0);
            for (offsets, &k) in s.offsets.iter().zip(&s.index) {
                from = from.zip(offsets[k]).map(|(a, b)| a + b);
            }
            let mut x = from.map_or(cval, &coefficient);
            if order > 0 {
                for (w, &k) in s.weights.iter().zip(&s.index) {
                    x *= w[k];
                }
            }
            total += x;
            for k in s.index.iter_mut().rev() {
                if *k < order {
                    *k += 1;
                    break;
                }
                *k = 0;
            }
        }
        total
    }
}

/// How SciPy rounds an interpolated value that goes into an integer: to the nearest, and to the
/// limits of the type.
fn rounded(mut x: f64, dtype: DType) -> f64 {
    if !dtype.is_integer() {
        return x;
    }
    let bits = 8 * dtype.size() as i32;
    let (low, high) = if dtype.is_unsigned() {
        x = if x > 0.0 { x + 0.5 } else { 0.0 };
        (0.0, 2f64.powi(bits) - 1.0)
    } else {
        x = if x > 0.0 { x + 0.5 } else { x - 0.5 };
        (-(2f64.powi(bits - 1)), 2f64.powi(bits - 1) - 1.0)
    };
    x.clamp(low, high)
}

/// The number of points in a part of the output that a thread takes at once.
const PART: usize = 4096;

/// The values of the spline at the points that `place` gives for each element of an output of
/// `shape`, on threads for large ones.
fn evaluate(
    spline: &Spline<'_>,
    shape: &[usize],
    output: DType,
    place: impl Fn(usize, &mut [f64]) + Sync,
) -> Result<Array> {
    let n = shape.iter().product::<usize>();
    let mut values = vec![0.0; n];
    let part = |(p, values): (usize, &mut [f64])| {
        let mut scratch = Scratch::default();
        let mut at = vec![0.0; spline.shape.len()];
        for (i, v) in values.iter_mut().enumerate() {
            place(p * PART + i, &mut at);
            *v = rounded(spline.at(&at, &mut scratch), output);
        }
    };
    // As many points as the elements of a matrix whose factorization is worth the threads.
    crate::par::with(n.isqrt(), |par| match par {
        Par::Seq => values.chunks_mut(PART).enumerate().for_each(part),
        _ => values.par_chunks_mut(PART).enumerate().for_each(part),
    });
    cast(values, shape, output)
}

/// The values of the input at `coordinates`, whose first axis runs over those of the input. The
/// result has the shape of the other axes.
pub fn map_coordinates(
    input: &Array,
    coordinates: &Array,
    how: Interpolation,
    output: DType,
) -> Result<Array> {
    let shape = coordinates.shape();
    let ndim = input.ndim();
    if ndim == 0 || shape.len() < 2 || shape[0] != ndim {
        return Err(super::invalid("invalid shape for coordinate array"));
    }
    let at = load(coordinates)?;
    let n = at.len() / ndim;
    let spline = Spline::new(input, how)?;
    evaluate(&spline, &shape[1..], output, |i, x| {
        for (d, x) in x.iter_mut().enumerate() {
            *x = at[d * n + i];
        }
    })
}

/// Each element of an output of `shape` is the value of the input at the point that the matrix,
/// of a row for each axis of the input and a column for each of the output, and the offset take
/// its indices to.
pub fn affine_transform(
    input: &Array,
    matrix: &[f64],
    offset: &[f64],
    shape: &[usize],
    how: Interpolation,
    output: DType,
) -> Result<Array> {
    let (ndim, out) = (input.ndim(), shape.len());
    if matrix.len() != ndim * out || offset.len() != ndim {
        return Err(super::invalid("no proper affine matrix provided"));
    }
    let spline = Spline::new(input, how)?;
    let apart = strides(shape);
    evaluate(&spline, shape, output, |i, x| {
        for (d, x) in x.iter_mut().enumerate() {
            let mut sum = offset[d];
            for (l, (&a, &n)) in apart.iter().zip(shape).enumerate() {
                sum += (i / a % n) as f64 * matrix[d * out + l];
            }
            *x = sum;
        }
    })
}

/// [`affine_transform`] for a matrix that is diagonal, given by the `zoom` of each axis: element
/// `k` is the value at `(k + shift) * zoom`, or with `grid_mode`, which takes elements for the
/// squares between grid lines, at `(k + shift + 0.5) * zoom - 0.5`.
pub fn zoom_shift(
    input: &Array,
    zoom: &[f64],
    shift: &[f64],
    grid_mode: bool,
    shape: &[usize],
    how: Interpolation,
    output: DType,
) -> Result<Array> {
    let ndim = input.ndim();
    if zoom.len() != ndim || shift.len() != ndim || shape.len() != ndim {
        return Err(super::invalid(
            "sequence argument must have length equal to input rank",
        ));
    }
    let spline = Spline::new(input, how)?;
    let apart = strides(shape);
    evaluate(&spline, shape, output, |i, x| {
        for (d, x) in x.iter_mut().enumerate() {
            let k = (i / apart[d] % shape[d]) as f64 + shift[d];
            *x = if grid_mode {
                (k + 0.5) * zoom[d] - 0.5
            } else {
                k * zoom[d]
            };
        }
    })
}

/// Each element of an output of `shape` is the value of the input at the point that `mapping`
/// writes for its indices.
pub fn geometric_transform(
    input: &Array,
    shape: &[usize],
    how: Interpolation,
    output: DType,
    mut mapping: impl FnMut(&[usize], &mut [f64]) -> Result<()>,
) -> Result<Array> {
    // A copy, as the function may write to the input.
    let input = input.copy(Order::C);
    let spline = Spline::new(&input, how)?;
    let mut scratch = Scratch::default();
    let mut index = vec![0; shape.len()];
    let mut at = vec![0.0; input.ndim()];
    let mut values = Vec::with_capacity(shape.iter().product());
    for _ in 0..shape.iter().product::<usize>() {
        mapping(&index, &mut at)?;
        values.push(rounded(spline.at(&at, &mut scratch), output));
        step(&mut index, shape);
    }
    cast(values, shape, output)
}
