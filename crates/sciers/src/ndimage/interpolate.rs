//! Spline interpolation and the geometric transforms, after `ni_interpolation.c` and
//! `ni_splines.c` of SciPy.

use std::borrow::Cow;

use numers::{Array, DType, Error, Order, Result};

use super::filters::{WIDTH, one_by_one};
use super::{Boundary, Mode, cast, check_axis, lines, load, step, strides, wrap};
use crate::par::{for_each, simd};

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

#[inline(always)]
fn each<const W: usize>(f: impl FnMut(usize)) {
    (0..W).for_each(f);
}

/// Turns the values of `W` lines side by side, of more than one element, into the coefficients of
/// the splines through them.
fn filter_lines<const W: usize>(c: &mut [[f64; W]], poles: &[f64], mode: Mode) {
    let n = c.len();

    let gain: f64 = poles
        .iter()
        .fold(1.0, |g, &z| g * (1.0 - z) * (1.0 - 1.0 / z));
    for x in c.as_flattened_mut() {
        *x *= gain;
    }
    for &z in poles {
        // The first value of the pass forward.
        let mut power = z;
        match mode {
            Mode::GridWrap => {
                for i in 1..n {
                    each::<W>(|k| c[0][k] += power * c[n - i][k]);
                    power *= z;
                }
                each::<W>(|k| c[0][k] /= 1.0 - power);
            }
            Mode::Nearest | Mode::Reflect => {
                let z_n = z.powf(n as f64);
                let mut sum = [0.0; W];
                each::<W>(|k| sum[k] = c[0][k] + z_n * c[n - 1][k]);
                for i in 1..n {
                    each::<W>(|k| sum[k] += power * (c[i][k] + z_n * c[n - 1 - i][k]));
                    power *= z;
                }
                each::<W>(|k| c[0][k] += sum[k] * z / (1.0 - z_n * z_n));
            }
            _ => {
                let z_n_1 = z.powf((n - 1) as f64);
                each::<W>(|k| c[0][k] += z_n_1 * c[n - 1][k]);
                for i in 1..n - 1 {
                    each::<W>(|k| c[0][k] += power * (c[i][k] + z_n_1 * c[n - 1 - i][k]));
                    power *= z;
                }
                each::<W>(|k| c[0][k] /= 1.0 - z_n_1 * z_n_1);
            }
        }
        for i in 1..n {
            each::<W>(|k| c[i][k] += z * c[i - 1][k]);
        }
        // The first value of the pass backward.
        match mode {
            Mode::GridWrap => {
                let mut power = z;
                for i in 0..n - 1 {
                    each::<W>(|k| c[n - 1][k] += power * c[i][k]);
                    power *= z;
                }
                each::<W>(|k| c[n - 1][k] *= z / (power - 1.0));
            }
            Mode::Nearest | Mode::Reflect => each::<W>(|k| c[n - 1][k] *= z / (z - 1.0)),
            _ => each::<W>(|k| c[n - 1][k] = (z * c[n - 2][k] + c[n - 1][k]) * z / (z * z - 1.0)),
        }
        for i in (0..n - 1).rev() {
            each::<W>(|k| c[i][k] = z * (c[i + 1][k] - c[i][k]));
        }
    }
}

fn filtered<'a>(
    data: Cow<'a, [f64]>,
    shape: &[usize],
    axis: usize,
    order: usize,
    mode: Mode,
) -> Result<Cow<'a, [f64]>> {
    if order < 2 || shape[axis] < 2 {
        return Ok(data);
    }
    let poles = poles(order);
    let b = Boundary::default();
    let out = lines(&data, shape, axis, (0, 0), b, WIDTH, false, || {
        |x: &[f64], y: &mut [f64], width: usize| {
            if width == WIDTH {
                y.copy_from_slice(x);
                return simd(|| filter_lines::<WIDTH>(y.as_chunks_mut().0, poles, mode));
            }
            one_by_one(x, y, width, |x, y| {
                y.copy_from_slice(x);
                filter_lines::<1>(y.as_chunks_mut().0, poles, mode);
            });
        }
    });
    Ok(Cow::Owned(out))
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
        filtered(load(input)?, shape, axis, order, mode)?.into_owned(),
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
            data = Cow::Owned(load(&cast(data.into_owned(), shape, output)?)?.into_owned());
        }
    }
    cast(data.into_owned(), shape, output)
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
                load(a).map(|a| Data::Own(a.into_owned()))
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

/// The coefficients around a coordinate along one axis: how far each is from the first of the
/// array, [`OUTSIDE`] for the constant, and its weight.
#[derive(Clone, Copy, Default)]
struct Around {
    offsets: [usize; ORDER + 1],
    weights: [f64; ORDER + 1],
}

const OUTSIDE: usize = usize::MAX;

/// What one evaluation needs, kept from one to the next.
struct Scratch {
    /// For each axis.
    around: Vec<Around>,
    /// The weights along all axes but the last.
    outer: Vec<f64>,
}

impl Scratch {
    fn new(ndim: usize) -> Self {
        Scratch {
            around: vec![Around::default(); ndim],
            outer: vec![1.0; ndim.saturating_sub(1)],
        }
    }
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
                .collect::<Vec<f64>>()
                .into();
            shape = outer;
        }
        for axis in 0..shape.len() {
            data = filtered(data, &shape, axis, how.order, how.mode)?;
        }
        let strides = strides(&shape);
        Ok(Spline {
            data: Data::Own(data.into_owned()),
            shape,
            strides,
            padding,
            how,
        })
    }

    /// The coefficients around `x` along axis `d` and their weights; none outside, where the value
    /// is `cval`.
    #[inline]
    fn locate(&self, d: usize, x: f64) -> Option<Around> {
        let Interpolation { order, mode, .. } = self.how;
        // Modes without a matching spline filter continue the coefficients as `Mirror` does.
        let inner = match mode {
            Mode::Constant | Mode::Wrap => Mode::Mirror,
            m => m,
        };
        let n = self.shape[d];
        let mut x = x + self.padding as f64;
        let everywhere = matches!(mode, Mode::GridConstant | Mode::Nearest);
        if !everywhere && !(0.0..=(n - 1) as f64).contains(&x) {
            x = map_coordinate(x, n, mode);
            if x <= -1.0 || x.is_nan() {
                return None;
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
        let mut around = Around::default();
        let inside = start >= 0 && start < n.saturating_sub(order) as isize;
        for (l, offset) in around.offsets[..=order].iter_mut().enumerate() {
            if inside {
                *offset = (start as usize + l) * self.strides[d];
                continue;
            }
            let i = start.saturating_add(l as isize);
            let i = if (0..n as isize).contains(&i) {
                i as usize
            } else if mode == Mode::GridConstant {
                *offset = OUTSIDE;
                continue;
            } else {
                let i = map_coordinate(i as f64, n, inner) as isize;
                i.clamp(0, n as isize - 1) as usize
            };
            *offset = i * self.strides[d];
        }
        if order > 0 {
            around.weights = weights(x, order);
        }
        Some(around)
    }

    /// The value at the coordinate of the input that `at` gives for each axis.
    #[inline]
    fn at(&self, at: impl Fn(usize) -> f64, s: &mut Scratch) -> f64 {
        if self.shape.contains(&0) {
            return self.how.cval;
        }
        if let (1, &[rows, cols]) = (self.how.order, &self.shape[..]) {
            // Between four elements of an image, by far the most common, with the sums in the same order.
            let padding = self.padding as f64;
            let (x, y) = (at(0) + padding, at(1) + padding);
            let (i, j) = (x as usize, y as usize);
            if x >= 0.0 && y >= 0.0 && i < rows - 1 && j < cols - 1 {
                let (p, q) = (1.0 - (x - i as f64), 1.0 - (y - j as f64));
                let place = i * cols + j;
                #[allow(clippy::unnecessary_cast)] // for the slice of `f64`
                return with_slice!(&self.data, data => {
                    let near = |k: usize, w: f64| {
                        let pair = &data[place + k..place + k + 2];
                        (pair[0] as f64 * w * q, pair[1] as f64 * w * (1.0 - q))
                    };
                    let ((a, b), (c, d)) = (near(0, p), near(cols, 1.0 - p));
                    0.0 + a + b + c + d
                });
            }
        }
        for (d, place) in s.around.iter_mut().enumerate() {
            match self.locate(d, at(d)) {
                Some(a) => *place = a,
                None => return self.how.cval,
            }
        }
        self.sum(s)
    }

    /// The sum of the coefficients around a point, each times its weights.
    fn sum(&self, s: &mut Scratch) -> f64 {
        #[allow(clippy::unnecessary_cast)] // for the slice of `f64`
        let sum = with_slice!(&self.data, data => self.sum_of(s, |i| data[i] as f64));
        sum
    }

    #[inline(always)]
    fn sum_of(&self, s: &mut Scratch, coefficient: impl Fn(usize) -> f64) -> f64 {
        let Interpolation { order, cval, .. } = self.how;
        let Some((last, outer)) = s.around.split_last() else {
            return coefficient(0);
        };
        let mut total = 0.0;
        for i in 0..(order + 1).pow(outer.len() as u32) {
            // The digits of `i` to the base `order + 1` are the places along the outer axes.
            let (mut place, mut outside, mut rest) = (0, false, i);
            for (a, w) in outer.iter().zip(&mut s.outer).rev() {
                let k = rest % (order + 1);
                rest /= order + 1;
                match a.offsets[k] {
                    OUTSIDE => outside = true,
                    offset => place += offset,
                }
                *w = a.weights[k];
            }
            for k in 0..=order {
                let at = last.offsets[k];
                let mut x = if outside || at == OUTSIDE {
                    cval
                } else {
                    coefficient(place + at)
                };
                if order > 0 {
                    x = s.outer.iter().fold(x, |x, w| x * w) * last.weights[k];
                }
                total += x;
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
const PART: usize = 1024;

/// An output of `shape` whose elements are what `value` gives for their indices and their places
/// in row-major order, on threads for large ones.
fn evaluate(
    spline: &Spline<'_>,
    shape: &[usize],
    output: DType,
    value: impl Fn(&[usize], usize, &mut Scratch) -> f64 + Sync,
) -> Result<Array> {
    let n = shape.iter().product::<usize>();
    let mut values = vec![0.0; n];
    let part = |p: usize, values: &mut [f64]| {
        let mut scratch = Scratch::new(spline.shape.len());
        let first = p * PART;
        let mut index: Vec<usize> = (strides(shape).iter().zip(shape))
            .map(|(&apart, &n)| first / apart % n)
            .collect();
        for (i, v) in values.iter_mut().enumerate() {
            *v = rounded(value(&index, first + i, &mut scratch), output);
            step(&mut index, shape);
        }
    };
    let terms = (spline.how.order + 1).pow(spline.shape.len() as u32);
    for_each(values.chunks_mut(PART).collect(), n * terms * 4, part);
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
    evaluate(&spline, &shape[1..], output, |_, i, s| {
        spline.at(|d| at[d * n + i], s)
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
    evaluate(&spline, shape, output, |index, _, s| {
        let place = |d: usize| {
            let row = &matrix[d * out..][..out];
            (index.iter().zip(row)).fold(offset[d], |sum, (&i, a)| sum + i as f64 * a)
        };
        spline.at(place, s)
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
    if spline.shape.contains(&0) {
        return evaluate(&spline, shape, output, |_, _, _| how.cval);
    }
    // An axis does not depend on the others.
    let places: Vec<Vec<Option<Around>>> = (0..ndim)
        .map(|d| {
            let place = |k| {
                let k = k as f64 + shift[d];
                spline.locate(
                    d,
                    if grid_mode {
                        (k + 0.5) * zoom[d] - 0.5
                    } else {
                        k * zoom[d]
                    },
                )
            };
            (0..shape[d]).map(place).collect()
        })
        .collect();
    evaluate(&spline, shape, output, |index, _, s| {
        for ((room, places), &k) in s.around.iter_mut().zip(&places).zip(index) {
            match places[k] {
                Some(a) => *room = a,
                None => return how.cval,
            }
        }
        spline.sum(s)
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
    let mut scratch = Scratch::new(input.ndim());
    let mut index = vec![0; shape.len()];
    let mut at = vec![0.0; input.ndim()];
    let mut values = Vec::with_capacity(shape.iter().product());
    for _ in 0..shape.iter().product::<usize>() {
        mapping(&index, &mut at)?;
        values.push(rounded(spline.at(|d| at[d], &mut scratch), output));
        step(&mut index, shape);
    }
    cast(values, shape, output)
}
