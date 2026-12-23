//! Peaks of signals: the local maxima, how much they stand out and how wide they are, the
//! relative extrema, and the peaks found through a continuous wavelet transform.

use std::f64::consts::PI;

use numers::{Array, DType, Error, Order, Result};

use super::{indices, reals, vector};

/// The local maxima of `x` as `(midpoint, left edge, right edge)`. A flat top counts once, and
/// the first and last sample never do.
fn local_maxima(x: &[f64]) -> Vec<(usize, usize, usize)> {
    let mut found = Vec::new();
    let last = x.len().saturating_sub(1);
    let mut i = 1;
    while i < last {
        if x[i - 1] < x[i] {
            let mut ahead = i + 1;
            while ahead < last && x[ahead] == x[i] {
                ahead += 1;
            }
            if x[ahead] < x[i] {
                found.push((usize::midpoint(i, ahead - 1), i, ahead - 1));
                i = ahead;
            }
        }
        i += 1;
    }
    found
}

/// Which of the `peaks` stay when no two may be nearer than `distance` samples and the higher
/// ones are kept first. Of equally high peaks the last counts as higher.
fn select_by_distance(peaks: &[usize], x: &[f64], distance: f64) -> Vec<bool> {
    let distance = distance.ceil() as usize;
    let mut keep = vec![true; peaks.len()];
    let mut order: Vec<usize> = (0..peaks.len()).collect();
    order.sort_by(|&a, &b| x[peaks[a]].total_cmp(&x[peaks[b]]));
    for &j in order.iter().rev() {
        if !keep[j] {
            continue;
        }
        for k in (0..j).rev() {
            if peaks[j] - peaks[k] >= distance {
                break;
            }
            keep[k] = false;
        }
        for k in j + 1..peaks.len() {
            if peaks[k] - peaks[j] >= distance {
                break;
            }
            keep[k] = false;
        }
    }
    keep
}

/// Prominences with the left and right bases of the peaks.
type Prominences = (Vec<f64>, Vec<usize>, Vec<usize>);
/// Widths, the heights at which they are taken, and where these cross the signal.
type Widths = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

fn prominences(x: &[f64], peaks: &[usize], wlen: Option<usize>) -> Result<Prominences> {
    let mut out: Prominences = Default::default();
    for &peak in peaks {
        if peak >= x.len() {
            return Err(Error::Value(format!(
                "peak {peak} is not a valid index for `x`"
            )));
        }
        let (mut low, mut high) = (0, x.len() - 1);
        if let Some(half) = wlen.filter(|&w| w >= 2).map(|w| w / 2) {
            low = peak.saturating_sub(half);
            high = peak.saturating_add(half).min(high);
        }
        // The lowest sample on each side before the signal rises above the peak.
        let base = |side: &mut dyn Iterator<Item = usize>| {
            let (mut min, mut at) = (x[peak], peak);
            for i in side {
                // Also stops at a NaN.
                if !matches!(x[i].partial_cmp(&x[peak]), Some(o) if o.is_le()) {
                    break;
                }
                if x[i] < min {
                    (min, at) = (x[i], i);
                }
            }
            (min, at)
        };
        let (left, left_at) = base(&mut (low..=peak).rev());
        let (right, right_at) = base(&mut (peak..=high));
        out.0.push(x[peak] - left.max(right));
        out.1.push(left_at);
        out.2.push(right_at);
    }
    Ok(out)
}

fn widths(
    x: &[f64],
    peaks: &[usize],
    rel_height: f64,
    (prominences, left, right): (&[f64], &[usize], &[usize]),
) -> Result<Widths> {
    if rel_height < 0.0 {
        return Err(Error::Value(
            "`rel_height` must be greater or equal to 0.0".into(),
        ));
    }
    let n = peaks.len();
    if prominences.len() != n || left.len() != n || right.len() != n {
        return Err(Error::Value(
            "arrays in `prominence_data` must have the same shape as `peaks`".into(),
        ));
    }
    let mut out: Widths = Default::default();
    for p in 0..n {
        let (low, peak, high) = (left[p], peaks[p], right[p]);
        if !(low <= peak && peak <= high && high < x.len()) {
            return Err(Error::Value(format!(
                "prominence data is invalid for peak {peak}"
            )));
        }
        let height = x[peak] - prominences[p] * rel_height;
        let mut i = peak;
        while low < i && height < x[i] {
            i -= 1;
        }
        let mut from = i as f64;
        if x[i] < height && x[i + 1] != x[i] {
            from += (height - x[i]) / (x[i + 1] - x[i]);
        }
        let mut i = peak;
        while i < high && height < x[i] {
            i += 1;
        }
        let mut to = i as f64;
        if x[i] < height && x[i - 1] != x[i] {
            to -= (height - x[i]) / (x[i - 1] - x[i]);
        }
        out.0.push(to - from);
        out.1.push(height);
        out.2.push(from);
        out.3.push(to);
    }
    Ok(out)
}

fn floats(data: Vec<f64>) -> Result<Array> {
    let n = data.len();
    Array::from_vec(data, &[n])
}

/// `scipy.signal.peak_prominences`: the prominences of the `peaks` of `x`, and their left and
/// right bases. `wlen` limits the search to a window of that length around each peak.
pub fn peak_prominences(
    x: &Array,
    peaks: &[usize],
    wlen: Option<usize>,
) -> Result<(Array, Array, Array)> {
    let (p, left, right) = prominences(&vector(x)?, peaks, wlen)?;
    Ok((floats(p)?, indices(left)?, indices(right)?))
}

/// `scipy.signal.peak_widths`: the widths of the `peaks` of `x` at `rel_height` of their
/// prominences below them, those heights, and where on the left and right the signal crosses
/// them. `prominence_data` is what [`peak_prominences`] gives, computed here if `None`.
pub fn peak_widths(
    x: &Array,
    peaks: &[usize],
    rel_height: f64,
    prominence_data: Option<(&[f64], &[usize], &[usize])>,
    wlen: Option<usize>,
) -> Result<(Array, Array, Array, Array)> {
    let x = vector(x)?;
    let (w, h, from, to) = match prominence_data {
        Some(data) => widths(&x, peaks, rel_height, data)?,
        None => {
            let (p, l, r) = prominences(&x, peaks, wlen)?;
            widths(&x, peaks, rel_height, (&p, &l, &r))?
        }
    };
    Ok((floats(w)?, floats(h)?, floats(from)?, floats(to)?))
}

/// The bounds of a property of peaks, both included. Each is a number, or has one value per
/// sample of the signal.
#[derive(Clone, Debug, Default)]
pub struct Interval {
    pub min: Option<Array>,
    pub max: Option<Array>,
}

/// The conditions of [`find_peaks`]. A condition that is set also gives its properties.
#[derive(Clone, Debug)]
pub struct PeakConditions {
    pub height: Option<Interval>,
    pub threshold: Option<Interval>,
    /// The least number of samples between two peaks, at least 1.
    pub distance: Option<f64>,
    pub prominence: Option<Interval>,
    pub width: Option<Interval>,
    pub wlen: Option<usize>,
    pub rel_height: f64,
    pub plateau_size: Option<Interval>,
}

impl Default for PeakConditions {
    fn default() -> Self {
        Self {
            height: None,
            threshold: None,
            distance: None,
            prominence: None,
            width: None,
            wlen: None,
            rel_height: 0.5,
            plateau_size: None,
        }
    }
}

/// What [`find_peaks`] finds.
#[derive(Debug)]
pub struct Peaks {
    pub peaks: Array,
    /// The properties of the peaks under SciPy's names, in SciPy's order.
    pub properties: Vec<(&'static str, Array)>,
    /// Whether some peak had a prominence of 0, of which SciPy warns.
    pub zero_prominence: bool,
    /// Whether some peak had a width of 0.
    pub zero_width: bool,
}

enum Column {
    Float(Vec<f64>),
    Index(Vec<usize>),
}

struct Found {
    peaks: Vec<usize>,
    properties: Vec<(&'static str, Column)>,
}

impl Found {
    fn retain(&mut self, keep: &[bool]) {
        fn retain<T>(v: &mut Vec<T>, keep: &[bool]) {
            let mut keep = keep.iter();
            v.retain(|_| *keep.next().expect("one flag per peak"));
        }
        retain(&mut self.peaks, keep);
        for (_, column) in &mut self.properties {
            match column {
                Column::Float(v) => retain(v, keep),
                Column::Index(v) => retain(v, keep),
            }
        }
    }

    /// Adds the column `name`, and keeps the peaks whose `values` are within `interval`.
    fn select(
        &mut self,
        interval: &Interval,
        samples: usize,
        values: impl Fn(usize) -> (f64, f64),
    ) -> Result<()> {
        let bound = |b: &Option<Array>| -> Result<Option<Vec<f64>>> {
            let Some(b) = b else { return Ok(None) };
            if b.len() != 1 && b.len() != samples {
                return Err(Error::Value(
                    "array size of interval border must match x".into(),
                ));
            }
            reals(b).map(Some)
        };
        let (min, max) = (bound(&interval.min)?, bound(&interval.max)?);
        let at = |b: &[f64], peak: usize| b[if b.len() == 1 { 0 } else { peak }];
        let keep: Vec<bool> = self
            .peaks
            .iter()
            .enumerate()
            .map(|(i, &peak)| {
                let (least, most) = values(i);
                min.as_ref().is_none_or(|b| at(b, peak) <= least)
                    && max.as_ref().is_none_or(|b| most <= at(b, peak))
            })
            .collect();
        self.retain(&keep);
        Ok(())
    }
}

/// `scipy.signal.find_peaks`: the local maxima of the 1-dimensional `x` that meet the
/// conditions.
///
/// ```
/// use sciers::{Array, signal};
///
/// let x = Array::from_vec(vec![0.0_f64, 2.0, 0.0, 1.0, 0.0], &[5])?;
/// let found = signal::find_peaks(&x, &Default::default())?;
/// assert_eq!(found.peaks.to_vec::<i64>(), Some(vec![1, 3]));
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn find_peaks(x: &Array, conditions: &PeakConditions) -> Result<Peaks> {
    let c = conditions;
    let x = vector(x)?;
    let n = x.len();
    if c.distance.is_some_and(|d| d < 1.0) {
        return Err(Error::Value(
            "`distance` must be greater or equal to 1".into(),
        ));
    }
    let maxima = local_maxima(&x);
    let mut found = Found {
        peaks: maxima.iter().map(|m| m.0).collect(),
        properties: Vec::new(),
    };
    let (mut zero_prominence, mut zero_width) = (false, false);

    if let Some(interval) = &c.plateau_size {
        let size: Vec<usize> = maxima.iter().map(|m| m.2 - m.1 + 1).collect();
        found.properties = vec![
            ("plateau_sizes", Column::Index(size.clone())),
            (
                "left_edges",
                Column::Index(maxima.iter().map(|m| m.1).collect()),
            ),
            (
                "right_edges",
                Column::Index(maxima.iter().map(|m| m.2).collect()),
            ),
        ];
        found.select(interval, n, |i| (size[i] as f64, size[i] as f64))?;
    }
    if let Some(interval) = &c.height {
        let height: Vec<f64> = found.peaks.iter().map(|&p| x[p]).collect();
        found
            .properties
            .push(("peak_heights", Column::Float(height.clone())));
        found.select(interval, n, |i| (height[i], height[i]))?;
    }
    if let Some(interval) = &c.threshold {
        // A peak is never the first or the last sample.
        let left: Vec<f64> = found.peaks.iter().map(|&p| x[p] - x[p - 1]).collect();
        let right: Vec<f64> = found.peaks.iter().map(|&p| x[p] - x[p + 1]).collect();
        found
            .properties
            .push(("left_thresholds", Column::Float(left.clone())));
        found
            .properties
            .push(("right_thresholds", Column::Float(right.clone())));
        found.select(interval, n, |i| {
            (left[i].min(right[i]), left[i].max(right[i]))
        })?;
    }
    if let Some(distance) = c.distance {
        let keep = select_by_distance(&found.peaks, &x, distance);
        found.retain(&keep);
    }
    if c.prominence.is_some() || c.width.is_some() {
        let (p, left, right) = prominences(&x, &found.peaks, c.wlen)?;
        zero_prominence = p.contains(&0.0);
        found.properties.extend([
            ("prominences", Column::Float(p.clone())),
            ("left_bases", Column::Index(left.clone())),
            ("right_bases", Column::Index(right.clone())),
        ]);
        let before = found.peaks.clone();
        if let Some(interval) = &c.prominence {
            found.select(interval, n, |i| (p[i], p[i]))?;
        }
        if let Some(interval) = &c.width {
            // The prominences of the peaks that are left.
            let kept: Vec<usize> = found
                .peaks
                .iter()
                .map(|peak| before.binary_search(peak).expect("kept from these"))
                .collect();
            let p: Vec<f64> = kept.iter().map(|&i| p[i]).collect();
            let left: Vec<usize> = kept.iter().map(|&i| left[i]).collect();
            let right: Vec<usize> = kept.iter().map(|&i| right[i]).collect();
            let (w, height, from, to) =
                widths(&x, &found.peaks, c.rel_height, (&p, &left, &right))?;
            zero_width = w.contains(&0.0);
            found.properties.extend([
                ("widths", Column::Float(w.clone())),
                ("width_heights", Column::Float(height)),
                ("left_ips", Column::Float(from)),
                ("right_ips", Column::Float(to)),
            ]);
            found.select(interval, n, |i| (w[i], w[i]))?;
        }
    }

    let properties = found
        .properties
        .into_iter()
        .map(|(name, column)| {
            let array = match column {
                Column::Float(v) => floats(v),
                Column::Index(v) => indices(v),
            };
            Ok((name, array?))
        })
        .collect::<Result<_>>()?;
    Ok(Peaks {
        peaks: indices(found.peaks)?,
        properties,
        zero_prominence,
        zero_width,
    })
}

/// `scipy.signal.argrelextrema`: the positions of the elements for which `comparator` holds
/// against all `order` neighbours on both sides along `axis`, one array of indices per axis.
///
/// `comparator` takes the data and the data shifted, and gives an array of booleans. Past the
/// ends, the first and last elements repeat, or with `wrap` the data goes round.
pub fn argrelextrema(
    data: &Array,
    mut comparator: impl FnMut(&Array, &Array) -> Result<Array>,
    axis: isize,
    order: usize,
    wrap: bool,
) -> Result<Vec<Array>> {
    if order < 1 {
        return Err(Error::Value("Order must be an int >= 1".into()));
    }
    let ndim = data.ndim();
    let at = if axis < 0 { axis + ndim as isize } else { axis };
    if at < 0 || at as usize >= ndim {
        return Err(Error::AxisOutOfRange {
            axis: at.unsigned_abs(),
            ndim,
        });
    }
    let n = data.shape()[at as usize] as i64;
    let take = |shift: i64| {
        let index = |i: i64| match wrap {
            true => (i + shift).rem_euclid(n),
            false => i.saturating_add(shift).clamp(0, n - 1),
        };
        let index: Vec<i64> = (0..n).map(index).collect();
        data.take(&Array::from_vec(index, &[n as usize])?, Some(at))
    };
    let main = take(0)?;
    let mut found = vec![1_u8; data.len()];
    let shifts = i64::try_from(order).unwrap_or(i64::MAX);
    for shift in 1..=shifts {
        for side in [shift, -shift] {
            // Anything but zero is true.
            let holds = comparator(&main, &take(side)?)?.astype(DType::Bool)?;
            let holds = holds.broadcast_to(data.shape())?.astype(DType::U8)?;
            let holds = holds.copy(Order::C).to_vec::<u8>().expect("bytes");
            found.iter_mut().zip(holds).for_each(|(f, h)| *f &= h);
        }
        if !found.contains(&1) {
            break;
        }
    }
    Array::from_vec(found, data.shape())?.nonzero()
}

/// The comparison of [`argrelmax`] and [`argrelmin`].
fn compare(holds: fn(f64, f64) -> bool) -> impl FnMut(&Array, &Array) -> Result<Array> {
    move |a, b| {
        let (x, y) = (reals(a)?, reals(b)?);
        let out: Vec<u8> = x
            .into_iter()
            .zip(y)
            .map(|(x, y)| u8::from(holds(x, y)))
            .collect();
        Array::from_vec(out, a.shape())
    }
}

/// `scipy.signal.argrelmax`: the strict relative maxima, as [`argrelextrema`].
pub fn argrelmax(data: &Array, axis: isize, order: usize, wrap: bool) -> Result<Vec<Array>> {
    argrelextrema(data, compare(|x, y| x > y), axis, order, wrap)
}

/// `scipy.signal.argrelmin`: the strict relative minima, as [`argrelextrema`].
pub fn argrelmin(data: &Array, axis: isize, order: usize, wrap: bool) -> Result<Vec<Array>> {
    argrelextrema(data, compare(|x, y| x < y), axis, order, wrap)
}

/// The Ricker ("Mexican hat") wavelet of width `a` on `points` samples.
pub fn ricker(points: f64, a: f64) -> Result<Array> {
    let scale = 2.0 / ((3.0 * a).sqrt() * PI.powf(0.25));
    let count = points.ceil().max(0.0) as usize;
    let out = (0..count).map(|i| {
        let x = i as f64 - (points - 1.0) / 2.0;
        scale * (1.0 - x * x / (a * a)) * (-(x * x) / (2.0 * a * a)).exp()
    });
    floats(out.collect())
}

/// The middle part, as long as `x`, of the full convolution of `x` with `w`.
// ponytail: direct sums; use the convolve of the module once it is here.
fn convolve_same(x: &[f64], w: &[f64]) -> Vec<f64> {
    let start = w.len().saturating_sub(1) / 2;
    (start..start + x.len())
        .map(|k| {
            let low = (k + 1).saturating_sub(w.len());
            let high = k.min(x.len() - 1);
            (low..=high).map(|i| x[i] * w[k - i]).sum()
        })
        .collect()
}

/// The options of [`find_peaks_cwt`], `None` for SciPy's defaults.
#[derive(Clone, Debug)]
pub struct CwtPeaks {
    pub max_distances: Option<Vec<f64>>,
    pub gap_thresh: Option<f64>,
    pub min_length: Option<f64>,
    pub min_snr: f64,
    pub noise_perc: f64,
    pub window_size: Option<f64>,
}

impl Default for CwtPeaks {
    fn default() -> Self {
        Self {
            max_distances: None,
            gap_thresh: None,
            min_length: None,
            min_snr: 1.0,
            noise_perc: 10.0,
            window_size: None,
        }
    }
}

/// A chain of relative maxima through the rows of the transform.
struct Ridge {
    rows: Vec<usize>,
    cols: Vec<usize>,
    gap: usize,
}

fn ridge_lines(cwt: &[Vec<f64>], max_distances: &[f64], gap_thresh: f64) -> Result<Vec<Ridge>> {
    if max_distances.len() < cwt.len() {
        return Err(Error::Value(
            "Max_distances must have at least as many rows as matr".into(),
        ));
    }
    let maxima = |row: &[f64]| -> Vec<usize> {
        let n = row.len();
        (0..n)
            .filter(|&i| row[i] > row[(i + 1).min(n - 1)] && row[i] > row[i.saturating_sub(1)])
            .collect()
    };
    let maxima: Vec<Vec<usize>> = cwt.iter().map(|row| maxima(row)).collect();
    let Some(start) = maxima.iter().rposition(|m| !m.is_empty()) else {
        return Ok(Vec::new());
    };
    let new = |row, col| Ridge {
        rows: vec![row],
        cols: vec![col],
        gap: 0,
    };
    let mut lines: Vec<Ridge> = maxima[start].iter().map(|&c| new(start, c)).collect();
    let mut done = Vec::new();
    for row in (0..start).rev() {
        lines.iter_mut().for_each(|line| line.gap += 1);
        let last: Vec<usize> = lines.iter().map(|l| l.cols[l.cols.len() - 1]).collect();
        for &col in &maxima[row] {
            let closest = (0..last.len()).min_by_key(|&i| col.abs_diff(last[i]));
            match closest.filter(|&i| col.abs_diff(last[i]) as f64 <= max_distances[row]) {
                Some(i) => {
                    lines[i].cols.push(col);
                    lines[i].rows.push(row);
                    lines[i].gap = 0;
                }
                None => lines.push(new(row, col)),
            }
        }
        for i in (0..lines.len()).rev() {
            if lines[i].gap as f64 > gap_thresh {
                done.push(lines.remove(i));
            }
        }
    }
    done.extend(lines);
    Ok(done)
}

/// The `per` percentile of `data`, linear between the samples.
fn percentile(data: &[f64], per: f64) -> f64 {
    if data.is_empty() {
        return f64::NAN;
    }
    let mut sorted = data.to_vec();
    sorted.sort_by(f64::total_cmp);
    let at = per / 100.0 * (sorted.len() - 1) as f64;
    let i = at as usize;
    if i as f64 == at {
        sorted[i]
    } else {
        let j = i + 1;
        sorted[i] * (j as f64 - at) + sorted[j] * (at - i as f64)
    }
}

/// `scipy.signal.find_peaks_cwt`: the peaks of the 1-dimensional `vector` that show through a
/// continuous wavelet transform at enough of the `widths`.
///
/// `wavelet` takes a number of points and a width; [`ricker`] is SciPy's default.
pub fn find_peaks_cwt(
    vector_: &Array,
    widths: &[f64],
    mut wavelet: impl FnMut(f64, f64) -> Result<Array>,
    options: &CwtPeaks,
) -> Result<Array> {
    let data = vector(vector_)?;
    let first = *widths.first().ok_or(Error::Empty)?;
    if !(0.0..=100.0).contains(&options.noise_perc) {
        return Err(Error::Value(
            "percentile must be in the range [0, 100]".into(),
        ));
    }
    let n = data.len();
    let mut cwt = Vec::with_capacity(widths.len());
    for &width in widths {
        let points = (10.0 * width).min(n as f64);
        let mut w = vector(&wavelet(points, width)?)?;
        w.reverse();
        if w.is_empty() || n == 0 {
            return Err(Error::Value("the wavelet or the data is empty".into()));
        }
        cwt.push(convolve_same(&data, &w));
    }
    let quarters: Vec<f64> = widths.iter().map(|w| w / 4.0).collect();
    let max_distances = options.max_distances.as_deref().unwrap_or(&quarters);
    let gap_thresh = options.gap_thresh.unwrap_or(first.ceil());
    let lines = ridge_lines(&cwt, max_distances, gap_thresh)?;

    let min_length = options
        .min_length
        .unwrap_or((cwt.len() as f64 / 4.0).ceil());
    let window = options.window_size.unwrap_or((n as f64 / 20.0).ceil()) as usize;
    let (half, odd) = (window / 2, window % 2);
    let noise: Vec<f64> = (0..n)
        .map(|i| {
            let from = i.saturating_sub(half);
            let to = i.saturating_add(half + odd).min(n);
            percentile(&cwt[0][from..to.max(from)], options.noise_perc)
        })
        .collect();
    let mut peaks: Vec<usize> = lines
        .iter()
        .filter_map(|line| {
            // The maximum of the line at its smallest width.
            let low = (0..line.rows.len()).min_by_key(|&i| line.rows[i])?;
            let (row, col) = (line.rows[low], line.cols[low]);
            let snr = (cwt[row][col] / noise[col]).abs();
            let long = line.rows.len() as f64 >= min_length;
            // A NaN ratio passes, as in SciPy.
            (long && !matches!(snr.partial_cmp(&options.min_snr), Some(o) if o.is_lt()))
                .then_some(col)
        })
        .collect();
    peaks.sort_unstable();
    indices(peaks)
}
