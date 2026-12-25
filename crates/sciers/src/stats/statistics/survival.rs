//! Data of times to an event, of which some are censored: the event had not happened yet.

/// The empirical distribution of times to an event, at each of the distinct times.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Survival {
    /// The distinct times, sorted, of events and of censoring.
    pub times: Vec<f64>,
    /// The probability of the event up to and at each time.
    pub cdf: Vec<f64>,
    /// The probability of no event up to and at each time: the Kaplan-Meier estimate.
    pub sf: Vec<f64>,
    /// How many were at risk just before each time.
    pub at_risk: Vec<u64>,
    /// How many events happened at each time.
    pub events: Vec<u64>,
}

/// The [`Survival`] of the times `events` at which the event was observed and the times
/// `censored` at which observation ended before it. Neither may hold NaN.
///
/// ```
/// let s = sciers::stats::statistics::survival(&[1.0, 2.0], &[1.5]);
/// assert_eq!(s.times, [1.0, 1.5, 2.0]);
/// assert_eq!(s.at_risk, [3, 2, 1]);
/// assert_eq!(s.sf, [2.0 / 3.0, 2.0 / 3.0, 0.0]);
/// ```
#[must_use]
pub fn survival(events: &[f64], censored: &[f64]) -> Survival {
    let mut all: Vec<(f64, bool)> = events
        .iter()
        .map(|&t| (t, true))
        .chain(censored.iter().map(|&t| (t, false)))
        .collect();
    all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let n = all.len();
    let mut out = Survival::default();
    let (mut at_risk, mut happened, mut product) = (n as u64, 0u64, 1.0);
    let mut rest = &all[..];
    while let Some(&(time, _)) = rest.first() {
        let tied = rest.iter().take_while(|v| v.0 == time).count();
        let deaths = rest[..tied].iter().filter(|v| v.1).count() as u64;
        happened += deaths;
        // Without censoring the fraction of events is exact; with it, the product is taken.
        let (cdf, sf) = if censored.is_empty() {
            let cdf = happened as f64 / n as f64;
            (cdf, 1.0 - cdf)
        } else {
            product *= (at_risk - deaths) as f64 / at_risk as f64;
            (1.0 - product, product)
        };
        out.times.push(time);
        out.cdf.push(cdf);
        out.sf.push(sf);
        out.at_risk.push(at_risk);
        out.events.push(deaths);
        at_risk -= tied as u64;
        rest = &rest[tied..];
    }
    out
}

/// The statistic of the log-rank test that two samples of times have the same distribution,
/// normal in the limit: negative if the events of `x` come later than those of `y`.
///
/// `x` and `y` are each the times of events and the times of censoring. The statistic is NaN
/// if no time has events while more than one is at risk.
#[must_use]
pub fn logrank(x: (&[f64], &[f64]), y: (&[f64], &[f64])) -> f64 {
    let both = survival(&[x.0, y.0].concat(), &[x.1, y.1].concat());
    let of_x = survival(x.0, x.1);
    let (mut variance, mut expected, mut i) = (0.0, 0.0, 0);
    for ((&time, &n), &d) in both.times.iter().zip(&both.at_risk).zip(&both.events) {
        if d == 0 {
            continue;
        }
        while of_x.times.get(i).is_some_and(|&t| t < time) {
            i += 1;
        }
        let in_x = of_x.at_risk.get(i).map_or(0.0, |&v| v as f64);
        let (n, d) = (n as f64, d as f64);
        expected += in_x * (d / n);
        if n > 1.0 {
            variance += in_x * (n - in_x) * d * (n - d) / (n * n * (n - 1.0));
        }
    }
    (x.0.len() as f64 - expected) / variance.sqrt()
}
