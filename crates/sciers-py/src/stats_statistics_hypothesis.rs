//! The hypothesis tests of `scipy.stats`.

use numers::Array;
use pyo3::prelude::*;
use sciers::stats::statistics::{
    self as stats, Alternative, Center, Combine, Ecdf, Exactness, Fit, Fitted, RankBy, Statistic,
    Test, Unconditional, Zeros,
};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Out<'py> = PyResult<Bound<'py, PyAny>>;

fn alternative(code: f64) -> Alternative {
    match code as u8 {
        1 => Alternative::Less,
        2 => Alternative::Greater,
        _ => Alternative::TwoSided,
    }
}

fn exactness(code: f64) -> Exactness {
    match code as u8 {
        1 => Exactness::Exact,
        2 => Exactness::Asymptotic,
        _ => Exactness::Auto,
    }
}

/// The test of that name with these numbers.
pub fn named(name: &str, p: &[f64]) -> Option<Box<dyn Statistic>> {
    let at = |i: usize| p.get(i).copied().unwrap_or(f64::NAN);
    let flag = |i: usize| p.get(i).is_some_and(|&v| v != 0.0);
    let alt = alternative(p.first().copied().unwrap_or(0.0));
    let center = || match at(0) as u8 {
        1 => Center::Mean,
        2 => Center::Trimmed(at(1)),
        _ => Center::Median,
    };
    let test: Box<dyn Statistic> = match name {
        "pearson" => Box::new(Test::Pearson {
            alternative: alt,
            eps: at(1),
        }),
        "spearman" => Box::new(Test::Spearman(alt)),
        "spearmanrho" => Box::new(Test::SpearmanRho(alt)),
        "kendall" => Box::new(Test::Kendall {
            alternative: alt,
            method: exactness(at(1)),
            tau_c: flag(2),
        }),
        "weightedtau" => Box::new(Test::WeightedTau {
            additive: flag(0),
            rank: match at(1) as u8 {
                1 => RankBy::First,
                2 => RankBy::Given,
                _ => RankBy::Both,
            },
            weights: p.get(2..)?.to_vec(),
        }),
        "chatterjee" => Box::new(Test::Chatterjee {
            continuous: flag(0),
        }),
        "linregress" => Box::new(Test::LinearRegression {
            alternative: alt,
            eps: at(1),
        }),
        "theil" => Box::new(Test::TheilSlopes {
            alpha: at(0),
            separate: flag(1),
        }),
        "siegel" => Box::new(Test::SiegelSlopes { separate: flag(0) }),
        "ttest_1samp" => Box::new(Test::TTestOne(alt)),
        "ttest" => Box::new(Test::TTest {
            alternative: alt,
            equal_var: flag(1),
            trim: at(2),
        }),
        "oneway" => Box::new(Test::OneWay { equal_var: flag(0) }),
        "alexandergovern" => Box::new(Test::AlexanderGovern),
        "mannwhitney" => Box::new(Test::MannWhitney {
            alternative: alt,
            correction: flag(1),
            method: exactness(at(2)),
        }),
        "ranksums" => Box::new(Test::RankSums(alt)),
        "wilcoxon" => Box::new(Test::Wilcoxon {
            alternative: alt,
            zeros: match at(1) as u8 {
                1 => Zeros::Pratt,
                2 => Zeros::Split,
                _ => Zeros::Wilcox,
            },
            correction: flag(2),
            method: exactness(at(3)),
        }),
        "kruskal" => Box::new(Test::Kruskal),
        "friedman" => Box::new(Test::Friedman),
        "brunnermunzel" => Box::new(Test::BrunnerMunzel {
            alternative: alt,
            normal: flag(1),
        }),
        "ansari" => Box::new(Test::AnsariBradley {
            alternative: alt,
            method: exactness(at(1)),
        }),
        "mood" => Box::new(Test::Mood(alt)),
        "levene" => Box::new(Test::Levene(center())),
        "fligner" => Box::new(Test::Fligner(center())),
        "bartlett" => Box::new(Test::Bartlett),
        "skewtest" => Box::new(Fit::Skewness(alt)),
        "kurtosistest" => Box::new(Fit::Kurtosis(alt)),
        "normaltest" => Box::new(Fit::Normality),
        "jarque_bera" => Box::new(Fit::JarqueBera),
        "shapiro" => Box::new(Fit::ShapiroWilk),
        "power_divergence" => Box::new(Fit::PowerDivergence {
            lambda: at(0),
            ddof: at(1),
            check: (!at(2).is_nan()).then(|| at(2)),
        }),
        "ks_1samp" => Box::new(Fit::KolmogorovSmirnov {
            alternative: alt,
            method: exactness(at(1)),
            twice: flag(2),
        }),
        "ks_2samp" => Box::new(Fit::Smirnov {
            alternative: alt,
            method: exactness(at(1)),
        }),
        "cramervonmises" => Box::new(Fit::CramerVonMises),
        "cramervonmises_2samp" => Box::new(Fit::CramerVonMisesTwo(exactness(at(0)))),
        "anderson_ksamp" => Box::new(Fit::AndersonDarling(match at(0) as u8 {
            1 => Ecdf::Right,
            2 => Ecdf::Continuous,
            _ => Ecdf::Midrank,
        })),
        "epps" => Box::new(Fit::EppsSingleton(p.to_vec())),
        "combine" => Box::new(Fit::CombinePvalues(match at(0) as u8 {
            1 => Combine::Pearson,
            2 => Combine::MudholkarGeorge,
            3 => Combine::Tippett,
            4 => Combine::Stouffer,
            _ => Combine::Fisher,
        })),
        "fdr" => Box::new(Fit::FalseDiscovery { dependent: flag(0) }),
        "quantile_test" => Box::new(Fit::Quantile(alt)),
        "quantile_interval" => Box::new(Fit::QuantileInterval {
            alternative: alt,
            confidence: at(1),
        }),
        _ => return None,
    };
    Some(test)
}

fn slices(arrays: &[Vec<f64>]) -> Vec<&[f64]> {
    arrays.iter().map(Vec::as_slice).collect()
}

#[pyfunction]
fn somers_d(table: Vec<Vec<f64>>, alternative_code: f64) -> (f64, f64) {
    let rows = table.len();
    stats::somers_d(&table.concat(), rows, alternative(alternative_code))
}

#[pyfunction]
fn page_trend(ranks: Vec<Vec<f64>>, predicted: Vec<f64>, exact: bool) -> Option<(f64, f64)> {
    stats::page_trend(&ranks.concat(), &predicted, exact)
}

/// `t` and the p-value of every column of `(mean1, std1, n1, mean2, std2, n2)`.
#[pyfunction]
fn t_from_stats(
    columns: Vec<Vec<f64>>,
    equal_var: bool,
    alternative_code: f64,
) -> (Vec<f64>, Vec<f64>) {
    let alt = alternative(alternative_code);
    (0..columns.first().map_or(0, Vec::len))
        .map(|i| {
            let v: Vec<f64> = columns.iter().map(|c| c[i]).collect();
            stats::t_test_from_stats([v[0], v[1], v[2]], [v[3], v[4], v[5]], equal_var, alt)
        })
        .unzip()
}

type Matrices = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

#[pyfunction]
fn tukey_hsd(py: Python<'_>, groups: Vec<Vec<f64>>, equal_var: bool) -> Matrices {
    py.detach(|| {
        let r = stats::tukey_hsd(&slices(&groups), equal_var);
        (r.difference, r.error, r.df, r.pvalue)
    })
}

#[pyfunction]
fn studentized_range_isf(py: Python<'_>, alpha: f64, k: usize, df: Vec<f64>) -> Vec<f64> {
    py.detach(|| {
        // The pairs of a table mostly share their degrees of freedom.
        let mut last = (f64::NAN, f64::NAN);
        df.iter()
            .map(|&df| {
                if df != last.0 {
                    last = (df, stats::studentized_range_isf(alpha, k, df));
                }
                last.1
            })
            .collect()
    })
}

type Comparisons = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64);

#[pyfunction]
fn dunnett(
    py: Python<'_>,
    groups: Vec<Vec<f64>>,
    control: Vec<f64>,
    alternative_code: f64,
) -> Comparisons {
    py.detach(|| {
        let r = stats::dunnett(&slices(&groups), &control, alternative(alternative_code));
        (
            r.statistic,
            r.pvalue,
            r.difference,
            r.error,
            r.lambda,
            r.df,
            r.std,
        )
    })
}

#[pyfunction]
fn dunnett_isf(
    py: Python<'_>,
    alpha: f64,
    lambda: Vec<f64>,
    df: f64,
    alternative_code: f64,
) -> f64 {
    py.detach(|| stats::dunnett_isf(alpha, &lambda, df, alternative(alternative_code)))
}

#[pyfunction]
fn chi2_contingency<'py>(
    py: Python<'py>,
    observed: Arg,
    correction: bool,
    lambda: f64,
) -> PyResult<(f64, f64, usize, Bound<'py, PyAny>)> {
    let r = py.detach(|| stats::chi2_contingency(&observed.0, correction, lambda));
    let r = r.map_err(|e| to_py(py, e))?;
    Ok((r.statistic, r.pvalue, r.dof, to_python(py, r.expected)?))
}

#[pyfunction]
fn expected_freq(py: Python<'_>, observed: Arg) -> Out<'_> {
    let r: Result<Array, _> = py.detach(|| stats::expected_frequencies(&observed.0));
    to_python(py, r.map_err(|e| to_py(py, e))?)
}

#[pyfunction]
fn fisher_exact(py: Python<'_>, table: [[u64; 2]; 2], alternative_code: f64) -> (f64, f64) {
    py.detach(|| stats::fisher_exact(table, alternative(alternative_code)))
}

/// `pooled` chooses Barnard's test; without it, Boschloo's.
#[pyfunction]
fn unconditional_exact(
    py: Python<'_>,
    table: [[u64; 2]; 2],
    pooled: Option<bool>,
    alternative_code: f64,
    points: usize,
) -> PyResult<(f64, f64)> {
    let test = pooled.map_or(Unconditional::Boschloo, |pooled| Unconditional::Barnard {
        pooled,
    });
    let r = py
        .detach(|| stats::unconditional_exact(table, test, alternative(alternative_code), points));
    r.map_err(|e| to_py(py, e))
}

#[pyfunction]
fn binomial_test(
    py: Python<'_>,
    k: Vec<f64>,
    n: Vec<f64>,
    p: Vec<f64>,
    alternative_code: f64,
) -> Vec<f64> {
    let alt = alternative(alternative_code);
    py.detach(|| {
        k.iter()
            .zip(&n)
            .zip(&p)
            .map(|((&k, &n), &p)| stats::binomial_test(k, n, p, alt))
            .collect()
    })
}

#[pyfunction]
fn proportion_interval(
    k: Vec<f64>,
    n: Vec<f64>,
    confidence: f64,
    alternative_code: f64,
    wilson: Option<bool>,
) -> (Vec<f64>, Vec<f64>) {
    let alt = alternative(alternative_code);
    k.iter()
        .zip(&n)
        .map(|(&k, &n)| stats::proportion_interval(k, n, confidence, alt, wilson))
        .unzip()
}

#[pyfunction]
fn poisson_means_test(
    py: Python<'_>,
    first: (f64, f64),
    second: (f64, f64),
    diff: f64,
    alternative_code: f64,
) -> Option<(f64, f64)> {
    py.detach(|| stats::poisson_means_test(first, second, diff, alternative(alternative_code)))
}

/// The statistic, the location, the scale, the critical values and their levels.
#[pyfunction]
fn anderson(
    py: Python<'_>,
    x: Vec<f64>,
    distribution: &str,
) -> (f64, f64, f64, Vec<f64>, Vec<f64>) {
    let distribution = match distribution {
        "expon" => Fitted::Exponential,
        "logistic" => Fitted::Logistic,
        "gumbel_r" => Fitted::GumbelRight,
        "gumbel_l" => Fitted::GumbelLeft,
        _ => Fitted::Normal,
    };
    py.detach(|| {
        let r = stats::anderson_darling_fitted(&x, distribution);
        (r.statistic, r.loc, r.scale, r.critical, r.levels)
    })
}

pub fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(anderson, m)?)?;
    m.add_function(wrap_pyfunction!(somers_d, m)?)?;
    m.add_function(wrap_pyfunction!(page_trend, m)?)?;
    m.add_function(wrap_pyfunction!(t_from_stats, m)?)?;
    m.add_function(wrap_pyfunction!(tukey_hsd, m)?)?;
    m.add_function(wrap_pyfunction!(studentized_range_isf, m)?)?;
    m.add_function(wrap_pyfunction!(dunnett, m)?)?;
    m.add_function(wrap_pyfunction!(dunnett_isf, m)?)?;
    m.add_function(wrap_pyfunction!(chi2_contingency, m)?)?;
    m.add_function(wrap_pyfunction!(expected_freq, m)?)?;
    m.add_function(wrap_pyfunction!(fisher_exact, m)?)?;
    m.add_function(wrap_pyfunction!(unconditional_exact, m)?)?;
    m.add_function(wrap_pyfunction!(binomial_test, m)?)?;
    m.add_function(wrap_pyfunction!(proportion_interval, m)?)?;
    m.add_function(wrap_pyfunction!(poisson_means_test, m)?)?;
    Ok(())
}
