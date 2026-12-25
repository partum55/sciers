//! The distributions of `stats` from Rust alone.

use sciers::Array;
use sciers::stats::distributions::{
    Binom, Continuous, Discrete, Gamma, NcHypergeomFisher, NcHypergeomWallenius, Norm, Poisson,
    TruncNorm, Zipfian, function,
};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
}

#[test]
fn quantiles_invert() {
    for q in [1e-10, 0.1, 0.5, 0.9, 1.0 - 1e-10] {
        assert!(close(Gamma { a: 3.5 }.cdf(Gamma { a: 3.5 }.ppf(q)), q));
        assert!(close(Norm.sf(Norm.isf(q)), q));
        // Near an end of the support, the quantile has fewer digits than the probability.
        let t = TruncNorm { a: -1.0, b: 4.0 };
        assert!((t.cdf(t.ppf(q)) - q).abs() < 1e-14);
        let k = Poisson { mu: 40.0 }.ppf(q);
        assert!(Poisson { mu: 40.0 }.cdf(k) >= q && Poisson { mu: 40.0 }.cdf(k - 1.0) < q);
    }
}

#[test]
fn outside_the_domain_and_the_support() {
    assert!(Gamma { a: -1.0 }.cdf(1.0).is_nan());
    assert!(Norm.pdf(f64::NAN).is_nan());
    assert_eq!(Gamma { a: 2.0 }.cdf(-1.0), 0.0);
    assert_eq!(Binom { n: 3.0, p: 0.5 }.pmf(1.5), 0.0);
    assert_eq!(Binom { n: 3.0, p: 0.5 }.ppf(0.0), -1.0);
    // Parameters for which a search or a sum could go on for ever.
    for huge in [1e18, 1e300, f64::INFINITY] {
        let _ = Poisson { mu: huge }.ppf(0.5);
        let _ = Binom { n: huge, p: 0.3 }.ppf(0.5);
        let _ = Zipfian { a: huge, n: 1e9 }.stats();
    }
}

#[test]
fn hypergeometric_ones_sum_to_one() {
    let fisher = NcHypergeomFisher {
        total: 60.0,
        good: 25.0,
        draws: 30.0,
        odds: 2.5,
    };
    let wallenius = NcHypergeomWallenius {
        total: 60.0,
        good: 25.0,
        draws: 30.0,
        odds: 2.5,
    };
    for sum in [
        (0..=25).map(|k| fisher.pmf(f64::from(k))).sum::<f64>(),
        (0..=25).map(|k| wallenius.pmf(f64::from(k))).sum::<f64>(),
    ] {
        assert!(close(sum, 1.0), "{sum}");
    }
    assert!(close(fisher.cdf(10.0) + fisher.sf(10.0), 1.0));
}

#[test]
fn by_name_on_arrays() {
    let k = Array::from_vec(vec![0.0_f64, 1.0, 2.0], &[3]).unwrap();
    let n = Array::from_vec(vec![2.0_f64], &[1]).unwrap();
    let p = Array::from_vec(vec![0.5_f64], &[1]).unwrap();
    let pmf = function("binom", "pmf")
        .unwrap()
        .call(&[&k, &n, &p])
        .unwrap();
    assert_eq!(pmf.to_vec::<f64>(), Some(vec![0.25, 0.5, 0.25]));
    assert!(function("binom", "nothing").is_none());
    assert!(function("nothing", "pmf").is_none());
}
