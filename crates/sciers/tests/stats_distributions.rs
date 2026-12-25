//! The distributions of `stats` from Rust alone.

use sciers::Array;
use sciers::stats::distributions::multivariate::{
    bivariate_normal_upper, normal_probability, patefield, unit_diagonal,
};
use sciers::stats::distributions::sampling::{Hinv, Inverted, Pinv};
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

#[test]
fn normal_boxes() {
    // Correlations of 1/2: the orthant has probability 1 / (n + 1).
    for n in [2, 3, 5] {
        let cov: Vec<f64> = (0..n * n)
            .map(|i| if i % (n + 1) == 0 { 1.0 } else { 0.5 })
            .collect();
        let mut seed = 0.0f64;
        let mut uniforms = |out: &mut [f64]| {
            out.iter_mut().for_each(|x| {
                seed = (seed + 0.618_033_988_749_895).fract();
                *x = seed;
            });
            true
        };
        let (low, high) = (vec![f64::NEG_INFINITY; n], vec![0.0; n]);
        let (p, _) = normal_probability(&cov, &low, &high, 1e-5, 1_000_000, &mut uniforms).unwrap();
        assert!((p - 1.0 / (n + 1) as f64).abs() < 3e-5, "{n}: {p}");
        let stop = &mut |_: &mut [f64]| false;
        assert_eq!(
            normal_probability(&cov, &low, &high, 0.0, 1000, stop).is_err(),
            n > 2
        );
    }
    assert!((bivariate_normal_upper(0.0, 0.0, 1.0) - 0.5).abs() < 1e-15);
    assert!(bivariate_normal_upper(f64::NAN, 0.0, 0.5).is_nan());
}

#[test]
fn tables_and_correlations() {
    let mut seed = 0.0f64;
    let mut uniform = || {
        seed = (seed + 0.618_033_988_749_895).fract();
        seed
    };
    let (rows, columns) = ([10, 0, 7], [4, 4, 0, 9]);
    let mut table = [0i64; 12];
    for _ in 0..100 {
        patefield(&rows, &columns, &mut uniform, &mut table).unwrap();
        for (i, &r) in rows.iter().enumerate() {
            assert_eq!(table[i * 4..i * 4 + 4].iter().sum::<i64>(), r);
        }
        for (j, &c) in columns.iter().enumerate() {
            assert_eq!((0..3).map(|i| table[i * 4 + j]).sum::<i64>(), c);
        }
        assert!(table.iter().all(|&x| x >= 0));
    }
    assert!(patefield(&[1], &[2], &mut uniform, &mut [0]).is_err());

    let mut m = [1.5, 0.2, 0.2, 0.5];
    unit_diagonal(&mut m, 2);
    assert!((m[0] - 1.0).abs() < 1e-15 && (m[3] - 1.0).abs() < 1e-15);
    assert!((m[1] - m[2]).abs() < 1e-15);
}

#[test]
fn generators_invert_the_exponential_distribution() -> sciers::Result<()> {
    let mut pdf = |x: f64| Ok(if x < 0.0 { 0.0 } else { (-x).exp() });
    let mut cdf = |x: f64| Ok(if x < 0.0 { 0.0 } else { -(-x).exp_m1() });
    let domain = (0.0, f64::INFINITY);
    let pinv = Pinv::new(&mut pdf, domain, 1.0, 5, 1e-10)?;
    let of = Inverted {
        cdf: &mut cdf,
        pdf: Some(&mut pdf),
        dpdf: None,
    };
    let hinv = Hinv::new(of, domain, 3, 1e-12, &[], 100_000)?;
    for u in [1e-6, 0.3, 0.5, 0.999] {
        assert!((-(-pinv.ppf(u)).exp_m1() - u).abs() < 1e-10);
        assert!((-(-hinv.ppf(u)).exp_m1() - u).abs() < 1e-12);
    }
    Ok(())
}
