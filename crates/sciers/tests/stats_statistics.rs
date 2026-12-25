//! `sciers::stats::statistics` from Rust alone.

use sciers::Array;
use sciers::stats::statistics::{
    Alternative, Fit, Method, NanPolicy, SMALL, Sobol, Summary, Test, Ties, cdf_distance,
    chi2_contingency, dunnett, fisher_exact, graph_correlation, reduce, survival, tukey_hsd,
    yeojohnson,
};

fn column(values: &[f64]) -> Array {
    Array::from_vec(values.to_vec(), &[values.len()]).unwrap()
}

fn one(statistic: Summary, values: &[f64]) -> Vec<f64> {
    let a = column(values);
    let found = reduce(&statistic, &[&a], &[], None, NanPolicy::Propagate).unwrap();
    found.values.to_vec::<f64>().unwrap()
}

#[test]
fn summaries() {
    let x = [4.0, 1.0, 3.0, 2.0, 100.0];
    assert_eq!(one(Summary::Median, &x), [3.0]);
    assert_eq!(one(Summary::TrimMean(0.2), &x), [3.0]);
    assert_eq!(one(Summary::Mode, &x), [1.0, 1.0]);
    assert_eq!(
        one(Summary::Rank(Ties::Average), &[2.0, 1.0, 2.0]),
        [2.5, 1.0, 2.5]
    );
    let range = Summary::Range {
        low: 0.25,
        high: 0.75,
        method: Method::Linear,
    };
    assert_eq!(one(range, &x), [2.0]);
}

#[test]
fn along_an_axis_and_without_values() {
    let a = Array::from_vec(vec![1.0_f64, 2.0, f64::NAN, 4.0], &[2, 2]).unwrap();
    let found = reduce(&Summary::Median, &[&a], &[], Some(&[1]), NanPolicy::Omit).unwrap();
    assert_eq!(found.values.to_vec::<f64>(), Some(vec![1.5, 4.0]));
    let nothing = column(&[]);
    let found = reduce(
        &Summary::Median,
        &[&nothing],
        &[],
        None,
        NanPolicy::Propagate,
    )
    .unwrap();
    assert!(found.values.to_vec::<f64>().unwrap()[0].is_nan());
    assert_eq!(found.flags & SMALL, SMALL);
    assert!(reduce(&Summary::Median, &[&a], &[], Some(&[2]), NanPolicy::Omit).is_err());
    assert!(reduce(&Summary::Median, &[&a], &[], None, NanPolicy::Raise).is_err());
}

#[test]
fn distances_and_transformations() {
    let distance = cdf_distance(1.0, &[0.0, 1.0], &[2.0, 3.0], None, None).unwrap();
    assert_eq!(distance, 2.0);
    let same = yeojohnson(&column(&[-1.5, 0.0, 2.0]), 1.0, f64::EPSILON).unwrap();
    for (found, x) in same.to_vec::<f64>().unwrap().iter().zip([-1.5, 0.0, 2.0]) {
        assert!((found - x).abs() < 1e-14);
    }
}

#[test]
fn tests_of_hypotheses() {
    let near = |a: f64, b: f64| assert!((a - b).abs() <= 1e-10 * b.abs(), "{a} {b}");
    let (x, y) = (column(&[1.0, 2.0, 3.0]), column(&[4.0, 5.0, 6.0]));
    // Every one of the first is below every one of the second: one of 20 equally likely choices.
    let test = Test::MannWhitney {
        alternative: Alternative::TwoSided,
        correction: true,
        method: sciers::stats::statistics::Exactness::Auto,
    };
    let found = reduce(&test, &[&x, &y], &[], None, NanPolicy::Propagate).unwrap();
    let values = found.values.to_vec::<f64>().unwrap();
    assert_eq!(values[0], 0.0);
    near(values[1], 0.1);

    // The sum of three squares of standard normal deviates, at 3.
    let f = column(&[5.0, 10.0, 15.0, 10.0]);
    let test = Fit::PowerDivergence {
        lambda: 1.0,
        ddof: 0.0,
        check: None,
    };
    let found = reduce(&test, &[&f], &[], None, NanPolicy::Propagate).unwrap();
    let values = found.values.to_vec::<f64>().unwrap();
    assert_eq!(values[0], 5.0);
    near(values[1], 0.17179714429673354);

    // Of two groups, both comparisons are the t test of their difference.
    let (a, b) = ([1.0, 2.0, 3.0, 4.0], [3.0, 5.0, 7.0, 9.5]);
    let tukey = tukey_hsd(&[&a, &b], true);
    let dunnett = dunnett(&[&a], &b, Alternative::TwoSided);
    near(tukey.pvalue[1], dunnett.pvalue[0]);

    // P(3 or more of 4 marked among 4 drawn from 8), and as much on the other side.
    let (odds, p) = fisher_exact([[3, 1], [1, 3]], Alternative::TwoSided);
    near(odds, 9.0);
    near(p, 34.0 / 70.0);
    let table = Array::from_vec(vec![10.0, 20.0, 20.0, 10.0], &[2, 2]).unwrap();
    let found = chi2_contingency(&table, false, 1.0).unwrap();
    near(found.statistic, 20.0 / 3.0);
    assert_eq!(found.dof, 1);
}

#[test]
fn engines_survival_and_graph_correlation() {
    let mut engine = Sobol::new(2, 30).unwrap();
    let mut points = [0.0; 8];
    engine.draw(&mut points);
    assert_eq!(points, [0.0, 0.0, 0.5, 0.5, 0.75, 0.25, 0.25, 0.75]);

    // One of three at risk has the event at 1; the one censored at 2 leaves; the last has it at 3.
    let found = survival(&[1.0, 3.0], &[2.0]);
    assert_eq!(found.times, [1.0, 2.0, 3.0]);
    assert_eq!(found.sf, [2.0 / 3.0, 2.0 / 3.0, 0.0]);

    let n = 6_usize;
    let distances: Vec<f64> = (0..n * n).map(|i| (i / n).abs_diff(i % n) as f64).collect();
    let graph = graph_correlation(&distances, &distances, n);
    assert!((graph.statistic - 1.0).abs() < 1e-12);
}
