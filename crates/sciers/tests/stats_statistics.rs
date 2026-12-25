//! `sciers::stats::statistics` from Rust alone.

use sciers::Array;
use sciers::stats::statistics::{
    Method, NanPolicy, SMALL, Summary, Ties, cdf_distance, reduce, yeojohnson,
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
