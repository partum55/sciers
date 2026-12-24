//! `sciers::spatial` from Rust: the tree against brute force, the distances against each other.

use proptest::prelude::*;
use sciers::spatial::distance::{Metric, cdist, pdist, squareform};
use sciers::spatial::{KdTree, KdTreeOptions, Search, geometric_slerp, procrustes};
use sciers::{Array, Error};

fn matrix(x: &[f64], cols: usize) -> Array {
    Array::from_vec(x.to_vec(), &[x.len() / cols, cols]).unwrap()
}

fn vec(a: &Array) -> Vec<f64> {
    a.to_vec::<f64>().unwrap()
}

/// Points in three dimensions on a coarse grid, so that many are equal or equally far.
fn points() -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(prop::array::uniform3((0..8u8).prop_map(f64::from)), 1..60)
        .prop_map(|points| points.concat())
}

proptest! {
    #[test]
    fn the_tree_finds_what_brute_force_finds(
        data in points(), x in prop::array::uniform3(0.0..8.0f64), p in prop_oneof![Just(1.0), Just(2.0), Just(3.5), Just(f64::INFINITY)],
        leafsize in 1..5usize, balanced_tree: bool, compact_nodes: bool, periodic: bool,
    ) {
        let boxsize = periodic.then(|| vec![8.0; 3]);
        let options = KdTreeOptions { leafsize, balanced_tree, compact_nodes, boxsize };
        let tree = KdTree::new(&matrix(&data, 3), &options).unwrap();
        let search = Search { p, eps: 0.0 };
        let distance = |a: &[f64]| {
            let d = a.iter().zip(&x).map(|(a, b)| {
                let d = (a - b).abs();
                if periodic { d.min(8.0 - d) } else { d }
            });
            if p.is_infinite() { d.fold(0.0, f64::max) } else { d.map(|d| d.powf(p)).sum::<f64>().powf(1.0 / p) }
        };
        let mut all: Vec<f64> = data.chunks(3).map(distance).collect();

        let inside: Vec<usize> = (0..all.len()).filter(|&i| all[i] <= 2.5).collect();
        let query = Array::from_vec(x.to_vec(), &[3]).unwrap();
        let radius = Array::from_vec(vec![2.5], &[]).unwrap();
        let found = tree.query_ball_point(&query, &radius, search, true).unwrap();
        // Points on the edge of the ball may round either way.
        if all.iter().all(|d| (d - 2.5).abs() > 1e-9) {
            prop_assert_eq!(&found[0], &inside);
        }

        all.sort_by(f64::total_cmp);
        let (d, _) = tree.query(&query, &[1, 4], f64::INFINITY, search).unwrap();
        let d = vec(&d);
        prop_assert!((d[0] - all[0]).abs() < 1e-9);
        prop_assert!(all.get(3).map_or(d[1].is_infinite(), |a| (d[1] - a).abs() < 1e-9));
    }

    #[test]
    fn the_searches_of_two_trees_agree(data in points(), r in 0.0..6.0f64) {
        let tree = KdTree::new(&matrix(&data, 3), &KdTreeOptions { leafsize: 2, ..Default::default() }).unwrap();
        let search = Search::default();
        let n = tree.n();
        let y = vec(&squareform(&pdist(&matrix(&data, 3), Metric::Euclidean, None).unwrap()).unwrap());
        let near = |i: usize, j: usize| y[i * y.len().isqrt() + j] <= r;
        let brute: Vec<Vec<usize>> = (0..n).map(|i| (0..n).filter(|&j| n == 1 || near(i, j)).collect()).collect();
        prop_assert_eq!(&tree.query_ball_tree(&tree, r, search).unwrap(), &brute);

        let mut pairs = tree.query_pairs(r, search).unwrap();
        pairs.sort_unstable();
        let expected: Vec<_> = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).filter(|&(i, j)| near(i, j)).collect();
        prop_assert_eq!(pairs, expected);

        let total = brute.iter().map(Vec::len).sum::<usize>();
        let counts = tree.count_neighbors(&tree, &[r, 100.0], 2.0, [None, None], true).unwrap();
        prop_assert_eq!(counts, vec![total as f64, (n * n) as f64]);
        prop_assert_eq!(tree.sparse_distance_matrix(&tree, r, 2.0).unwrap().len(), total);
    }

    #[test]
    fn pdist_is_the_upper_triangle_of_cdist(data in points()) {
        let x = matrix(&data, 3);
        let n = data.len() / 3;
        for metric in [Metric::Euclidean, Metric::Cityblock, Metric::Chebyshev, Metric::Hamming, Metric::Jaccard] {
            let all = vec(&cdist(&x, &x, metric, None).unwrap());
            let upper: Vec<f64> = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).map(|(i, j)| all[i * n + j]).collect();
            prop_assert_eq!(vec(&pdist(&x, metric, None).unwrap()), upper);
        }
    }
}

#[test]
fn custom_metrics_and_errors() {
    let x = matrix(&[0.0, 1.0, 2.0, 3.0], 2);
    let first = |u: &[f64], v: &[f64]| v[0] - u[0];
    assert_eq!(
        vec(&pdist(&x, Metric::Custom(&first), None).unwrap()),
        [2.0]
    );
    let w = Array::from_vec(vec![1.0, -1.0], &[2]).unwrap();
    assert!(matches!(
        pdist(&x, Metric::Euclidean, Some(&w)),
        Err(Error::Value(_))
    ));
    assert!(matches!(
        pdist(&x, Metric::Mahalanobis(None), None),
        Err(Error::Value(_))
    ));
    assert!(KdTree::new(&matrix(&[f64::NAN], 1), &KdTreeOptions::default()).is_err());
}

#[test]
fn procrustes_and_slerp() {
    let square = matrix(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], 2);
    // Turned by a quarter, moved and doubled.
    let other = matrix(&[5.0, 5.0, 5.0, 7.0, 3.0, 7.0, 3.0, 5.0], 2);
    let (a, b, disparity) = procrustes(&square, &other).unwrap();
    assert!(
        disparity < 1e-24
            && vec(&a)
                .iter()
                .zip(vec(&b))
                .all(|(a, b)| (a - b).abs() < 1e-12)
    );

    let start = Array::from_vec(vec![1.0, 0.0], &[2]).unwrap();
    let end = Array::from_vec(vec![0.0, 1.0], &[2]).unwrap();
    let half = vec(&geometric_slerp(&start, &end, &[0.5]).unwrap());
    assert!(
        half.iter()
            .all(|x| (x - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-15)
    );
}
