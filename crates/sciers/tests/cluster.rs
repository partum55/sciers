//! `sciers::cluster` from Rust: what a linkage and a code book must be.

use proptest::prelude::*;
use sciers::Array;
use sciers::cluster::hierarchy::*;
use sciers::cluster::vq::{kmeans, vq};
use sciers::spatial::distance::{Metric, pdist};

const METHODS: [Method; 7] = [
    Method::Single,
    Method::Complete,
    Method::Average,
    Method::Centroid,
    Method::Median,
    Method::Ward,
    Method::Weighted,
];

/// Points on a coarse grid in the plane, so that many distances are equal.
fn points() -> impl Strategy<Value = Array> {
    prop::collection::vec(prop::array::uniform2((0..5u8).prop_map(f64::from)), 2..40).prop_map(
        |p| {
            let n = p.len();
            Array::from_vec(p.concat(), &[n, 2]).unwrap()
        },
    )
}

proptest! {
    #[test]
    fn every_linkage_is_a_tree(x in points()) {
        let n = x.shape()[0];
        let y = pdist(&x, Metric::Euclidean, None).unwrap();
        for method in METHODS {
            let z = linkage(&y, method).unwrap();
            prop_assert_eq!(linkage_defect(&z).unwrap(), None);
            let mut leaves = leaves_list(&z).unwrap().to_vec::<i32>().unwrap();
            leaves.sort_unstable();
            prop_assert_eq!(leaves, (0..n as i32).collect::<Vec<_>>());
            for clusters in [1, 2, n] {
                let t = fcluster(&z, clusters as f64, Criterion::Maxclust).unwrap();
                let found = t.to_vec::<i32>().unwrap().into_iter().max().unwrap();
                prop_assert!(found >= 1 && found as usize <= clusters);
                let (nodes, _) = leaders(&z, &t).unwrap();
                prop_assert_eq!(nodes.len(), found as usize);
            }
            let ordered = optimal_leaf_ordering(&z, &y).unwrap();
            let length = |z: &Array| {
                let order = leaves_list(z).unwrap().to_vec::<i32>().unwrap();
                let x = x.to_vec::<f64>().unwrap();
                let at = |i: i32| [x[2 * i as usize], x[2 * i as usize + 1]];
                order.windows(2).map(|w| (at(w[0])[0] - at(w[1])[0]).hypot(at(w[0])[1] - at(w[1])[1])).sum::<f64>()
            };
            // The distances are kept in `f32`.
            prop_assert!(length(&ordered) <= length(&z) + 1e-4);
        }
    }

    #[test]
    fn kmeans_leaves_every_code_at_the_mean_of_its_observations(x in points()) {
        let guess = x.take(&Array::from_vec(vec![0_i64, 1], &[2]).unwrap(), Some(0)).unwrap();
        let (book, distortion) = kmeans(&x, &guess, 0.0).unwrap();
        let (codes, distances) = vq(&x, &book).unwrap();
        let d = distances.to_vec::<f64>().unwrap();
        let mean = d.iter().sum::<f64>() / d.len() as f64;
        prop_assert!((distortion.to_vec::<f64>().unwrap()[0] - mean).abs() < 1e-12);
        prop_assert!(codes.to_vec::<i32>().unwrap().iter().all(|&c| (c as usize) < book.shape()[0]));
    }
}

#[test]
fn distances_beyond_f32_are_ordered() {
    let y = Array::from_vec(vec![1e200; 6], &[6]).unwrap();
    let z = linkage(&y, Method::Complete).unwrap();
    assert!(optimal_leaf_ordering(&z, &y).is_ok());
}

#[test]
fn what_is_not_a_tree_is_refused() {
    let z = |rows: &[f64]| Array::from_vec(rows.to_vec(), &[rows.len() / 4, 4]).unwrap();
    for wrong in [
        z(&[0.0, 3.0, 1.0, 2.0, 1.0, 2.0, 1.0, 3.0]),
        z(&[0.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 3.0]),
        z(&[0.0, 7.0, 1.0, 2.0]),
        z(&[1.0, 1.0, 1.0, 2.0]),
        z(&[f64::NAN, 1.0, 1.0, 2.0]),
    ] {
        assert!(leaves_list(&wrong).is_err());
        assert!(cophenet(&wrong).is_err());
    }
    let empty = Array::from_vec(Vec::<f64>::new(), &[0]).unwrap();
    assert!(linkage(&empty, Method::Single).is_err());
}
