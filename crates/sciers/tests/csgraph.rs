//! `sciers::sparse::csgraph` on a small graph.

use sciers::Array;
use sciers::sparse::Compressed;
use sciers::sparse::csgraph::{self, FlowMethod, Solved};

fn ints(v: &[i32]) -> Array {
    Array::from_vec(v.to_vec(), &[v.len()]).unwrap()
}

/// 0 -> 1 (4), 0 -> 2 (1), 2 -> 1 (2), 1 -> 3 (1), and the lone node 4.
fn graph() -> Compressed {
    Compressed::new(
        5,
        5,
        &ints(&[0, 2, 3, 4, 4, 4]),
        &ints(&[1, 2, 3, 1]),
        &ints(&[4, 1, 1, 2]),
    )
    .unwrap()
}

#[test]
fn shortest_paths_agree() {
    let g = graph();
    let expected = vec![0.0, 3.0, 1.0, 4.0, f64::INFINITY];
    let d = csgraph::dijkstra(&g, true, &[0], f64::INFINITY, false).unwrap();
    assert_eq!(d.distances.to_vec::<f64>().unwrap(), expected);
    for solved in [
        csgraph::bellman_ford(&g, true, &[0], true).unwrap(),
        csgraph::johnson(&g, true, &[0], true).unwrap(),
    ] {
        let Solved::Paths(p) = solved else {
            panic!("no negative cycle here")
        };
        assert_eq!(p.distances.to_vec::<f64>().unwrap(), expected);
        assert_eq!(
            p.predecessors.unwrap().to_vec::<i32>().unwrap(),
            [-9999, 2, 0, 1, -9999]
        );
    }
    let Solved::Paths(p) = csgraph::yen(&g, true, 0, 3, 5).unwrap() else {
        panic!("no negative cycle here")
    };
    assert_eq!(p.distances.to_vec::<f64>().unwrap(), [4.0, 5.0]);
}

#[test]
fn components_trees_and_flow() {
    let g = graph();
    let (count, labels) = csgraph::connected_components(&g, false).unwrap();
    assert_eq!(
        (count, labels.to_vec::<i32>().unwrap()),
        (2, vec![0, 0, 0, 0, 1])
    );
    assert_eq!(csgraph::connected_components(&g, true).unwrap().0, 5);
    let (order, _) = csgraph::depth_first_order(&g, true, 0).unwrap();
    assert_eq!(order.to_vec::<i32>().unwrap(), [0, 1, 3, 2]);
    // The heaviest edge of the triangle goes.
    let tree = csgraph::minimum_spanning_tree(&g).unwrap();
    assert_eq!(tree.to_vec::<f64>().unwrap(), [0.0, 1.0, 1.0, 2.0]);
    for method in [FlowMethod::Dinic, FlowMethod::EdmondsKarp] {
        let flow = csgraph::maximum_flow(&g, 0, 3, method)
            .unwrap()
            .to_dense()
            .unwrap();
        assert_eq!(flow.to_vec::<i32>().unwrap()[..5], [0, 1, 0, 0, 0]);
    }
}

#[test]
fn matchings() {
    let (g, two) = (graph(), ints(&[0, 2, 4]));
    let (x, _) = csgraph::maximum_bipartite_matching(&g).unwrap();
    assert_eq!(
        x.to_vec::<i32>()
            .unwrap()
            .iter()
            .filter(|&&j| j >= 0)
            .count(),
        3
    );
    let weights = Compressed::new(2, 2, &two, &ints(&[0, 1, 0, 1]), &ints(&[5, 1, 2, 3])).unwrap();
    let x = csgraph::min_weight_matching(&weights).unwrap();
    assert_eq!(x.to_vec::<i32>().unwrap(), [1, 0]);
}

#[test]
fn bad_nodes_are_errors() {
    let g = graph();
    assert!(csgraph::dijkstra(&g, true, &[5], 1.0, false).is_err());
    assert!(csgraph::breadth_first_order(&g, true, 5).is_err());
    assert!(csgraph::maximum_flow(&g, 0, 0, FlowMethod::Dinic).is_err());
}
