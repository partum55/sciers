//! `sciers::sparse` from Rust: every operation on compressed matrices against the same on dense ones.

use proptest::prelude::*;
use sciers::Array;
use sciers::sparse::{BinOp, Compressed, Coo, Diagonals};

const ROWS: usize = 4;
const COLS: usize = 6;

fn array<T: numers::Item>(x: Vec<T>, shape: &[usize]) -> Array {
    Array::from_vec(x, shape).unwrap()
}

fn vec(a: &Array) -> Vec<f64> {
    a.to_vec::<f64>().unwrap()
}

/// Triplets, with duplicates and explicit zeros, and the dense matrix that they add up to.
fn triplets() -> impl Strategy<Value = (Array, Array, Array, Vec<f64>)> {
    prop::collection::vec((0..ROWS as i32, 0..COLS as i32, -3..4i32), 0..20).prop_map(|entries| {
        let mut dense = vec![0.0; ROWS * COLS];
        for &(i, j, v) in &entries {
            dense[i as usize * COLS + j as usize] += f64::from(v);
        }
        let n = entries.len();
        (
            array(entries.iter().map(|e| e.0).collect(), &[n]),
            array(entries.iter().map(|e| e.1).collect(), &[n]),
            array(entries.iter().map(|e| f64::from(e.2)).collect(), &[n]),
            dense,
        )
    })
}

fn coo(row: &Array, col: &Array, data: &Array) -> Coo {
    Coo::new(&[ROWS, COLS], &[row.clone(), col.clone()], data).unwrap()
}

fn compressed(row: &Array, col: &Array, data: &Array) -> Compressed {
    coo(row, col, data)
        .to_compressed()
        .unwrap()
        .sort_indices()
        .unwrap()
        .sum_duplicates()
        .unwrap()
}

fn transposed_dense(a: &[f64]) -> Vec<f64> {
    (0..COLS * ROWS)
        .map(|k| a[k % ROWS * COLS + k / ROWS])
        .collect()
}

proptest! {
    #[test]
    fn compressed_agrees_with_dense((row, col, data, dense) in triplets(), (r2, c2, d2, other) in triplets()) {
        let (a, b) = (compressed(&row, &col, &data), compressed(&r2, &c2, &d2));
        prop_assert!(a.has_canonical_format().unwrap());
        prop_assert_eq!(vec(&a.to_dense().unwrap()), dense.clone());
        prop_assert_eq!(vec(&coo(&row, &col, &data).to_dense().unwrap()), dense.clone());
        let ones = array(vec![1.0_f64; COLS], &[COLS]);
        prop_assert_eq!(vec(&coo(&row, &col, &data).matmul_dense(&ones).unwrap()), vec(&a.matmul_dense(&ones).unwrap()));
        prop_assert_eq!(vec(&a.transposed().unwrap().to_dense().unwrap()), transposed_dense(&dense));

        let sum: Vec<f64> = dense.iter().zip(&other).map(|(x, y)| x + y).collect();
        let c = a.binop(&b, BinOp::Add).unwrap();
        prop_assert_eq!(vec(&c.to_dense().unwrap()), sum);

        // a times the transpose of b, sparse and dense.
        let bt = b.transposed().unwrap();
        let product: Vec<f64> = (0..ROWS * ROWS)
            .map(|k| (0..COLS).map(|j| dense[k / ROWS * COLS + j] * other[k % ROWS * COLS + j]).sum())
            .collect();
        prop_assert_eq!(vec(&a.matmul(&bt).unwrap().to_dense().unwrap()), product.clone());
        prop_assert_eq!(vec(&a.matmul_dense(&bt.to_dense().unwrap()).unwrap()), product);

        // Columns in any order, and a submatrix.
        let picked = a.select_columns(&array(vec![5_i64, 0, 0], &[3])).unwrap();
        let want: Vec<f64> = (0..ROWS).flat_map(|i| [5, 0, 0].map(|j| dense[i * COLS + j])).collect();
        prop_assert_eq!(vec(&picked.to_dense().unwrap()), want);
        let inner = a.submatrix(1, 3, 2, 5).unwrap();
        let want: Vec<f64> = (1..3).flat_map(|i| dense[i * COLS + 2..i * COLS + 5].to_vec()).collect();
        prop_assert_eq!(vec(&inner.to_dense().unwrap()), want);

        // Blocks and diagonals hold the same matrix.
        let blocks = a.to_blocks((2, 3)).unwrap();
        prop_assert_eq!(vec(&blocks.to_dense().unwrap()), dense.clone());
        prop_assert_eq!(vec(&blocks.unblocked().unwrap().to_dense().unwrap()), dense.clone());
    }
}

#[test]
fn diagonals() {
    // [[1, 5, 0], [0, 2, 6], [0, 0, 3]]
    let offsets = array(vec![0_i32, 1], &[2]);
    let data = array(vec![1.0_f64, 2.0, 3.0, 0.0, 5.0, 6.0], &[2, 3]);
    let a = Diagonals::new(3, 3, &offsets, &data).unwrap();
    let want = vec![1.0, 5.0, 0.0, 0.0, 2.0, 6.0, 0.0, 0.0, 3.0];
    assert_eq!(vec(&a.to_compressed().unwrap().to_dense().unwrap()), want);
    let square = a
        .matmul(&a)
        .unwrap()
        .to_compressed()
        .unwrap()
        .to_dense()
        .unwrap();
    assert_eq!(
        vec(&square),
        [1.0, 15.0, 30.0, 0.0, 4.0, 30.0, 0.0, 0.0, 9.0]
    );
}

#[test]
fn inconsistent_shapes_are_errors() {
    let empty = array(Vec::<i32>::new(), &[0]);
    let pointers = array(vec![0_i32, 0, 0], &[3]);
    let none = array(Vec::<f64>::new(), &[0]);
    let a = Compressed::new(2, 3, &pointers, &empty, &none).unwrap();
    assert!(a.matmul(&a).is_err());
    assert!(a.matmul_dense(&array(vec![1.0_f64; 2], &[2])).is_err());
}
