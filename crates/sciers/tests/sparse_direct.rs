use numers::{Array, DType};
use sciers::sparse::Compressed;
use sciers::sparse::linalg::{ColumnOrder, Dropping, LuOptions, SparseLu, Trans, solve_triangular};

/// The CSR matrix of a square dense one.
fn sparse(n: usize, dense: &[f64]) -> Compressed {
    let (mut p, mut j, mut x) = (vec![0_i32], Vec::new(), Vec::new());
    for row in dense.chunks(n) {
        for (col, &v) in row.iter().enumerate().filter(|(_, v)| **v != 0.0) {
            j.push(col as i32);
            x.push(v);
        }
        p.push(j.len() as i32);
    }
    let array = |v: Vec<i32>| {
        let n = v.len();
        Array::from_vec(v, &[n]).unwrap()
    };
    let len = x.len();
    Compressed::new(
        n,
        n,
        &array(p),
        &array(j),
        &Array::from_vec(x, &[len]).unwrap(),
    )
    .unwrap()
}

fn vector(data: &[f64]) -> Array {
    Array::from_vec(data.to_vec(), &[data.len()]).unwrap()
}

fn close(a: &Array, b: &[f64]) {
    let a = a.astype(DType::F64).unwrap().to_vec::<f64>().unwrap();
    assert!(
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12),
        "{a:?} != {b:?}"
    );
}

/// Needs row swaps: the first diagonal entry is zero.
const A: [f64; 16] = [
    0.0, 2.0, 0.0, 1.0, //
    3.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 4.0, 0.0, //
    1.0, 0.0, 0.0, 5.0,
];

#[test]
fn every_order_solves_every_system() {
    let a = sparse(4, &A);
    let x = [1.0, -2.0, 3.0, 0.5];
    let times = |transpose: bool| {
        let y = match transpose {
            true => a.transpose_matmul_dense(&vector(&x)),
            false => a.matmul_dense(&vector(&x)),
        };
        y.unwrap()
    };
    for column_order in [
        ColumnOrder::Natural,
        ColumnOrder::MmdAtA,
        ColumnOrder::MmdAtPlusA,
        ColumnOrder::Colamd,
    ] {
        let options = LuOptions {
            column_order,
            ..LuOptions::default()
        };
        let lu = SparseLu::new(&a, &options).unwrap();
        close(&lu.solve(&times(false), Trans::No).unwrap(), &x);
        close(&lu.solve(&times(true), Trans::Transpose).unwrap(), &x);
        close(&lu.solve(&times(true), Trans::Adjoint).unwrap(), &x);
        assert!(lu.nnz() >= 9);
    }
}

#[test]
fn singular_and_incomplete() {
    let zero_column = sparse(2, &[1.0, 0.0, 1.0, 0.0]);
    assert!(SparseLu::new(&zero_column, &LuOptions::default()).is_err());
    let options = LuOptions {
        drop: Some(Dropping {
            tol: 0.5,
            fill_factor: 10.0,
            per_column: true,
            in_total: true,
        }),
        column_order: ColumnOrder::Natural,
        diag_pivot_thresh: 0.1,
    };
    // The entries below a half of the large diagonal go, so what is left is diagonal.
    let lu = SparseLu::new(&sparse(2, &[4.0, 1.0, 1.0, 4.0]), &options).unwrap();
    assert_eq!(lu.nnz(), 4);
}

#[test]
fn triangles() {
    let lower = sparse(3, &[2.0, 9.0, 0.0, 1.0, 1.0, 0.0, 0.0, 3.0, 4.0]);
    let b = vector(&[2.0, 3.0, 10.0]);
    // The entry above the diagonal is not read.
    let x = solve_triangular(&lower, &b, false, true, false).unwrap();
    close(&x, &[1.0, 2.0, 1.0]);
    let x = solve_triangular(&lower, &b, false, true, true).unwrap();
    close(&x, &[2.0, 1.0, 7.0]);
    // The transpose of its lower triangle is upper.
    let x = solve_triangular(&lower, &b, true, false, false).unwrap();
    close(&x, &[0.75, -4.5, 2.5]);
    let zero = sparse(2, &[1.0, 0.0, 1.0, 0.0]);
    assert!(solve_triangular(&zero, &vector(&[1.0, 1.0]), false, true, false).is_err());
}
