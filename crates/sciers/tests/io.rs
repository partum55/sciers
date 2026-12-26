//! `sciers::io`: what is written is read back, on one thread and on many, and broken files are errors.

use sciers::Array;
use sciers::io::matrix_market::{
    Field, Format, Matrix, Options, Symmetry, mminfo, mmread, mmwrite, read, write,
};

fn text(matrix: &Matrix, options: &Options) -> Vec<u8> {
    let mut out = Vec::new();
    write(&mut out, matrix, options).unwrap();
    out
}

fn parts(matrix: &Matrix) -> (Vec<i64>, Vec<i64>, Vec<f64>) {
    let Matrix::Coordinate { row, col, data, .. } = matrix else {
        panic!("not sparse")
    };
    let index = |x: &Array| x.astype(sciers::DType::I64).unwrap().to_vec().unwrap();
    (index(row), index(col), data.to_vec().unwrap())
}

#[test]
fn many_entries() {
    let n = 100_000usize;
    let data: Vec<f64> = (0..n)
        .map(|i| (i as f64 - 5e4) * 10f64.powi((i % 600) as i32 - 300) / 3.0)
        .collect();
    let row: Vec<i64> = (0..n).map(|i| (i * 7919 % 1000) as i64).collect();
    let col: Vec<i64> = (0..n).map(|i| (i * 104_729 % 2000) as i64).collect();
    let array = |x: &[i64]| Array::from_vec(x.to_vec(), &[n]).unwrap();
    let matrix = Matrix::Coordinate {
        shape: (1000, 2000),
        row: array(&row),
        col: array(&col),
        data: Array::from_vec(data.clone(), &[n]).unwrap(),
    };
    let file = text(&matrix, &Options::default());
    let (header, back) = read(&file).unwrap();
    assert_eq!((header.rows, header.cols, header.entries), (1000, 2000, n));
    assert_eq!(parts(&back), (row, col, data));
    // One line less.
    let end = file[..file.len() - 1]
        .iter()
        .rposition(|&b| b == b'\n')
        .unwrap();
    let error = read(&file[..=end]).unwrap_err().to_string();
    assert!(error.contains("Expected another 1 lines"), "{error}");
}

#[test]
fn files() {
    let path = std::env::temp_dir().join(format!("sciers-{}.mtx", std::process::id()));
    let matrix = Matrix::Array(Array::from_vec(vec![1.5, 2.0, 2.0, -3e10], &[2, 2]).unwrap());
    let options = Options {
        comment: " first\n second",
        symmetry: Symmetry::Symmetric,
        ..Default::default()
    };
    mmwrite(&path, &matrix, &options).unwrap();
    let header = mminfo(&path).unwrap();
    assert_eq!(
        (header.format, header.field, header.symmetry),
        (Format::Array, Field::Real, Symmetry::Symmetric)
    );
    assert_eq!(header.comment, " first\n second");
    let back = mmread(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let Matrix::Array(back) = back else {
        panic!("not dense")
    };
    assert_eq!(back.to_vec::<f64>().unwrap(), [1.5, 2.0, 2.0, -3e10]);
    assert!(mmread(&path).is_err());
}

#[test]
fn broken_files() {
    for text in [
        "",
        "%%MatrixMarket",
        "%%MatrixMarket matrix coordinate real general",
        "%%MatrixMarket matrix coordinate real general\n9 9 18446744073709551615\n1 1 1\n",
        "%%MatrixMarket matrix coordinate real general\n9 9 9000000000000\n1 1 1\n",
        "%%MatrixMarket matrix coordinate real general\n2 2 1\n3 1 1\n",
        "%%MatrixMarket matrix coordinate real general\n2 2 1\n0 1 1\n",
        "%%MatrixMarket matrix coordinate real general\n2 2 1\n1 1 1\n1 1 1\n",
        "%%MatrixMarket matrix array real general\n4294967296 4294967296\n1\n",
        "%%MatrixMarket matrix array real symmetric\n4000000000 4000000000\n1\n",
        "%%MatrixMarket matrix array real symmetric\n2 3\n1\n2\n3\n",
    ] {
        assert!(read(text.as_bytes()).is_err(), "{text}");
    }
}
