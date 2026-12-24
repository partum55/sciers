use numers::{Array, DType};
use sciers::ndimage::{
    Boundary, Interpolation, Kernel, Metric, Mode, Morphology, affine_transform, binary_dilation,
    correlate1d, distance_transform_bf, distance_transform_edt, fourier_filter,
    generate_binary_structure, label, map_coordinates, maximum_filter1d, watershed_ift,
};

fn array(data: &[f64], shape: &[usize]) -> Array {
    Array::from_vec(data.to_vec(), shape).unwrap()
}

fn floats(a: &Array) -> Vec<f64> {
    a.astype(DType::F64).unwrap().to_vec().unwrap()
}

fn close(a: &Array, b: &[f64]) {
    let a = floats(a);
    assert_eq!(a.len(), b.len());
    assert!(
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12),
        "{a:?} != {b:?}"
    );
}

/// A square of 5 by 5 with a 1 in the middle.
fn dot() -> Array {
    let mut data = vec![0.0; 25];
    data[12] = 1.0;
    array(&data, &[5, 5])
}

#[test]
fn filters() {
    let x = array(&[1.0, 5.0, 2.0, 0.0], &[4]);
    let b = Boundary::default();
    close(
        &correlate1d(&x, &[-1.0, 0.0, 1.0], 0, b, 0, None).unwrap(),
        &[4.0, 1.0, -5.0, -2.0],
    );
    close(
        &maximum_filter1d(&x, 3, 0, b, 0, None).unwrap(),
        &[5.0, 5.0, 5.0, 2.0],
    );
}

#[test]
fn regions() {
    let cross = generate_binary_structure(2, 1).unwrap();
    let how = Morphology {
        structure: &cross,
        mask: None,
        iterations: 1,
        border_value: false,
        origins: &[0, 0],
    };
    let grown = binary_dilation(&dot(), how, DType::Bool).unwrap();
    assert_eq!(floats(&grown).iter().sum::<f64>(), 5.0);

    let two = array(&[1.0, 0.0, 1.0, 1.0], &[4]);
    let (labels, n) = label(&two, &generate_binary_structure(1, 1).unwrap()).unwrap();
    assert_eq!((floats(&labels), n), (vec![1.0, 0.0, 2.0, 2.0], 2));

    // The exact transform and the brute force one agree.
    let (exact, _) = distance_transform_edt(&grown, None).unwrap();
    let (brute, _) = distance_transform_bf(&grown, Metric::Euclidean, None).unwrap();
    close(&exact, &floats(&brute));

    let flat = array(&[0.0; 4], &[4]).astype(DType::U8).unwrap();
    let markers = array(&[1.0, 0.0, 0.0, -1.0], &[4])
        .astype(DType::I32)
        .unwrap();
    let line = generate_binary_structure(1, 1).unwrap();
    let grown = watershed_ift(&flat, &markers, &line, DType::I32).unwrap();
    close(&grown, &[1.0, 1.0, 1.0, -1.0]);
}

#[test]
fn interpolation() {
    let x = array(&[1.0, 4.0, 9.0, 16.0], &[4]);
    let how = Interpolation {
        mode: Mode::Mirror,
        ..Default::default()
    };
    // Splines pass through the values.
    let at = array(&[0.0, 1.0, 2.0, 3.0], &[1, 4]);
    close(
        &map_coordinates(&x, &at, how, DType::F64).unwrap(),
        &[1.0, 4.0, 9.0, 16.0],
    );
    let linear = Interpolation { order: 1, ..how };
    close(
        &affine_transform(&x, &[0.5], &[1.0], &[3], linear, DType::F64).unwrap(),
        &[4.0, 6.5, 9.0],
    );
}

#[test]
fn fourier() {
    // A Gaussian keeps the mean, which is the first element of a transform.
    let x = array(&[2.0, 1.0, 1.0, 1.0], &[4]);
    let y = fourier_filter(&x, Kernel::Gaussian, &[1.0], None, 0, DType::F64).unwrap();
    assert_eq!(floats(&y)[0], 2.0);
    assert!(floats(&y)[1] < 1.0 && floats(&y)[1] == floats(&y)[3]);
}
