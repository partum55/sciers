use numers::Array;
use sciers::signal::windows::{Window, get_window};
use sciers::signal::{
    Boundary, ConvolveMode, Extension, Method, convolve, convolve2d, correlate, medfilt, upfirdn,
};

fn array(x: &[f64]) -> Array {
    Array::from_vec(x.to_vec(), &[x.len()]).unwrap()
}

fn values(a: &Array) -> Vec<f64> {
    a.to_vec::<f64>().unwrap()
}

fn close(a: &Array, b: &[f64]) {
    let a = values(a);
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-12), "{a:?}");
}

#[test]
fn windows_and_convolutions() {
    close(
        &get_window(&Window::Hann, 4, true).unwrap(),
        &[0.0, 0.5, 1.0, 0.5],
    );
    let (x, h) = (array(&[1.0, 2.0, 3.0]), array(&[0.0, 1.0]));
    for method in [Method::Direct, Method::Fft] {
        let full = convolve(&x, &h, ConvolveMode::Full, method).unwrap();
        close(&full, &[0.0, 1.0, 2.0, 3.0]);
        let valid = correlate(&x, &h, ConvolveMode::Valid, method).unwrap();
        close(&valid, &[2.0, 3.0]);
    }
}

#[test]
fn neighbourhoods_and_rates() {
    let x = array(&[5.0, 1.0, 4.0, 2.0]);
    close(&medfilt(&x, &[3]).unwrap(), &[1.0, 4.0, 2.0, 2.0]);
    let up = upfirdn(
        &array(&[1.0, 1.0]),
        &x,
        2,
        1,
        0,
        Extension::Constant(Default::default()),
    )
    .unwrap();
    close(&up, &[5.0, 5.0, 1.0, 1.0, 4.0, 4.0, 2.0, 2.0]);
    let image = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let one = Array::from_vec(vec![1.0], &[1, 1]).unwrap();
    let same = convolve2d(&image, &one, ConvolveMode::Same, Boundary::Wrap).unwrap();
    close(&same, &[1.0, 2.0, 3.0, 4.0]);
}
