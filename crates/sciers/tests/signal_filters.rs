use numers::{Array, Order};
use sciers::signal::{
    Band, Discretization, Family, cont2discrete, cspline1d, firwin, iirfilter, lfilter,
    savgol_filter, sosfilt, spline_eval, tf2ss, zpk2sos,
};

fn array(x: &[f64]) -> Array {
    Array::from_vec(x.to_vec(), &[x.len()]).unwrap()
}

fn values(a: &Array) -> Vec<f64> {
    a.copy(Order::C).to_vec::<f64>().unwrap()
}

fn close(a: &Array, b: &[f64], tolerance: f64) {
    let a = values(a);
    assert_eq!(a.len(), b.len(), "{a:?}");
    assert!(
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < tolerance),
        "{a:?}"
    );
}

#[test]
fn a_running_sum_and_its_sections() {
    let x = array(&[1.0, 1.0, 1.0, 1.0]);
    let (y, _) = lfilter(&array(&[1.0]), &array(&[1.0, -0.5]), &x, -1, None).unwrap();
    close(&y, &[1.0, 1.5, 1.75, 1.875], 1e-15);
    let sos = Array::from_vec(vec![1.0, 0.0, 0.0, 1.0, -0.5, 0.0], &[1, 6]).unwrap();
    let (y, _) = sosfilt(&sos, &x, -1, None).unwrap();
    close(&y, &[1.0, 1.5, 1.75, 1.875], 1e-15);
}

#[test]
fn designs() {
    let butter = iirfilter(2, Band::Lowpass(0.5), Family::Butterworth, false).unwrap();
    let sos = zpk2sos(&butter, None, false).unwrap();
    let r = 2f64.sqrt();
    let gain = 1.0 / (2.0 + r);
    close(
        &sos,
        &[gain, 2.0 * gain, gain, 1.0, 0.0, (2.0 - r) * gain],
        1e-12,
    );
    // Unit gain at zero frequency, and symmetric.
    let taps = values(&firwin(&array(&[1.0; 5]), &[0.5], true, true).unwrap());
    assert!((taps.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    assert_eq!(taps[0], taps[4]);
}

#[test]
fn an_integrator_sampled() {
    let system = tf2ss(&array(&[1.0]), &array(&[1.0, 0.0])).unwrap();
    let held = cont2discrete(&system, 0.5, Discretization::Zoh).unwrap();
    close(&held.a, &[1.0], 1e-15);
    close(&held.b, &[0.5], 1e-15);
}

#[test]
fn splines_and_polynomials_go_through_their_samples() {
    let x = [1.0, 3.0, 2.0, 5.0, 4.0, 4.0, 0.0];
    let at = array(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let c = cspline1d(&array(&x), 0.0).unwrap();
    close(&spline_eval(&c, &at, 1.0, 0.0, true).unwrap(), &x, 0.05);
    let square: Vec<f64> = (0..7).map(|i| (i * i) as f64).collect();
    let fit = savgol_filter(&array(&square), 5, 2, 1, 1.0, 0, None).unwrap();
    close(&fit, &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0], 1e-12);
}
