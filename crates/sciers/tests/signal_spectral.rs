//! The spectra, short-time transforms, peaks and waveforms of `sciers::signal` against identities.

use std::f64::consts::PI;

use numers::Complex;
use sciers::{Array, signal};

fn array(x: &[f64]) -> Array {
    Array::from_vec(x.to_vec(), &[x.len()]).unwrap()
}

#[test]
fn peaks_and_their_conditions() {
    let x = array(&[0.0, 1.0, 0.0, 3.0, 3.0, 0.0, 2.0, 0.0]);
    let conditions = signal::PeakConditions {
        distance: Some(3.0),
        width: Some(Default::default()),
        ..Default::default()
    };
    let found = signal::find_peaks(&x, &conditions).unwrap();
    assert_eq!(found.peaks.to_vec::<i64>(), Some(vec![3, 6]));
    let widths = &found.properties.iter().find(|p| p.0 == "widths").unwrap().1;
    assert_eq!(widths.to_vec::<f64>(), Some(vec![2.0, 1.0]));
    assert!(!found.zero_prominence && !found.zero_width);
}

#[test]
fn a_maximum_length_sequence_has_one_more_one_than_zeros() {
    let (seq, state) = signal::max_len_seq(6, None, None, None).unwrap();
    let seq = seq.to_vec::<i8>().unwrap();
    assert_eq!(seq.iter().filter(|&&b| b == 1).count(), 32);
    assert_eq!(seq.len(), 63);
    // A whole period brings the register back to its start.
    assert_eq!(state.to_vec::<i8>(), Some(vec![1; 6]));
}

#[test]
fn czt_is_the_z_transform() {
    let x = [1.0, -2.0, 0.5, 4.0];
    let (w, a) = (Complex { re: 0.9, im: 0.3 }, Complex { re: 1.1, im: 0.0 });
    let y = signal::czt(&array(&x), Some(6), Some(w), a, -1).unwrap();
    let z = signal::czt_points(6, Some(w), a).unwrap();
    let (y, z) = (y.to_vec::<Complex<f64>>(), z.to_vec::<Complex<f64>>());
    let mul = |p: (f64, f64), q: (f64, f64)| (p.0 * q.0 - p.1 * q.1, p.0 * q.1 + p.1 * q.0);
    for (y, z) in y.unwrap().iter().zip(z.unwrap()) {
        let norm = z.re * z.re + z.im * z.im;
        let inverse = (z.re / norm, -z.im / norm);
        // Horner's scheme in 1/z.
        let sum = x.iter().rev().fold((0.0, 0.0), |s, x| {
            let s = mul(s, inverse);
            (s.0 + x, s.1)
        });
        assert!((y.re - sum.0).abs() < 1e-10 && (y.im - sum.1).abs() < 1e-10);
    }
}

#[test]
fn lombscargle_finds_the_amplitude_of_a_sinusoid() {
    let t: Vec<f64> = (0..200).map(|i| (i as f64).sqrt() * 3.0).collect();
    let y: Vec<f64> = t.iter().map(|t| 3.0 * (2.0 * t + PI / 3.0).cos()).collect();
    let out = signal::lombscargle(
        &array(&t),
        &array(&y),
        &array(&[2.0]),
        None,
        false,
        signal::Periodogram::Amplitude,
    )
    .unwrap();
    let a = out.to_vec::<Complex<f64>>().unwrap()[0];
    assert!((a.re.hypot(a.im) - 3.0).abs() < 1e-9);
}

#[test]
fn the_spectrum_of_a_cosine_has_its_power_at_its_frequency() {
    let x: Vec<f64> = (0..256)
        .map(|i| 3.0 * (PI * i as f64 / 8.0).cos())
        .collect();
    let window = signal::get_window(&signal::windows::Window::Hann, 64, true).unwrap();
    let mut segments = signal::Segments::new(&window);
    segments.scaling = signal::SpectralScaling::Spectrum;
    for average in [signal::Average::Mean, signal::Average::Median] {
        let (f, p) = signal::csd(&array(&x), None, 16.0, &segments, average, None).unwrap();
        // The power of the amplitude 3 at 1 Hz. The median of equal numbers has no bias to remove.
        let bias = match average {
            signal::Average::Mean => 1.0,
            signal::Average::Median => {
                1.0 - 1.0 / 2.0 + 1.0 / 3.0 - 1.0 / 4.0 + 1.0 / 5.0 - 1.0 / 6.0 + 1.0 / 7.0
            }
        };
        assert_eq!(f.to_vec::<f64>().unwrap()[4], 1.0);
        assert!((p.to_vec::<f64>().unwrap()[4] * bias - 4.5).abs() < 1e-12);
    }
    let (_, c) = signal::coherence(&array(&x), &array(&x), 16.0, &segments, None).unwrap();
    assert!((c.to_vec::<f64>().unwrap()[4] - 1.0).abs() < 1e-12);
    let (_, _, z) = signal::spectrogram(
        &array(&x),
        16.0,
        &segments,
        signal::SpectrogramMode::Magnitude,
        None,
    )
    .unwrap();
    assert_eq!(z.shape(), &[33, 7]);
}

#[test]
fn short_time_transforms_can_be_undone() {
    let x: Vec<f64> = (0..50).map(|i| (i * i % 17) as f64).collect();
    let window = signal::get_window(&signal::windows::Window::Hann, 8, true).unwrap();
    let close = |y: &Array| {
        let y = y.to_vec::<f64>().unwrap();
        x.iter().zip(&y).all(|(x, y)| (x - y).abs() < 1e-12)
    };

    let segments = signal::Segments::new(&window);
    let (_, _, z) = signal::stft(
        &array(&x),
        1.0,
        &segments,
        Some(signal::SlicePadding::Zeros),
        true,
        None,
    )
    .unwrap();
    let back = signal::istft(&z, 1.0, &segments, true, -1, -2).unwrap();
    assert!(back.invertible && close(&back.x));
    assert!(signal::check_cola(&window, 4, 1e-10).unwrap());
    assert!(!signal::check_nola(&window, 0, 1e-10).unwrap());

    let mut stft = signal::ShortTimeFft::new(&window, 3, 1.0).unwrap();
    stft.fft_mode = signal::FftMode::Centered;
    let s = stft
        .stft(&array(&x), &signal::Slices::default(), None, -1)
        .unwrap();
    let y = stft.istft(&s, 0, Some(50), -2, -1).unwrap();
    let y = y.to_vec::<Complex<f64>>().unwrap();
    assert!(
        x.iter()
            .zip(&y)
            .all(|(x, y)| (x - y.re).abs() < 1e-12 && y.im.abs() < 1e-12)
    );
    assert_eq!(
        stft.spectrogram(&array(&x), None, &signal::Slices::default(), None, -1)
            .unwrap()
            .shape(),
        s.shape()
    );

    // The closest dual to the canonical one is that one.
    let dual = signal::dual_window(&window, 3).unwrap();
    let (closest, alpha) = signal::closest_stft_dual_window(&window, 3, &dual, true).unwrap();
    assert!((alpha.re - 1.0).abs() < 1e-12);
    let pairs = dual.to_vec::<f64>().unwrap().into_iter();
    assert!(
        pairs
            .zip(closest.to_vec::<f64>().unwrap())
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
}
