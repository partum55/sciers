//! `spatial::transform` against what the operations must satisfy.

use sciers::Array;
use sciers::spatial::transform::{RigidTransform, Rotation, RotationSpline, Slerp};

fn array(x: Vec<f64>, shape: &[usize]) -> Array {
    Array::from_vec(x, shape).unwrap()
}

fn values(x: &Array) -> Vec<f64> {
    x.to_vec::<f64>().unwrap()
}

#[track_caller]
fn close(a: &Array, b: &Array) {
    assert_eq!(a.shape(), b.shape());
    for (x, y) in values(a).iter().zip(values(b)) {
        assert!((x - y).abs() < 1e-9, "{a:?} != {b:?}");
    }
}

/// Also no turn, a half turn and gimbal lock of xyz.
fn rotations() -> Rotation {
    let h = 0.5f64.sqrt();
    #[rustfmt::skip]
    let q = vec![
        1.0, 2.0, 3.0, 4.0,
        -3.0, 0.5, 1.0, -2.0,
        0.0, 0.0, 0.0, 1.0,
        1.0, 0.0, 0.0, 0.0,
        0.0, h, 0.0, h,
    ];
    Rotation::from_quat(&array(q, &[5, 4]), false).unwrap()
}

#[test]
fn representations_go_there_and_back() {
    let r = rotations();
    let matrix = r.as_matrix().unwrap();
    let again = |other: Rotation| close(&other.as_matrix().unwrap(), &matrix);
    again(Rotation::from_matrix(&matrix, false).unwrap());
    again(Rotation::from_rotvec(&r.as_rotvec(true).unwrap(), true).unwrap());
    again(Rotation::from_mrp(&r.as_mrp().unwrap()).unwrap());
    again(Rotation::from_quat(&r.as_quat(true, true).unwrap(), true).unwrap());
    for seq in ["xyz", "ZYX", "zxz"] {
        let (angles, _) = r.as_euler(seq, false).unwrap();
        again(Rotation::from_euler(seq, &angles, false).unwrap());
    }
    let axes = array(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0], &[3, 3]);
    for order in ["e", "i"] {
        let (angles, _) = r.as_davenport(&axes, order, false).unwrap();
        again(Rotation::from_davenport(&axes, order, &angles, false).unwrap());
    }
}

#[test]
fn algebra_and_alignment() {
    let r = rotations();
    let identity = Rotation::identity(&[5]);
    let undone = r.compose(&r.inv()).unwrap();
    close(&undone.as_matrix().unwrap(), &identity.as_matrix().unwrap());
    close(
        &r.pow(2.0).as_matrix().unwrap(),
        &r.compose(&r).unwrap().as_matrix().unwrap(),
    );

    let b = array(vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 1.0, 1.0], &[3, 3]);
    let turn = Rotation::from_rotvec(&array(vec![0.3, -0.2, 0.9], &[3]), false).unwrap();
    let a = turn.apply(&b, false).unwrap();
    for weights in [None, Some(array(vec![f64::INFINITY, 1.0, 1.0], &[3]))] {
        let found = Rotation::align_vectors(&a, &b, weights.as_ref(), false).unwrap();
        close(
            &found.rotation.as_matrix().unwrap(),
            &turn.as_matrix().unwrap(),
        );
        assert!(found.rssd < 1e-7 && !found.poorly_defined);
    }
    assert_eq!(Rotation::create_group("I", "z").unwrap().shape(), [60]);
    assert!(Rotation::create_group("C0", "z").is_err());
}

#[test]
fn rigid_transforms() {
    let t = array((0..15).map(f64::from).collect(), &[5, 3]);
    let tf = RigidTransform::from_components(&t, &rotations()).unwrap();
    close(&tf.translation().unwrap(), &t);
    let matrix = tf.as_matrix().unwrap();
    let again = |other: RigidTransform| close(&other.as_matrix().unwrap(), &matrix);
    again(RigidTransform::from_exp_coords(&tf.as_exp_coords().unwrap()).unwrap());
    again(RigidTransform::from_dual_quat(&tf.as_dual_quat(false).unwrap(), false).unwrap());
    let undone = tf.compose(&tf.inv()).unwrap();
    close(
        &undone.as_matrix().unwrap(),
        &RigidTransform::identity(&[5]).as_matrix().unwrap(),
    );
    let points = array(vec![1.0, 2.0, 3.0], &[3]);
    let back = tf.apply(&tf.apply(&points, false).unwrap(), true).unwrap();
    close(&back, &points.broadcast_to(&[5, 3]).unwrap());
}

#[test]
fn interpolations_pass_through_the_knots() {
    let r = rotations();
    let times = [0.0, 1.0, 1.5, 3.0, 4.0];
    let at = array(times.to_vec(), &[5]);
    let matrix = r.as_matrix().unwrap();
    let slerp = Slerp::new(&times, &r).unwrap();
    close(&slerp.evaluate(&at).unwrap().as_matrix().unwrap(), &matrix);
    let spline = RotationSpline::new(&times, &r).unwrap();
    close(&spline.evaluate(&at).unwrap().as_matrix().unwrap(), &matrix);
    // The angular rates are continuous at the knots.
    let near = |d: f64| {
        let at = array(vec![1.0 + d, 1.5 + d, 3.0 + d], &[3]);
        spline.evaluate_rate(&at, 1).unwrap()
    };
    for (x, y) in values(&near(-1e-12)).iter().zip(values(&near(1e-12))) {
        assert!((x - y).abs() < 1e-6);
    }
    assert!(Slerp::new(&[0.0, 0.0, 1.0, 2.0, 3.0], &r).is_err());
}
