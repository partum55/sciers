//! Hulls, triangulations and diagrams from Rust, on points where many lie in one plane or on one sphere.

use proptest::prelude::*;
use sciers::spatial::{ConvexHull, Delaunay, HalfspaceIntersection, HullOptions, SphericalVoronoi};
use sciers::{Array, Error};

fn matrix(x: &[f64], cols: usize) -> Array {
    Array::from_vec(x.to_vec(), &[x.len() / cols, cols]).unwrap()
}

fn det(m: [[f64; 3]; 3]) -> f64 {
    (0..3)
        .map(|i| {
            m[0][i]
                * (m[1][(i + 1) % 3] * m[2][(i + 2) % 3] - m[1][(i + 2) % 3] * m[2][(i + 1) % 3])
        })
        .sum()
}

proptest! {
    #[test]
    fn a_triangulation_fills_the_hull_and_its_spheres_are_empty(
        points in prop::collection::vec(prop::array::uniform3((0..5u8).prop_map(f64::from)), 1..50),
    ) {
        let x = points.concat();
        let Ok(tri) = Delaunay::new(&matrix(&x, 3), false, None) else { return Ok(()) };
        let mut volume = 0.0;
        for simplex in tri.simplices().as_chunks::<4>().0 {
            let p = |i: usize| points[simplex[i] as usize];
            let sides = [1, 2, 3].map(|i| [0, 1, 2].map(|k| p(i)[k] - p(0)[k]));
            let v = det(sides);
            prop_assert!(v != 0.0);
            volume += v.abs() / 6.0;
            // The center by Cramer's rule; all numbers are small integers.
            let half = sides.map(|s| s.iter().map(|a| a * a).sum::<f64>() / 2.0);
            let center = [0, 1, 2].map(|k| {
                let mut m = sides;
                (0..3).for_each(|i| m[i][k] = half[i]);
                det(m) / v
            });
            let radius: f64 = center.iter().map(|c| c * c).sum();
            for q in &points {
                let d: f64 = (0..3).map(|k| (q[k] - p(0)[k] - center[k]).powi(2)).sum();
                prop_assert!(d > radius - 1e-9 * radius.max(1.0));
            }
        }
        let hull = ConvexHull::new(&matrix(&x, 3), HullOptions::default()).unwrap();
        prop_assert!((volume - hull.volume()).abs() < 1e-12 * volume);

        // Points are found by coordinates that are not negative and give them back.
        let (mut start, mut c) = (0, [0.0; 4]);
        for q in points.iter().chain([&[1.3, 2.1, 0.7]]) {
            let Some(at) = tri.locate(q, &mut start, 1e-12) else { continue };
            tri.barycentric(at, q, &mut c);
            prop_assert!(c.iter().all(|&c| c > -1e-9));
            for (k, q) in q.iter().enumerate() {
                let y: f64 = (0..4).map(|i| c[i] * points[tri.simplices()[4 * at + i] as usize][k]).sum();
                prop_assert!((y - q).abs() < 1e-9);
            }
        }
    }
}

#[test]
fn halfspaces_and_spheres() -> Result<(), Error> {
    // The square from 0 to 1 and a line that does not cut it.
    let square = matrix(
        &[
            1.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, -1.0, 0.0, 1.0, 1.0, -9.0,
        ],
        3,
    );
    let cut = HalfspaceIntersection::new(&square, &[0.5, 0.25], None, true)?;
    assert_eq!(cut.intersections()?.shape(), &[4, 2]);

    let axes = [
        1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0,
    ];
    let sphere = SphericalVoronoi::new(&matrix(&axes, 3), 1.0, &[0.0; 3], 1e-6)?;
    let areas = sphere.areas()?;
    assert!((areas.iter().sum::<f64>() - 4.0 * std::f64::consts::PI).abs() < 1e-12);

    let line = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 5.0, 5.0];
    for x in [&line[..], &[0.0, 0.0, 1.0, f64::NAN, 2.0, 1.0], &[]] {
        assert!(Delaunay::new(&matrix(x, 2), false, None).is_err());
        assert!(ConvexHull::new(&matrix(x, 2), HullOptions::default()).is_err());
    }
    Ok(())
}
