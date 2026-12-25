//! The global optimizers from Rust.

use numers::random::Generator;
use sciers::optimize::{
    AnnealingOptions, AnnealingStop, Bounds, Evolution, EvolutionOptions, EvolutionStatus,
    InitialPopulation, differential_evolution, dual_annealing,
};

/// Least at (1, 1).
fn valley(points: &[f64]) -> Vec<f64> {
    points
        .chunks(2)
        .map(|x| (x[0] - 1.0).powi(2) + 10.0 * (x[1] - x[0] * x[0]).powi(2))
        .collect()
}

fn square() -> Bounds {
    Bounds {
        lower: vec![-3.0; 2],
        upper: vec![3.0; 2],
    }
}

/// Inside the disc of radius one half.
struct Disc;

impl Evolution for Disc {
    fn energies(&mut self, points: &[f64]) -> sciers::Result<Vec<f64>> {
        Ok(valley(points))
    }

    fn violations(&mut self, points: &[f64]) -> sciers::Result<Option<Vec<f64>>> {
        let excess = |x: &[f64]| (x[0] * x[0] + x[1] * x[1] - 0.25).max(0.0);
        Ok(Some(points.chunks(2).map(excess).collect()))
    }
}

#[test]
fn evolution() -> sciers::Result<()> {
    let mut free = |points: &[f64]| Ok(valley(points));
    let mut rng = Generator::from_u64(0);
    let options = EvolutionOptions::default();
    let r = differential_evolution(&mut free, &square(), &options, &mut rng)?;
    assert_eq!(r.status, EvolutionStatus::Converged);
    assert!(r.last.fun < 1e-6 && (r.last.x[0] - 1.0).abs() < 1e-2);

    let options = EvolutionOptions {
        deferred: true,
        initial: InitialPopulation::Random,
        ..EvolutionOptions::default()
    };
    let r = differential_evolution(&mut Disc, &square(), &options, &mut rng)?;
    assert!(r.last.x[0].hypot(r.last.x[1]) <= 0.5 + 1e-12);

    let mut nothing = |points: &[f64]| Ok(vec![f64::NAN; points.len() / 2]);
    let options = EvolutionOptions {
        maxiter: 3,
        ..EvolutionOptions::default()
    };
    let r = differential_evolution(&mut nothing, &square(), &options, &mut rng)?;
    assert_eq!(r.status, EvolutionStatus::MaxIterations);
    assert!(r.last.fun.is_infinite());
    Ok(())
}

#[test]
fn annealing() -> sciers::Result<()> {
    let mut f = |x: &[f64]| Ok(valley(x)[0]);
    let options = AnnealingOptions {
        maxiter: 100,
        ..AnnealingOptions::default()
    };
    let r = dual_annealing(&mut f, &square(), &options, &mut Generator::from_u64(0))?;
    assert_eq!(r.stop, AnnealingStop::MaxIterations);
    assert!(r.fun < 1e-8 && r.nit == 100);

    let mut nothing = |_: &[f64]| Ok(f64::NAN);
    assert!(
        dual_annealing(
            &mut nothing,
            &square(),
            &options,
            &mut Generator::from_u64(0)
        )
        .is_err()
    );
    Ok(())
}
