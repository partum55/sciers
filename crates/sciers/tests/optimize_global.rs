//! The global optimizers from Rust.

use numers::random::Generator;
use sciers::Array;
use sciers::optimize::{
    AnnealingOptions, AnnealingStop, BasinOptions, BasinStop, Bounds, Derivative, DirectOptions,
    DirectStop, Evolution, EvolutionOptions, EvolutionStatus, InitialPopulation, QuasiNewton,
    Quenched, ShgoOptions, ShgoStop, Status, WolfeOptions, basinhopping, bfgs, brute,
    differential_evolution, direct, dual_annealing, line_search_wolfe, shgo,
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

#[test]
fn basins_grids_and_line_search() -> sciers::Result<()> {
    let mut quench = |x: &[f64]| {
        let mut f = |x: &Array| Ok(valley(&x.to_vec::<f64>().unwrap())[0]);
        let x0 = Array::from_vec(x.to_vec(), &[x.len()])?;
        let m = bfgs(
            &mut f,
            &x0,
            Derivative::default(),
            QuasiNewton::default(),
            None,
        )?;
        Ok(Quenched {
            x: m.x.to_vec::<f64>().unwrap(),
            fun: m.fun,
            success: m.status == Status::Converged,
        })
    };
    let options = BasinOptions {
        niter: 10,
        niter_success: Some(3),
        ..BasinOptions::default()
    };
    let r = basinhopping(
        &mut quench,
        &[-1.0, 1.0],
        &options,
        &mut Generator::from_u64(0),
    )?;
    assert_eq!(r.stop, BasinStop::Unchanged);
    assert!(r.lowest.fun < 1e-8);

    let axis: Vec<f64> = (0..=6).map(|i| f64::from(i) - 3.0).collect();
    let r = brute(&mut |x| Ok(valley(x)[0]), &[axis.clone(), axis])?;
    assert_eq!((r.x, r.fun, r.values.len()), (vec![1.0, 1.0], 0.0, 49));
    assert!(brute(&mut |_| Ok(0.0), &[]).is_err());

    let found = line_search_wolfe(
        &mut |_| Ok(f64::NAN),
        &mut |_| Ok(f64::NAN),
        None,
        None,
        None,
        WolfeOptions::default(),
        &mut |_, _| Ok(true),
    )?;
    assert!(found.slope.is_none());
    Ok(())
}

#[test]
fn direct_cuts_down_to_the_minimum() -> Result<(), sciers::Error> {
    let bounds = Bounds {
        lower: vec![-4.0, -3.0],
        upper: vec![5.0, 6.0],
    };
    let mut f = |x: &[f64]| Ok(valley(x)[0]);
    for locally_biased in [true, false] {
        let options = DirectOptions {
            locally_biased,
            ..Default::default()
        };
        let r = direct(&mut f, &bounds, &options)?;
        assert!(r.fun < 1e-4, "{} at {:?}", r.fun, r.x);
    }
    // All values alike, or none a number: it must end.
    for value in [1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let r = direct(
            &mut |_: &[f64]| Ok(value),
            &bounds,
            &DirectOptions::default(),
        )?;
        assert!(r.stop != DirectStop::NoRoom && r.nit <= 1000);
    }
    let none = Bounds {
        lower: vec![],
        upper: vec![],
    };
    assert!(direct(&mut f, &none, &DirectOptions::default()).is_err());
    Ok(())
}

#[test]
fn shgo_finds_the_minima_and_ends() -> Result<(), sciers::Error> {
    let bounds = Bounds {
        lower: vec![-4.0, -3.0],
        upper: vec![5.0, f64::INFINITY],
    };
    let mut near = Bounds {
        lower: vec![-4.0, -3.0],
        upper: vec![5.0, 6.0],
    };
    let mut f = |x: &[f64]| Ok(valley(x)[0]);
    let options = ShgoOptions {
        points: None,
        iterations: Some(3),
        ..Default::default()
    };
    let r = shgo(&mut f, &near, &options)?;
    assert_eq!((r.stop, r.nit), (ShgoStop::Done, 3));
    assert!(r.minima[0].1 < 1e-6, "{:?}", r.minima);
    // Nothing to stop at: a minimum that is never reached, of an objective that is never a number.
    let never = ShgoOptions {
        iterations: None,
        f_min: Some(-1.0),
        ..Default::default()
    };
    for value in [f64::NAN, f64::INFINITY] {
        let r = shgo(&mut |_: &[f64]| Ok(value), &near, &never)?;
        assert_eq!(r.stop, ShgoStop::TooManyPoints);
        assert!(r.lowest.is_none());
    }
    // A box that is a point cannot be halved.
    near.upper.clone_from(&near.lower);
    assert_eq!(shgo(&mut f, &near, &never)?.stop, ShgoStop::Exhausted);
    assert!(shgo(&mut f, &bounds, &ShgoOptions::default()).is_ok());
    Ok(())
}
