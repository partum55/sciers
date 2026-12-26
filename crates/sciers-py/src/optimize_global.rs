//! The global optimizers for `sciers/optimize`. The Python side hands over one object that holds the functions of the
//! problem and another that draws the random numbers.

use std::time::Duration;

use numers::Array;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use sciers::optimize::{
    self, Annealing, AnnealingOptions, AnnealingStop, Basin, BasinOptions, BasinStop, Bounds,
    DirectOptions, DirectProblem, DirectStop, Draws, Evolution, EvolutionOptions, EvolutionStatus,
    Generation, InitialPopulation, LocalMinimum, Mutation, Quenched, Strategy, Verdict,
    WolfeFailure, WolfeOptions,
};
use sciers::optimize::{Shgo, ShgoOptions, ShgoStop};

use crate::bridge::{Arg, to_python};
use crate::caller::{Caller, to_number};
use crate::optimize::Dict;

/// The generator of the caller: its methods give lists.
struct Random<'a, 'py> {
    caller: &'a Caller<'py>,
    source: Bound<'py, PyAny>,
}

impl<'py> Random<'_, 'py> {
    fn call<T>(&self, method: &str, args: impl pyo3::call::PyCallArgs<'py>) -> numers::Result<T>
    where
        T: for<'a> FromPyObject<'a, 'py, Error = PyErr>,
    {
        self.caller.keep(
            self.source
                .call_method1(method, args)
                .and_then(|y| y.extract()),
        )
    }
}

impl Draws for Random<'_, '_> {
    fn uniform(&mut self, n: usize) -> numers::Result<Vec<f64>> {
        self.call("uniform", (n,))
    }

    fn integers(&mut self, high: usize, n: usize) -> numers::Result<Vec<usize>> {
        self.call("integers", (high, n))
    }

    fn permutation(&mut self, n: usize) -> numers::Result<Vec<usize>> {
        self.call("permutation", (n,))
    }

    fn normal(&mut self, n: usize) -> numers::Result<Vec<f64>> {
        self.call("normal", (n,))
    }
}

/// `count` rows of points as an array.
fn rows(points: &[f64], n: usize) -> numers::Result<Array> {
    Array::from_vec(points.to_vec(), &[points.len() / n, n])
}

/// The numbers of an array of `float64`.
fn floats(y: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let array = y.extract::<Arg>()?.0;
    array
        .to_vec::<f64>()
        .ok_or_else(|| PyTypeError::new_err("expected real numbers of double precision"))
}

struct Problem<'a, 'py> {
    caller: &'a Caller<'py>,
    object: Bound<'py, PyAny>,
    n: usize,
    constrained: bool,
    report: bool,
}

impl<'py> Problem<'_, 'py> {
    fn points(&self, points: &[f64]) -> numers::Result<Bound<'py, PyAny>> {
        let py = self.object.py();
        self.caller.keep(py.check_signals())?;
        let points = rows(points, self.n)?;
        self.caller.keep(to_python(py, points))
    }
}

impl Evolution for Problem<'_, '_> {
    fn energies(&mut self, points: &[f64]) -> numers::Result<Vec<f64>> {
        let points = self.points(points)?;
        self.caller.keep(
            self.object
                .call_method1("energies", (points,))
                .and_then(|y| floats(&y)),
        )
    }

    fn violations(&mut self, points: &[f64]) -> numers::Result<Option<Vec<f64>>> {
        if !self.constrained {
            return Ok(None);
        }
        let points = self.points(points)?;
        self.caller.keep(
            self.object
                .call_method1("violations", (points,))
                .and_then(|y| floats(&y).map(Some)),
        )
    }

    fn mutate(
        &mut self,
        candidate: usize,
        population: &[f64],
        _draws: &mut dyn Draws,
    ) -> numers::Result<Vec<f64>> {
        let population = self.points(population)?;
        self.caller.keep(
            self.object
                .call_method1("mutate", (candidate, population))
                .and_then(|y| floats(&y)),
        )
    }

    fn generation(&mut self, state: &Generation) -> numers::Result<bool> {
        if !self.report {
            return Ok(false);
        }
        let py = self.object.py();
        let call = || {
            let state = generation_dict(py, state, self.n)?;
            self.object
                .call_method1("generation", (state,))?
                .is_truthy()
        };
        self.caller.keep(call())
    }
}

fn generation_dict<'py>(py: Python<'py>, g: &Generation, n: usize) -> Dict<'py> {
    let d = PyDict::new(py);
    let array = |x: &[f64]| to_python(py, Array::from_vec(x.to_vec(), &[x.len()]).expect("1-D"));
    d.set_item("x", array(&g.x)?)?;
    d.set_item("fun", g.fun)?;
    d.set_item("nfev", g.nfev)?;
    d.set_item("nit", g.nit)?;
    d.set_item("convergence", g.convergence)?;
    let population = rows(&g.population, n).map_err(|e| crate::error::to_py(py, e))?;
    d.set_item("population", to_python(py, population)?)?;
    d.set_item("population_energies", array(&g.energies)?)?;
    Ok(d)
}

/// `(status, lower, upper, state)`
type Evolved<'py> = (u8, Vec<f64>, Vec<f64>, Bound<'py, PyDict>);

#[pyfunction]
#[pyo3(signature = (problem, draws, lower, upper, strategy, maxiter, popsize, tol, atol, mutation, recombination,
                    initial, deferred, x0, integrality, vectorized, constrained, report))]
#[allow(clippy::too_many_arguments)]
fn differential_evolution<'py>(
    py: Python<'py>,
    problem: Bound<'py, PyAny>,
    draws: Bound<'py, PyAny>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    strategy: Option<(u8, bool)>,
    maxiter: usize,
    popsize: usize,
    tol: f64,
    atol: f64,
    mutation: (f64, f64),
    recombination: f64,
    initial: Bound<'py, PyAny>,
    deferred: bool,
    x0: Option<Vec<f64>>,
    integrality: Vec<bool>,
    vectorized: bool,
    constrained: bool,
    report: bool,
) -> PyResult<Evolved<'py>> {
    let caller = Caller::new(py);
    let strategy = match strategy {
        None => Strategy::Custom,
        Some((rule, exponential)) => {
            let rule = [
                Mutation::Best1,
                Mutation::Rand1,
                Mutation::RandToBest1,
                Mutation::CurrentToBest1,
                Mutation::Best2,
                Mutation::Rand2,
            ][rule as usize];
            if exponential {
                Strategy::Exponential(rule)
            } else {
                Strategy::Binomial(rule)
            }
        }
    };
    let initial = match initial.extract::<String>() {
        Ok(name) if name == "random" => InitialPopulation::Random,
        Ok(_) => InitialPopulation::LatinHypercube,
        // A tuple holds points of the unit cube.
        Err(_) => match initial.cast::<PyTuple>() {
            Ok(unit) => InitialPopulation::Unit(floats(&unit.get_item(0)?)?),
            Err(_) => InitialPopulation::Points(floats(&initial)?),
        },
    };
    let options = EvolutionOptions {
        strategy,
        maxiter,
        popsize,
        tol,
        atol,
        mutation,
        recombination,
        initial,
        deferred,
        x0,
        integrality,
        vectorized,
    };
    let n = lower.len();
    let mut object = Problem {
        caller: &caller,
        object: problem,
        n,
        constrained,
        report,
    };
    let mut draws = Random {
        caller: &caller,
        source: draws,
    };
    let bounds = Bounds { lower, upper };
    let r = optimize::differential_evolution(&mut object, &bounds, &options, &mut draws);
    let r = caller.finish(r)?;
    let status = match r.status {
        EvolutionStatus::Converged => 0,
        EvolutionStatus::MaxIterations => 1,
        EvolutionStatus::Stopped => 2,
    };
    let state = generation_dict(py, &r.last, n)?;
    Ok((status, r.bounds.lower, r.bounds.upper, state))
}

/// One point of a problem as an array, after letting Ctrl-C through.
fn point<'py>(
    caller: &Caller<'py>,
    py: Python<'py>,
    x: &[f64],
) -> numers::Result<Bound<'py, PyAny>> {
    caller.keep(py.check_signals())?;
    let x = Array::from_vec(x.to_vec(), &[x.len()])?;
    caller.keep(to_python(py, x))
}

/// `(x, fun, nfev, njev, nhev)` of a local minimization.
type Local<'py> = (Bound<'py, PyAny>, f64, usize, usize, usize);

struct Annealer<'a, 'py> {
    caller: &'a Caller<'py>,
    object: Bound<'py, PyAny>,
}

impl Annealing for Annealer<'_, '_> {
    fn energy(&mut self, x: &[f64]) -> numers::Result<f64> {
        let x = point(self.caller, self.object.py(), x)?;
        self.caller.keep(
            self.object
                .call_method1("energy", (x,))
                .and_then(|y| to_number(&y)),
        )
    }

    fn minimize(&mut self, x: &[f64], _bounds: &Bounds) -> numers::Result<LocalMinimum> {
        let x = point(self.caller, self.object.py(), x)?;
        let call = || {
            let y = self.object.call_method1("minimize", (x,))?;
            let (x, fun, nfev, njev, nhev): Local<'_> = y.extract()?;
            Ok(LocalMinimum {
                x: floats(&x)?,
                fun,
                nfev,
                njev,
                nhev,
            })
        };
        self.caller.keep(call())
    }

    fn found(&mut self, x: &[f64], fun: f64, context: u8) -> numers::Result<bool> {
        let x = point(self.caller, self.object.py(), x)?;
        self.caller.keep(
            self.object
                .call_method1("found", (x, fun, context))
                .and_then(|y| y.is_truthy()),
        )
    }
}

/// `(x, fun, nit, nfev, njev, nhev, stop)`
type Annealed7<'py> = (Bound<'py, PyAny>, f64, usize, usize, usize, usize, u8);

#[pyfunction]
#[pyo3(signature = (problem, draws, lower, upper, maxiter, initial_temp, restart_temp_ratio, visit, accept, maxfun,
                    no_local_search, x0))]
#[allow(clippy::too_many_arguments)]
fn dual_annealing<'py>(
    py: Python<'py>,
    problem: Bound<'py, PyAny>,
    draws: Bound<'py, PyAny>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    maxiter: usize,
    initial_temp: f64,
    restart_temp_ratio: f64,
    visit: f64,
    accept: f64,
    maxfun: usize,
    no_local_search: bool,
    x0: Option<Vec<f64>>,
) -> PyResult<Annealed7<'py>> {
    let caller = Caller::new(py);
    let options = AnnealingOptions {
        maxiter,
        initial_temp,
        restart_temp_ratio,
        visit,
        accept,
        maxfun,
        no_local_search,
        x0,
    };
    let mut object = Annealer {
        caller: &caller,
        object: problem,
    };
    let mut draws = Random {
        caller: &caller,
        source: draws,
    };
    let bounds = Bounds { lower, upper };
    let r = optimize::dual_annealing(&mut object, &bounds, &options, &mut draws);
    let r = caller.finish(r)?;
    let stop = match r.stop {
        AnnealingStop::MaxIterations => 0,
        AnnealingStop::Callback => 1,
        AnnealingStop::MaxCallsAnnealing => 2,
        AnnealingStop::MaxCallsLocal => 3,
        AnnealingStop::MaxCallsDual => 4,
    };
    let x = to_python(
        py,
        Array::from_vec(r.x.clone(), &[r.x.len()]).map_err(|e| crate::error::to_py(py, e))?,
    )?;
    Ok((x, r.fun, r.nit, r.nfev, r.njev, r.nhev, stop))
}

struct Hopping<'a, 'py> {
    caller: &'a Caller<'py>,
    object: Bound<'py, PyAny>,
}

impl<'py> Hopping<'_, 'py> {
    fn call(
        &self,
        method: &str,
        args: impl pyo3::call::PyCallArgs<'py>,
    ) -> numers::Result<Bound<'py, PyAny>> {
        self.caller.keep(self.object.call_method1(method, args))
    }
}

/// The Python object keeps the results of its minimizations, so the core only needs what it compares.
impl Basin for Hopping<'_, '_> {
    fn minimize(&mut self, x: &[f64]) -> numers::Result<Quenched> {
        let x = point(self.caller, self.object.py(), x)?;
        let y = self.call("minimize", (x,))?;
        let found: PyResult<(Bound<'_, PyAny>, f64, bool)> = y.extract();
        let (x, fun, success) = self.caller.keep(found)?;
        let x = self.caller.keep(floats(&x))?;
        Ok(Quenched { x, fun, success })
    }

    fn step(&mut self, x: &[f64]) -> numers::Result<Option<Vec<f64>>> {
        let x = point(self.caller, self.object.py(), x)?;
        let y = self.call("step", (x,))?;
        self.caller.keep(floats(&y).map(Some))
    }

    fn adapt(&mut self, rate: f64, grow: bool) -> numers::Result<()> {
        self.call("adapt", (rate, grow)).map(drop)
    }

    fn test(&mut self, _new: &Quenched, _old: &Quenched) -> numers::Result<Verdict> {
        let y = self.call("test", ())?;
        Ok(match self.caller.keep(y.extract::<u8>())? {
            0 => Verdict::Accept,
            1 => Verdict::Reject,
            _ => Verdict::Force,
        })
    }

    fn lowest(&mut self) -> numers::Result<()> {
        self.call("lowest", ()).map(drop)
    }

    fn found(&mut self, _trial: &Quenched, accepted: bool) -> numers::Result<bool> {
        let y = self.call("found", (accepted,))?;
        self.caller.keep(y.is_truthy())
    }
}

/// `(nit, failures, stop)`
#[pyfunction]
#[pyo3(signature = (problem, draws, x0, niter, temperature, stepsize, interval, niter_success, target_accept_rate,
                    stepwise_factor))]
#[allow(clippy::too_many_arguments)]
fn basinhopping<'py>(
    py: Python<'py>,
    problem: Bound<'py, PyAny>,
    draws: Bound<'py, PyAny>,
    x0: Vec<f64>,
    niter: usize,
    temperature: f64,
    stepsize: f64,
    interval: usize,
    niter_success: usize,
    target_accept_rate: f64,
    stepwise_factor: f64,
) -> PyResult<(usize, usize, u8)> {
    let caller = Caller::new(py);
    let options = BasinOptions {
        niter,
        temperature,
        stepsize,
        interval,
        niter_success: Some(niter_success),
        target_accept_rate,
        stepwise_factor,
    };
    let mut object = Hopping {
        caller: &caller,
        object: problem,
    };
    let mut draws = Random {
        caller: &caller,
        source: draws,
    };
    let r = optimize::basinhopping(&mut object, &x0, &options, &mut draws);
    let r = caller.finish(r)?;
    let stop = match r.stop {
        BasinStop::Iterations => 0,
        BasinStop::Unchanged => 1,
        BasinStop::Callback => 2,
    };
    Ok((r.nit, r.failures, stop))
}

/// `(step, value, start, slope, failure)`
type Wolfe = (Option<f64>, Option<f64>, Option<f64>, Option<f64>, u8);

#[pyfunction]
#[pyo3(signature = (phi, derphi, accept, start, previous, slope, c1, c2, amax, maxiter))]
#[allow(clippy::too_many_arguments)]
fn line_search_wolfe<'py>(
    py: Python<'py>,
    phi: Bound<'py, PyAny>,
    derphi: Bound<'py, PyAny>,
    accept: Bound<'py, PyAny>,
    start: Option<f64>,
    previous: Option<f64>,
    slope: f64,
    c1: f64,
    c2: f64,
    amax: Option<f64>,
    maxiter: usize,
) -> PyResult<Wolfe> {
    let caller = Caller::new(py);
    let mut phi = |s: f64| {
        caller.keep(py.check_signals())?;
        caller.number(&phi, s)
    };
    let mut derphi = |s: f64| caller.number(&derphi, s);
    let mut accept = |s: f64, f: f64| caller.keep(accept.call1((s, f)).and_then(|y| y.is_truthy()));
    let options = WolfeOptions {
        c1,
        c2,
        amax,
        maxiter,
    };
    let r = optimize::line_search_wolfe(
        &mut phi,
        &mut derphi,
        start,
        previous,
        Some(slope),
        options,
        &mut accept,
    );
    let r = caller.finish(r)?;
    let failure = match r.failure {
        None => 0,
        Some(WolfeFailure::Rounding) => 1,
        Some(WolfeFailure::BeyondMax) => 2,
        Some(WolfeFailure::Doublings) => 3,
    };
    Ok((r.step, r.value, r.start, r.slope, failure))
}

/// The objective and the callback of `direct`.
struct Cutting<'a, 'py> {
    caller: &'a Caller<'py>,
    py: Python<'py>,
    fun: Bound<'py, PyAny>,
    callback: Option<Bound<'py, PyAny>>,
}

impl DirectProblem for Cutting<'_, '_> {
    fn value(&mut self, x: &[f64]) -> numers::Result<f64> {
        let x = point(self.caller, self.py, x)?;
        let y = self.caller.keep(self.fun.call1((x,)))?;
        self.caller.keep(y.extract())
    }

    fn iteration(&mut self, best: &[f64]) -> numers::Result<()> {
        if let Some(callback) = &self.callback {
            let x = point(self.caller, self.py, best)?;
            self.caller.keep(callback.call1((x,)))?;
        }
        Ok(())
    }
}

/// `(x, fun, status, nfev, nit)`, the status as SciPy numbers it.
type Cut = (Vec<f64>, f64, i8, usize, usize);

#[pyfunction]
#[pyo3(signature = (fun, callback, lower, upper, eps, maxfun, maxiter, locally_biased, f_min, f_min_rtol,
                    vol_tol, len_tol))]
#[allow(clippy::too_many_arguments)]
fn direct<'py>(
    py: Python<'py>,
    fun: Bound<'py, PyAny>,
    callback: Option<Bound<'py, PyAny>>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    eps: f64,
    maxfun: usize,
    maxiter: usize,
    locally_biased: bool,
    f_min: f64,
    f_min_rtol: f64,
    vol_tol: f64,
    len_tol: f64,
) -> PyResult<Cut> {
    let caller = Caller::new(py);
    let options = DirectOptions {
        eps,
        maxfun: Some(maxfun),
        maxiter,
        locally_biased,
        f_min,
        f_min_rtol,
        vol_tol,
        len_tol,
    };
    let mut problem = Cutting {
        caller: &caller,
        py,
        fun,
        callback,
    };
    let r = optimize::direct(&mut problem, &Bounds { lower, upper }, &options);
    let r = caller.finish(r)?;
    let status = match r.stop {
        DirectStop::MaxEvaluations => 1,
        DirectStop::MaxIterations => 2,
        DirectStop::KnownMinimum => 3,
        DirectStop::Volume => 4,
        DirectStop::Length => 5,
        DirectStop::NoRoom => -4,
        DirectStop::MaxLevels => -6,
    };
    Ok((r.x, r.fun, status, r.nfev, r.nit))
}

/// The values of the objective and the local searches of `shgo`.
struct Sampled<'a, 'py> {
    caller: &'a Caller<'py>,
    py: Python<'py>,
    values: Bound<'py, PyAny>,
    minimize: Bound<'py, PyAny>,
    sample: Option<Bound<'py, PyAny>>,
}

impl Shgo for Sampled<'_, '_> {
    fn values(&mut self, points: &[Vec<f64>]) -> numers::Result<Vec<Option<f64>>> {
        self.caller.keep(self.py.check_signals())?;
        let n = points.first().map_or(0, Vec::len);
        let points = self
            .caller
            .keep(to_python(self.py, rows(&points.concat(), n)?))?;
        let y = self.caller.keep(self.values.call1((points,)))?;
        self.caller.keep(y.extract())
    }

    fn sample(&mut self, count: usize, found: &[Vec<f64>]) -> numers::Result<Vec<Vec<f64>>> {
        let points = match &self.sample {
            Some(sample) => sample.call1((count, found.to_vec())),
            None => return Ok(Vec::new()),
        };
        self.caller.keep(points.and_then(|x| x.extract()))
    }

    fn minimize(&mut self, x: &[f64], bounds: &Bounds) -> numers::Result<(Vec<f64>, f64)> {
        let x = point(self.caller, self.py, x)?;
        let args = (x, bounds.lower.clone(), bounds.upper.clone());
        let y = self.caller.keep(self.minimize.call1(args))?;
        let found: PyResult<(Bound<'_, PyAny>, f64)> = y.extract();
        let (x, fun) = self.caller.keep(found)?;
        Ok((self.caller.keep(floats(&x))?, fun))
    }
}

/// `(the minima, their values, the lowest vertex, nit, nfev, points, stop)`
type Minima = (
    Vec<Vec<f64>>,
    Vec<f64>,
    Option<(Vec<f64>, f64)>,
    usize,
    usize,
    usize,
    u8,
);

#[pyfunction]
#[pyo3(signature = (values, minimize, lower, upper, points, iterations, max_iterations, max_evaluations,
                    max_points, max_time, f_min, f_tol, min_homology_growth, minimize_every_iteration,
                    local_iterations, sample))]
#[allow(clippy::too_many_arguments)]
fn shgo<'py>(
    py: Python<'py>,
    values: Bound<'py, PyAny>,
    minimize: Bound<'py, PyAny>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    points: Option<usize>,
    iterations: Option<usize>,
    max_iterations: Option<usize>,
    max_evaluations: Option<usize>,
    max_points: Option<usize>,
    max_time: Option<f64>,
    f_min: Option<f64>,
    f_tol: f64,
    min_homology_growth: Option<i64>,
    minimize_every_iteration: bool,
    local_iterations: usize,
    sample: Option<Bound<'py, PyAny>>,
) -> PyResult<Minima> {
    let caller = Caller::new(py);
    let options = ShgoOptions {
        points,
        iterations,
        max_iterations,
        max_evaluations,
        max_points,
        // A time that is no number or is infinite is never reached.
        max_time: max_time.and_then(|t| Duration::try_from_secs_f64(t.max(0.0)).ok()),
        f_min,
        f_tol,
        min_homology_growth,
        minimize_every_iteration,
        local_iterations,
        sampled: sample.is_some(),
    };
    let mut problem = Sampled {
        caller: &caller,
        py,
        values,
        minimize,
        sample,
    };
    let r = optimize::shgo(&mut problem, &Bounds { lower, upper }, &options);
    let r = caller.finish(r)?;
    let stop = match r.stop {
        ShgoStop::Done => 0,
        ShgoStop::Exhausted => 1,
        ShgoStop::TooManyPoints => 2,
    };
    let (x, fun) = r.minima.into_iter().unzip();
    Ok((x, fun, r.lowest, r.nit, r.nfev, r.points, stop))
}

pub(crate) fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(shgo, m)?)?;
    m.add_function(wrap_pyfunction!(direct, m)?)?;
    m.add_function(wrap_pyfunction!(differential_evolution, m)?)?;
    m.add_function(wrap_pyfunction!(dual_annealing, m)?)?;
    m.add_function(wrap_pyfunction!(basinhopping, m)?)?;
    m.add_function(wrap_pyfunction!(line_search_wolfe, m)?)?;
    Ok(())
}
