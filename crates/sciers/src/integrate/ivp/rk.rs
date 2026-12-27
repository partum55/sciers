//! The explicit Runge-Kutta methods.

use numers::Result;

use super::dense::Interpolant;
use super::dop853;
use super::solver::{Method, State, System, combine, least, most, norm};
use crate::field::Field;
use crate::integrate::by;

const SAFETY: f64 = 0.9;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;

/// The coefficients of a method. The last stage is the function at the end of the step.
pub(super) struct Tableau {
    /// 1 more than the order of the error estimate.
    error_order: f64,
    pub c: &'static [f64],
    pub a: &'static [&'static [f64]],
    pub b: &'static [f64],
    /// Of the error; none for DOP853, which has its own estimate.
    pub e: &'static [f64],
    /// Of the powers of `x` inside a step, for each stage.
    p: &'static [[f64; 4]],
}

const RK23: Tableau = Tableau {
    error_order: 3.0,
    c: &[0.0, 1.0 / 2.0, 3.0 / 4.0],
    a: &[&[], &[1.0 / 2.0], &[0.0, 3.0 / 4.0]],
    b: &[2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0],
    e: &[5.0 / 72.0, -1.0 / 12.0, -1.0 / 9.0, 1.0 / 8.0],
    p: &[
        [1.0, -4.0 / 3.0, 5.0 / 9.0, 0.0],
        [0.0, 1.0, -2.0 / 3.0, 0.0],
        [0.0, 4.0 / 3.0, -8.0 / 9.0, 0.0],
        [0.0, -1.0, 1.0, 0.0],
    ],
};

pub(super) const RK45: Tableau = Tableau {
    error_order: 5.0,
    c: &[0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0],
    a: &[
        &[],
        &[1.0 / 5.0],
        &[3.0 / 40.0, 9.0 / 40.0],
        &[44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0],
        &[
            19372.0 / 6561.0,
            -25360.0 / 2187.0,
            64448.0 / 6561.0,
            -212.0 / 729.0,
        ],
        &[
            9017.0 / 3168.0,
            -355.0 / 33.0,
            46732.0 / 5247.0,
            49.0 / 176.0,
            -5103.0 / 18656.0,
        ],
    ],
    b: &[
        35.0 / 384.0,
        0.0,
        500.0 / 1113.0,
        125.0 / 192.0,
        -2187.0 / 6784.0,
        11.0 / 84.0,
    ],
    e: &[
        -71.0 / 57600.0,
        0.0,
        71.0 / 16695.0,
        -71.0 / 1920.0,
        17253.0 / 339200.0,
        -22.0 / 525.0,
        1.0 / 40.0,
    ],
    p: &[
        [
            1.0,
            -8048581381.0 / 2820520608.0,
            8663915743.0 / 2820520608.0,
            -12715105075.0 / 11282082432.0,
        ],
        [0.0; 4],
        [
            0.0,
            131558114200.0 / 32700410799.0,
            -68118460800.0 / 10900136933.0,
            87487479700.0 / 32700410799.0,
        ],
        [
            0.0,
            -1754552775.0 / 470086768.0,
            14199869525.0 / 1410260304.0,
            -10690763975.0 / 1880347072.0,
        ],
        [
            0.0,
            127303824393.0 / 49829197408.0,
            -318862633887.0 / 49829197408.0,
            701980252875.0 / 199316789632.0,
        ],
        [
            0.0,
            -282668133.0 / 205662961.0,
            2019193451.0 / 616988883.0,
            -1453857185.0 / 822651844.0,
        ],
        [
            0.0,
            40617522.0 / 29380423.0,
            -110615467.0 / 29380423.0,
            69997945.0 / 29380423.0,
        ],
    ],
};

pub(super) const DOP853: Tableau = Tableau {
    error_order: 8.0,
    c: dop853::C,
    a: dop853::A,
    b: dop853::B,
    e: &[],
    p: &[],
};

impl Tableau {
    /// The norm of the error of a step, with the function at its stages and, but for DOP853, at
    /// the end.
    pub fn error<T: Field>(&self, h: f64, k: &[Vec<T>], scale: &[f64]) -> f64 {
        let zero = vec![T::zero(); scale.len()];
        if !self.e.is_empty() {
            return norm(&combine(&zero, h, self.e, k), scale);
        }
        let n = scale.len() as f64;
        let square = |e: &[f64]| norm(&combine(&zero, 1.0, e, k), scale).powi(2) * n;
        let (fifth, third) = (square(dop853::E5), square(&dop853::e3()));
        if fifth == 0.0 && third == 0.0 {
            return 0.0;
        }
        h.abs() * fifth / ((fifth + 0.01 * third) * n).sqrt()
    }
}

pub(super) struct RungeKutta<T> {
    tableau: &'static Tableau,
    /// The function at `y`.
    f: Vec<T>,
    /// The function at the stages of the last step.
    k: Vec<Vec<T>>,
    y_old: Vec<T>,
    h: f64,
}

impl<T: Field> RungeKutta<T> {
    pub fn new(method: Method, f: Vec<T>) -> Self {
        RungeKutta {
            tableau: match method {
                Method::Rk23 => &RK23,
                Method::Dop853 => &DOP853,
                _ => &RK45,
            },
            f,
            k: Vec::new(),
            y_old: Vec::new(),
            h: 0.0,
        }
    }

    pub fn step(&mut self, s: &mut State<T>, system: &mut System<'_>) -> Result<bool> {
        let RungeKutta { tableau, .. } = *self;
        let min_step = s.min_step();
        let mut h_abs = if s.h_abs > s.max_step {
            s.max_step
        } else {
            most(s.h_abs, min_step)
        };
        let exponent = -1.0 / tableau.error_order;
        let mut rejected = false;
        loop {
            // Also if it is NaN.
            if h_abs.is_nan() || h_abs < min_step {
                return Ok(false);
            }
            let t_new = s.end(h_abs);
            let h = t_new - s.t;
            h_abs = h.abs();

            self.k.clear();
            self.k.push(self.f.clone());
            for (a, c) in tableau.a.iter().zip(tableau.c).skip(1) {
                let y = combine(&s.y, h, a, &self.k);
                let f = s.counts.call(system, s.t + c * h, &y)?;
                self.k.push(f);
            }
            let y_new = combine(&s.y, h, tableau.b, &self.k);
            let f_new = s.counts.call(system, s.t + h, &y_new)?;
            self.k.push(f_new.clone());

            let larger =
                s.y.iter()
                    .zip(&y_new)
                    .map(|(a, b)| a.modulus().max(b.modulus()));
            let scale = s.scale(larger);
            let error = tableau.error(h, &self.k, &scale);
            if error < 1.0 {
                let mut factor = if error == 0.0 {
                    MAX_FACTOR
                } else {
                    least(MAX_FACTOR, SAFETY * error.powf(exponent))
                };
                if rejected {
                    factor = least(1.0, factor);
                }
                self.y_old = std::mem::replace(&mut s.y, y_new);
                self.f = f_new;
                self.h = h;
                s.t = t_new;
                s.h_abs = h_abs * factor;
                return Ok(true);
            }
            h_abs *= most(MIN_FACTOR, SAFETY * error.powf(exponent));
            rejected = true;
        }
    }

    pub fn interpolant(
        &mut self,
        s: &mut State<T>,
        system: &mut System<'_>,
        t_old: f64,
    ) -> Result<Interpolant<T>> {
        let y_old = self.y_old.clone();
        let zero = vec![T::zero(); y_old.len()];
        let h = self.h;
        if !self.tableau.p.is_empty() {
            let column = |j: usize| {
                let p: Vec<f64> = self.tableau.p.iter().map(|p| p[j]).collect();
                combine(&zero, 1.0, &p, &self.k)
            };
            return Ok(Interpolant::Powers {
                scale: h,
                q: (0..4).map(column).collect(),
                y_old,
            });
        }
        self.k.truncate(dop853::C.len() + 1);
        for (a, c) in dop853::A_EXTRA.iter().zip(dop853::C_EXTRA) {
            let y = combine(&y_old, h, a, &self.k);
            let f = s.counts.call(system, t_old + c * h, &y)?;
            self.k.push(f);
        }
        let ends = s.y.iter().zip(&y_old).zip(self.k[0].iter().zip(&self.f));
        let mut f = vec![Vec::new(); 3];
        for ((&y, &y_old), (&f_old, &f_new)) in ends {
            let delta = y - y_old;
            f[0].push(delta);
            f[1].push(by(f_old, h) - delta);
            f[2].push(by(delta, 2.0) - by(f_new + f_old, h));
        }
        f.extend(dop853::D.iter().map(|d| combine(&zero, h, d, &self.k)));
        Ok(Interpolant::Nested { y_old, f })
    }
}
