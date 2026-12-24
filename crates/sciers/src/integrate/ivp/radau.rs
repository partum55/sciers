//! The implicit Runge-Kutta method of the Radau IIA family of order 5.

#![allow(clippy::excessive_precision)] // The coefficients are as published.

use numers::Result;

use super::dense::Interpolant;
use super::jacobian::{Differencing, Factors, Matrix, factors, jacobian, solve};
use super::solver::{Jacobian, State, System, combine, least, most, norm};
use crate::field::Field;

const S6: f64 = 2.449489742783178;

/// Where the stages are.
const C: [f64; 3] = [(4.0 - S6) / 10.0, (4.0 + S6) / 10.0, 1.0];
const E: [f64; 3] = [
    (-13.0 - 7.0 * S6) / 3.0,
    (-13.0 + 7.0 * S6) / 3.0,
    -1.0 / 3.0,
];

// The matrix of the method is T L T^-1. L has one real eigenvalue and a pair of complex ones.

/// 3 + 3^(2/3) - 3^(1/3)
const MU_REAL: f64 = 3.637834252744496;
/// 3 + (3^(1/3) - 3^(2/3)) / 2 and -(3^(5/6) + 3^(7/6)) / 2
const MU_COMPLEX: (f64, f64) = (2.6810828736277523, -3.050430199247411);

const T: [[f64; 3]; 3] = [
    [
        0.09443876248897524,
        -0.14125529502095421,
        0.03002919410514742,
    ],
    [
        0.25021312296533332,
        0.20412935229379994,
        -0.38294211275726192,
    ],
    [1.0, 1.0, 0.0],
];
const TI: [[f64; 3]; 3] = [
    [
        4.17871859155190428,
        0.32768282076106237,
        0.52337644549944951,
    ],
    [
        -4.17871859155190428,
        -0.32768282076106237,
        0.47662355450055044,
    ],
    [
        0.50287263494578682,
        -2.57192694985560522,
        0.59603920482822492,
    ],
];

/// Of the powers of `x` inside a step, for each stage.
const P: [[f64; 3]; 3] = [
    [
        13.0 / 3.0 + 7.0 * S6 / 3.0,
        -23.0 / 3.0 - 22.0 * S6 / 3.0,
        10.0 / 3.0 + 5.0 * S6,
    ],
    [
        13.0 / 3.0 - 7.0 * S6 / 3.0,
        -23.0 / 3.0 + 22.0 * S6 / 3.0,
        10.0 / 3.0 - 5.0 * S6,
    ],
    [1.0 / 3.0, -8.0 / 3.0, 10.0 / 3.0],
];

const NEWTON_MAXITER: i32 = 6;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;

/// Three vectors, one for each stage.
type Stages<F> = Vec<Vec<F>>;

/// The factors of the two matrices of a step.
type Pair<F> = (Factors<F>, Factors<<F as Field>::Complexified>);

pub(super) struct Radau<F: Field> {
    f: Vec<F>,
    y_old: Vec<F>,
    /// The step and the error before the last ones.
    before: Option<(f64, f64)>,
    newton_tol: f64,
    jac_state: Differencing,
    j: Matrix<F>,
    current: bool,
    lu: Option<Pair<F>>,
    /// The solution inside the last step, with its bounds.
    sol: Option<(f64, f64, Interpolant<F>)>,
}

/// The tolerance of Newton's method.
pub(super) fn newton_tol(rtol: f64) -> f64 {
    most(10.0 * f64::EPSILON / rtol, least(0.03, rtol.sqrt()))
}

/// What Newton's method found: the stages less `y`, how many iterations it took, and how fast it
/// converged.
struct Newton<F> {
    z: Stages<F>,
    iterations: i32,
    rate: Option<f64>,
}

fn predict_factor(h: f64, before: Option<(f64, f64)>, error: f64) -> f64 {
    let multiplier = match before {
        Some((h_old, error_old)) if error != 0.0 => h / h_old * (error_old / error).powf(0.25),
        _ => 1.0,
    };
    least(1.0, multiplier) * error.powf(-0.25)
}

impl<F: Field> Radau<F> {
    pub fn new(s: &mut State<F>, system: &mut System<'_>, f: Vec<F>, rtol: f64) -> Result<Self> {
        let mut jac_state = Differencing::default();
        let j = jacobian(
            system,
            &mut s.counts,
            s.t,
            &s.y,
            Some(&f),
            &s.atol,
            &mut jac_state,
        )?;
        Ok(Radau {
            f,
            y_old: Vec::new(),
            before: None,
            newton_tol: newton_tol(rtol),
            jac_state,
            j,
            current: true,
            lu: None,
            sol: None,
        })
    }

    /// Newton's method for the stages, from `z`. Without convergence there is nothing.
    fn newton(
        &self,
        s: &mut State<F>,
        system: &mut System<'_>,
        h: f64,
        mut z: Stages<F>,
        scale: &[f64],
        lu: &Pair<F>,
    ) -> Result<Option<Newton<F>>> {
        let zero = vec![F::zero(); s.y.len()];
        let mix = |m: &[f64; 3], x: &Stages<F>| combine(&zero, 1.0, m, x);
        let mut w: Stages<F> = TI.iter().map(|m| mix(m, &z)).collect();
        let (m_real, m_re, m_im) = (MU_REAL / h, MU_COMPLEX.0 / h, MU_COMPLEX.1 / h);
        let mut norm_old: Option<f64> = None;
        for k in 0..NEWTON_MAXITER {
            let mut f = Vec::with_capacity(3);
            for (c, z) in C.iter().zip(&z) {
                let y: Vec<F> = s.y.iter().zip(z).map(|(&y, &z)| y + z).collect();
                f.push(s.counts.call(system, s.t + h * c, &y)?);
            }
            if !f.iter().flatten().all(|f| f.modulus().is_finite()) {
                break;
            }
            let real = combine(&mix(&TI[0], &f), -m_real, &[1.0], &w[..1]);
            let (re, im) = (mix(&TI[1], &f), mix(&TI[2], &f));
            let complex = (0..zero.len())
                .map(|i| {
                    let (a, b) = (w[1][i].re(), w[2][i].re());
                    F::Complexified::parts(
                        re[i].re() - (m_re * a - m_im * b),
                        im[i].re() - (m_re * b + m_im * a),
                    )
                })
                .collect();
            let complex = solve(&lu.1, complex)?;
            let dw = [
                solve(&lu.0, real)?,
                complex.iter().map(|x| F::parts(x.re(), 0.0)).collect(),
                complex.iter().map(|x| F::parts(x.im(), 0.0)).collect(),
            ];
            let size = norm(&dw.concat(), scale);
            let rate = norm_old.map(|old| size / old);
            if let Some(rate) = rate
                && (rate >= 1.0
                    || rate.powi(NEWTON_MAXITER - k) / (1.0 - rate) * size > self.newton_tol)
            {
                break;
            }
            for (w, dw) in w.iter_mut().zip(&dw) {
                for (w, &dw) in w.iter_mut().zip(dw) {
                    *w += dw;
                }
            }
            z = T.iter().map(|m| mix(m, &w)).collect();
            if size == 0.0 || rate.is_some_and(|r| r / (1.0 - r) * size < self.newton_tol) {
                return Ok(Some(Newton {
                    z,
                    iterations: k + 1,
                    rate,
                }));
            }
            norm_old = Some(size);
        }
        Ok(None)
    }

    pub fn step(&mut self, s: &mut State<F>, system: &mut System<'_>) -> Result<bool> {
        let min_step = s.min_step();
        let mut h_abs = s.h_abs;
        let mut before = self.before;
        if s.h_abs > s.max_step {
            (h_abs, before) = (s.max_step, None);
        } else if s.h_abs < min_step {
            (h_abs, before) = (min_step, None);
        }
        let constant = matches!(
            system.jac,
            Jacobian::Constant(_) | Jacobian::SparseConstant(_)
        );
        let mut rejected = false;
        let n = s.y.len();
        let (t_new, y_new, newton, error, safety) = loop {
            if h_abs.is_nan() || h_abs < min_step {
                return Ok(false);
            }
            let t_new = s.end(h_abs);
            let h = t_new - s.t;
            h_abs = h.abs();

            let z0: Stages<F> = match &self.sol {
                None => vec![vec![F::zero(); n]; 3],
                // The solution inside the last step goes on.
                Some((from, to, sol)) => C
                    .iter()
                    .map(|c| {
                        let at = sol.at(*from, *to, s.t + h * c);
                        at.iter().zip(&s.y).map(|(&a, &y)| a - y).collect()
                    })
                    .collect(),
            };
            let scale = s.scale(s.y.iter().map(|y| y.modulus()));
            let (newton, lu) = loop {
                let lu = match self.lu.take() {
                    Some(lu) => lu,
                    None => {
                        let mu = F::Complexified::parts(MU_COMPLEX.0 / h, MU_COMPLEX.1 / h);
                        (
                            factors(&mut s.counts, F::parts(MU_REAL / h, 0.0), -1.0, &self.j)?,
                            factors(&mut s.counts, mu, -1.0, &self.j)?,
                        )
                    }
                };
                let newton = self.newton(s, system, h, z0.clone(), &scale, &lu)?;
                if newton.is_some() || self.current || constant {
                    break (newton, lu);
                }
                self.j = jacobian(
                    system,
                    &mut s.counts,
                    s.t,
                    &s.y,
                    Some(&self.f),
                    &s.atol,
                    &mut self.jac_state,
                )?;
                self.current = true;
            };
            let Some(newton) = newton else {
                h_abs *= 0.5;
                continue;
            };

            let y_new: Vec<F> = s.y.iter().zip(&newton.z[2]).map(|(&y, &z)| y + z).collect();
            let ze = combine(&vec![F::zero(); n], 1.0 / h, &E, &newton.z);
            let plus = |f: &[F]| f.iter().zip(&ze).map(|(&f, &z)| f + z).collect::<Vec<F>>();
            let mut error = solve(&lu.0, plus(&self.f))?;
            let larger =
                s.y.iter()
                    .zip(&y_new)
                    .map(|(a, b)| a.modulus().max(b.modulus()));
            let scale = s.scale(larger);
            let mut size = norm(&error, &scale);
            let iterations = f64::from(newton.iterations);
            let most_iterations = 2.0 * f64::from(NEWTON_MAXITER);
            let safety = 0.9 * (most_iterations + 1.0) / (most_iterations + iterations);
            if rejected && size > 1.0 {
                let y: Vec<F> = s.y.iter().zip(&error).map(|(&y, &e)| y + e).collect();
                error = solve(&lu.0, plus(&s.counts.call(system, s.t, &y)?))?;
                size = norm(&error, &scale);
            }
            if size > 1.0 {
                let factor = predict_factor(h_abs, before, size);
                h_abs *= most(MIN_FACTOR, safety * factor);
                rejected = true;
            } else {
                self.lu = Some(lu);
                break (t_new, y_new, newton, size, safety);
            }
        };

        let slow = newton.iterations > 2 && newton.rate.is_some_and(|r| r > 1e-3);
        let again = !constant && slow;
        let mut factor = least(MAX_FACTOR, safety * predict_factor(h_abs, before, error));
        if !again && factor < 1.2 {
            factor = 1.0;
        } else {
            self.lu = None;
        }
        let f_new = s.counts.call(system, t_new, &y_new)?;
        if again {
            self.j = jacobian(
                system,
                &mut s.counts,
                t_new,
                &y_new,
                Some(&f_new),
                &s.atol,
                &mut self.jac_state,
            )?;
            self.current = true;
        } else if !constant {
            self.current = false;
        }
        self.before = Some((s.h_abs, error));
        s.h_abs = h_abs * factor;
        self.y_old = std::mem::replace(&mut s.y, y_new);
        self.f = f_new;
        let column = |j: usize| {
            let p = P.map(|p| p[j]);
            combine(&vec![F::zero(); n], 1.0, &p, &newton.z)
        };
        let sol = Interpolant::Powers {
            y_old: self.y_old.clone(),
            scale: 1.0,
            q: (0..3).map(column).collect(),
        };
        self.sol = Some((s.t, t_new, sol));
        s.t = t_new;
        Ok(true)
    }

    pub fn interpolant(&self) -> Interpolant<F> {
        let (_, _, sol) = self.sol.as_ref().expect("a step was made");
        sol.clone()
    }
}
