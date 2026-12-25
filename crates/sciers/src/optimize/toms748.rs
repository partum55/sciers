//! `scipy.optimize.toms748`: Algorithm 748 of Alefeld, Potra and Shi, which keeps a bracket and
//! steps by interpolation.

use numers::Result;

use super::NumberFn;
use super::roots::{Root, RootOptions, RootStatus};
use super::vector::value;

/// Whether all values differ by more than `atol`, are finite and not 0.
fn distinct(f: [f64; 4], atol: f64) -> bool {
    f.iter().all(|&v| v != 0.0 && v.is_finite())
        && (0..3).all(|i| (i + 1..4).all(|j| (f[i] - f[j]).abs() > atol))
}

fn close(a: f64, b: f64, atol: f64, rtol: f64) -> bool {
    a == b || (a.is_finite() && b.is_finite() && (a - b).abs() <= atol + rtol * b.abs())
}

/// The value at 0 of the cubic through the points with `x` and `f` changed places.
fn inverse_cubic(x: [f64; 4], f: [f64; 4]) -> f64 {
    // Neville's scheme.
    let mut q = [[0.0; 4]; 4];
    let mut d = [[0.0; 4]; 4];
    for i in 0..4 {
        q[i][0] = x[i];
        d[i][0] = x[i];
    }
    for k in 1..4 {
        for i in k..4 {
            let alpha = d[i][k - 1] - q[i - 1][k - 1];
            let width = f[i - k] - f[i];
            q[i][k] = f[i] / width * alpha;
            d[i][k] = f[i - k] / width * alpha;
        }
    }
    q[3][1] + q[3][2] + q[3][3] + q[3][0]
}

struct State<'a> {
    f: NumberFn<'a>,
    calls: usize,
    ab: [f64; 2],
    fab: [f64; 2],
    d: f64,
    fd: f64,
}

impl State<'_> {
    fn call(&mut self, x: f64) -> Result<f64> {
        self.calls += 1;
        let y = (self.f)(x)?;
        if y.is_nan() {
            return Err(value(format!(
                "The function value at x={x:?} is NaN; solver cannot continue."
            )));
        }
        match y.is_finite() {
            true => Ok(y),
            false => Err(value(format!("Invalid function value: f({x:?}) -> {y:?} "))),
        }
    }

    /// Puts `c` in place of the end with its sign; that end becomes `d`.
    fn narrow(&mut self, c: f64, fc: f64) {
        let side = usize::from(!((self.fab[0] > 0.0) == (fc > 0.0) && fc != 0.0));
        (self.d, self.fd) = (self.ab[side], self.fab[side]);
        (self.ab[side], self.fab[side]) = (c, fc);
    }

    /// Steps of Newton's method on the quadratic through `a`, `b` and `d`.
    fn newton_quadratic(&self, k: usize) -> f64 {
        let [a, b] = self.ab;
        let [fa, fb] = self.fab;
        let linear = (fb - fa) / (b - a);
        let square = ((self.fd - fb) / (self.d - b) - linear) / (self.d - a);
        let p = |x: f64| (square * (x - b) + linear) * (x - a) + fa;
        if square == 0.0 {
            return a - fa / linear;
        }
        let mut r = if (square > 0.0) == (fa > 0.0) { a } else { b };
        for _ in 0..k {
            let next = r - p(r) / (linear + square * (2.0 * r - a - b));
            if !(a < next && next < b) {
                if a < r && r < b {
                    return r;
                }
                return (a + b) / 2.0;
            }
            r = next;
        }
        r
    }
}

/// A root of `f` between `a` and `b`, where it has different signs, by Algorithm 748 with `k`
/// (at least 1, at most 100) Newton steps on a quadratic in each iteration.
pub fn toms748(f: NumberFn<'_>, a: f64, b: f64, k: usize, options: RootOptions) -> Result<Root> {
    let RootOptions {
        xtol,
        rtol,
        maxiter,
    } = options;
    if xtol.is_nan() || xtol <= 0.0 {
        return Err(value(format!("xtol too small ({xtol} <= 0)")));
    }
    if rtol.is_nan() || rtol < f64::EPSILON {
        return Err(value(format!("rtol too small ({rtol} < {})", f64::EPSILON)));
    }
    if !a.is_finite() {
        return Err(value(format!("a is not finite {a}")));
    }
    if !b.is_finite() {
        return Err(value(format!("b is not finite {b}")));
    }
    if a >= b {
        return Err(value(format!("a and b are not an interval [{a}, {b}]")));
    }
    let k = k.clamp(1, 100);
    let mut s = State {
        f,
        calls: 0,
        ab: [a, b],
        fab: [0.0, 0.0],
        d: 0.0,
        fd: 0.0,
    };
    let fa = s.call(a)?;
    let done = |root, iterations, function_calls, converged| {
        Ok(Root {
            root,
            iterations,
            function_calls,
            status: if converged {
                RootStatus::Converged
            } else {
                RootStatus::MaxIterations
            },
        })
    };
    if fa == 0.0 {
        return done(a, 0, s.calls, true);
    }
    let fb = s.call(b)?;
    if fb == 0.0 {
        return done(b, 0, s.calls, true);
    }
    if (fa > 0.0) == (fb > 0.0) {
        return Err(value(format!(
            "f(a) and f(b) must have different signs, but f({a:e})={fa:e}, f({b:e})={fb:e} "
        )));
    }
    s.fab = [fa, fb];
    // The midpoint does not overflow where the sum of the ends does not.
    let middle = |ab: [f64; 2]| (ab[0] + ab[1]) / 2.0;
    // A secant step; `fa` and `fb` differ in sign.
    let mut c = if fb.abs() > fa.abs() {
        (-fa / fb * b + a) / (1.0 - fa / fb)
    } else {
        (-fb / fa * a + b) / (1.0 - fb / fa)
    };
    if !(a < c && c < b) {
        c = middle(s.ab);
    }
    let mut iterations = 0;
    let fc = s.call(c)?;
    if fc == 0.0 {
        return done(c, iterations, s.calls, true);
    }
    s.narrow(c, fc);
    // `e` is the end that was `d` before; there is none yet.
    let mut e = None::<(f64, f64)>;
    iterations += 1;
    loop {
        if close(s.ab[0], s.ab[1], xtol, rtol) {
            return done(middle(s.ab), iterations, s.calls, true);
        }
        if iterations >= maxiter {
            return done(middle(s.ab), iterations, s.calls, false);
        }
        iterations += 1;
        const EPS: f64 = f64::EPSILON;
        let width = s.ab[1] - s.ab[0];
        let mut c = None;
        for steps in 2..k + 2 {
            if let Some((e, fe)) = e
                && distinct([s.fab[0], s.fab[1], s.fd, fe], 32.0 * EPS)
            {
                let c0 = inverse_cubic([s.ab[0], s.ab[1], s.d, e], [s.fab[0], s.fab[1], s.fd, fe]);
                if s.ab[0] < c0 && c0 < s.ab[1] {
                    c = Some(c0);
                }
            }
            // A point found once is kept, as SciPy does.
            let at = *c.get_or_insert_with(|| s.newton_quadratic(steps));
            let fc = s.call(at)?;
            if fc == 0.0 {
                return done(at, iterations, s.calls, true);
            }
            e = Some((s.d, s.fd));
            s.narrow(at, fc);
        }
        // A step twice as long as the secant's from the end with the smaller value.
        let side = usize::from(s.fab[0].abs() >= s.fab[1].abs());
        let (u, fu) = (s.ab[side], s.fab[side]);
        let slope = (s.fab[1] - s.fab[0]) / (s.ab[1] - s.ab[0]);
        let mut at = u - 2.0 * fu / slope;
        if (at - u).abs() > 0.5 * (s.ab[1] - s.ab[0]) {
            at = middle(s.ab);
        } else if close(at, u, 0.0, EPS) {
            // As far as the next number: a step that is sure to move.
            let power = |v: f64| v.abs().log2().floor() as i64 + 1;
            if power(s.fab[side]) < power(s.fab[1 - side]) - 50 {
                at = (31.0 * s.ab[side] + s.ab[1 - side]) / 32.0;
            } else {
                let sign = if side == 0 { 1.0 } else { -1.0 };
                at = u + sign * at.abs() * rtol + sign * xtol;
            }
            if !(s.ab[0] < at && at < s.ab[1]) {
                at = middle(s.ab);
            }
        }
        let fc = s.call(at)?;
        if fc == 0.0 {
            return done(at, iterations, s.calls, true);
        }
        e = Some((s.d, s.fd));
        s.narrow(at, fc);
        // Bisection where the bracket has not halved.
        if s.ab[1] - s.ab[0] > 0.5 * width {
            e = Some((s.d, s.fd));
            let z = middle(s.ab);
            let fz = s.call(z)?;
            if fz == 0.0 {
                return done(z, iterations, s.calls, true);
            }
            s.narrow(z, fz);
        }
    }
}
