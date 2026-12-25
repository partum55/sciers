//! The function of Faddeeva `w(z) = exp(-z^2) erfc(-i z)` and the error functions of a complex
//! argument, translated from `xsf/faddeeva.h` (S. G. Johnson, MIT): see `THIRD_PARTY.md`.

use std::f64::consts::PI;

use faer::c64;

use super::erf::{dawsn, erfcx};

const INF: f64 = f64::INFINITY;
const NAN: f64 = f64::NAN;
/// `2 / sqrt(pi)` and the two next coefficients of the series of `erf`.
const E1: f64 = std::f64::consts::FRAC_2_SQRT_PI;
const E3: f64 = E1 / 3.0;
const E5: f64 = E1 / 10.0;

fn cis(t: f64) -> c64 {
    let (s, c) = t.sin_cos();
    c64::new(c, s)
}

/// `Im w(x)` for real `x`.
fn w_im(x: f64) -> f64 {
    E1 * dawsn(x)
}

/// `exp(t)` times the unit vector at `angle`, where `exp(t)` may overflow but a product not.
fn exp_polar(t: f64, angle: f64) -> c64 {
    let r = t.exp();
    // Nothing is left to turn, however large the angle.
    if r == 0.0 {
        return c64::new(0.0, 0.0);
    }
    let (s, c) = angle.sin_cos();
    c64::new(
        if c == 0.0 { 0.0 } else { r * c },
        if s == 0.0 { 0.0 } else { r * s },
    )
}

fn sinc(x: f64, sinx: f64) -> f64 {
    if x.abs() < 1e-4 {
        1.0 - 0.166_666_666_666_666_66 * x * x
    } else {
        sinx / x
    }
}

fn sinh_taylor(x: f64) -> f64 {
    x * (1.0 + (x * x) * (0.166_666_666_666_666_66 + 0.008_333_333_333_333_333 * (x * x)))
}

/// `exp(-n^2 a^2)` for the step `a` of the sum.
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
const EXPA2N2: [f64; 52] = [
    7.64405281671221563e-01, 3.41424527166548425e-01, 8.91072646929412548e-02,
    1.35887299055460086e-02, 1.21085455253437481e-03, 6.30452613933449404e-05,
    1.91805156577114683e-06, 3.40969447714832381e-08, 3.54175089099469393e-10,
    2.14965079583260682e-12, 7.62368911833724354e-15, 1.57982797110681093e-17,
    1.91294189103582677e-20, 1.35344656764205340e-23, 5.59535712428588720e-27,
    1.35164257972401769e-30, 1.90784582843501167e-34, 1.57351920291442930e-38,
    7.58312432328032845e-43, 2.13536275438697082e-47, 3.51352063787195769e-52,
    3.37800830266396920e-57, 1.89769439468301000e-62, 6.22929926072668851e-68,
    1.19481172006938722e-73, 1.33908181133005953e-79, 8.76924303483223939e-86,
    3.35555576166254986e-92, 7.50264110688173024e-99, 9.80192200745410268e-106,
    7.48265412822268959e-113, 3.33770122566809425e-120, 8.69934598159861140e-128,
    1.32486951484088852e-135, 1.17898144201315253e-143, 6.13039120236180012e-152,
    1.86258785950822098e-160, 3.30668408201432783e-169, 3.43017280887946235e-178,
    2.07915397775808219e-187, 7.36384545323984966e-197, 1.52394760394085741e-206,
    1.84281935046532100e-216, 1.30209553802992923e-226, 5.37588903521080531e-237,
    1.29689584599763145e-247, 1.82813078022866562e-258, 1.50576355348684241e-269,
    7.24692320799294194e-281, 2.03797051314726829e-292, 3.34880215927873807e-304,
    0.0,
];

/// `wofz(z)`, the function of Faddeeva.
pub fn wofz(z: c64) -> c64 {
    if z.re == 0.0 {
        return c64::new(erfcx(z.im), z.re);
    }
    if z.im == 0.0 {
        return c64::new((-z.re * z.re).exp(), w_im(z.re));
    }
    const RELERR: f64 = f64::EPSILON;
    const A: f64 = 0.518_321_480_430_085_9;
    const C: f64 = 0.329_973_702_884_629_05;
    const A2: f64 = 0.268_657_157_075_235_96;
    let x = z.re.abs();
    let y = z.im;
    let ya = y.abs();
    let (mut sum1, mut sum2, mut sum3, mut sum4, mut sum5) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let ret;
    if ya > 7.0 || (x > 6.0 && (ya > 0.1 || (x > 8.0 && ya > 1e-10) || x > 28.0)) {
        // The continued fraction of Laplace.
        const ISPI: f64 = 0.564_189_583_547_756_3;
        let xs = if y < 0.0 { -z.re } else { z.re };
        if x + ya > 4000.0 {
            if x + ya > 1e7 {
                if x > ya {
                    let yax = ya / xs;
                    let denom = ISPI / (xs + yax * ya);
                    ret = c64::new(denom * yax, denom);
                } else if ya.is_infinite() {
                    return if x.is_nan() || y < 0.0 {
                        c64::new(NAN, NAN)
                    } else {
                        c64::new(0.0, 0.0)
                    };
                } else {
                    let xya = xs / ya;
                    let denom = ISPI / (xya * xs + ya);
                    ret = c64::new(denom, denom * xya);
                }
            } else {
                let dr = xs * xs - ya * ya - 0.5;
                let di = 2.0 * xs * ya;
                let denom = ISPI / (dr * dr + di * di);
                ret = c64::new(denom * (xs * di - ya * dr), denom * (xs * dr + ya * di));
            }
        } else {
            let nu = (3.9 + 11.398 / (0.08254 * x + 0.1421 * ya + 0.2023)).floor();
            let (mut wr, mut wi) = (xs, ya);
            let mut nu = 0.5 * (nu - 1.0);
            while nu > 0.4 {
                let denom = nu / (wr * wr + wi * wi);
                wr = xs - wr * denom;
                wi = ya + wi * denom;
                nu -= 0.5;
            }
            let denom = ISPI / (wr * wr + wi * wi);
            ret = c64::new(denom * wi, denom * wr);
        }
        return if y < 0.0 {
            // w(z) = 2 exp(-z^2) - w(-z)
            exp_polar((ya - xs) * (xs + ya), 2.0 * xs * y) * 2.0 - ret
        } else {
            ret
        };
    }
    let start;
    if x < 10.0 {
        // The sum of Zaghloul and Ali.
        let (mut prod2ax, mut prodm2ax) = (1.0, 1.0);
        let expx2;
        if y.is_nan() {
            return c64::new(y, y);
        }
        if x < 5e-4 {
            let x2 = x * x;
            expx2 = 1.0 - x2 * (1.0 - 0.5 * x2);
            let ax2 = 1.036_642_960_860_171_8 * x;
            let exp2ax = 1.0 + ax2 * (1.0 + ax2 * (0.5 + 0.166_666_666_666_666_66 * ax2));
            let expm2ax = 1.0 - ax2 * (1.0 - ax2 * (0.5 - 0.166_666_666_666_666_66 * ax2));
            for (i, e) in EXPA2N2.iter().enumerate() {
                let n = (i + 1) as f64;
                let coef = e * expx2 / (A2 * (n * n) + y * y);
                prod2ax *= exp2ax;
                prodm2ax *= expm2ax;
                sum1 += coef;
                sum2 += coef * prodm2ax;
                sum3 += coef * prod2ax;
                sum5 += coef * (2.0 * A) * n * sinh_taylor((2.0 * A) * n * x);
                if coef * prod2ax < RELERR * sum3 {
                    break;
                }
            }
        } else {
            expx2 = (-x * x).exp();
            let exp2ax = ((2.0 * A) * x).exp();
            let expm2ax = 1.0 / exp2ax;
            for (i, e) in EXPA2N2.iter().enumerate() {
                let n = (i + 1) as f64;
                let coef = e * expx2 / (A2 * (n * n) + y * y);
                prod2ax *= exp2ax;
                prodm2ax *= expm2ax;
                sum1 += coef;
                sum2 += coef * prodm2ax;
                sum4 += (coef * prodm2ax) * (A * n);
                sum3 += coef * prod2ax;
                sum5 += (coef * prod2ax) * (A * n);
                if (coef * prod2ax) * (A * n) < RELERR * sum5 {
                    break;
                }
            }
        }
        let expx2erfcxy = if y > -6.0 {
            expx2 * erfcx(y)
        } else {
            2.0 * (y * y - x * x).exp()
        };
        if y > 5.0 {
            let sinxy = (x * y).sin();
            start = c64::new(
                (expx2erfcxy - C * y * sum1) * (2.0 * x * y).cos()
                    + (C * x * expx2) * sinxy * sinc(x * y, sinxy),
                0.0,
            );
        } else {
            let xs = z.re;
            let sinxy = (xs * y).sin();
            let (sin2xy, cos2xy) = (2.0 * xs * y).sin_cos();
            let coef1 = expx2erfcxy - C * y * sum1;
            let coef2 = C * xs * expx2;
            start = c64::new(
                coef1 * cos2xy + coef2 * sinxy * sinc(xs * y, sinxy),
                coef2 * sinc(2.0 * xs * y, sin2xy) - coef1 * sin2xy,
            );
        }
    } else {
        // Large `x` near the real axis: only the terms around `x` count.
        if x.is_nan() {
            return c64::new(x, x);
        }
        if y.is_nan() {
            return c64::new(y, y);
        }
        start = c64::new((-x * x).exp(), 0.0);
        let n0 = (x / A + 0.5).floor();
        let dx = A * n0 - x;
        sum3 = (-dx * dx).exp() / (A2 * (n0 * n0) + y * y);
        sum5 = A * n0 * sum3;
        let exp1 = (4.0 * A * dx).exp();
        let mut exp1dn = 1.0;
        let mut dn = 1.0;
        let mut done = false;
        while n0 - dn > 0.0 {
            let (np, nm) = (n0 + dn, n0 - dn);
            let mut tp = (-(A * dn + dx) * (A * dn + dx)).exp();
            exp1dn *= exp1;
            let mut tm = tp * exp1dn;
            tp /= A2 * (np * np) + y * y;
            tm /= A2 * (nm * nm) + y * y;
            sum3 += tp + tm;
            sum5 += A * (np * tp + nm * tm);
            if A * (np * tp + nm * tm) < RELERR * sum5 {
                done = true;
                break;
            }
            dn += 1.0;
        }
        if !done {
            loop {
                let np = n0 + dn;
                let tp = (-(A * dn + dx) * (A * dn + dx)).exp() / (A2 * (np * np) + y * y);
                dn += 1.0;
                sum3 += tp;
                sum5 += A * np * tp;
                if A * np * tp <= RELERR * sum5 {
                    break;
                }
            }
        }
    }
    start
        + c64::new(
            (0.5 * C) * y * (sum2 + sum3),
            (0.5 * C) * (sum5 - sum4).copysign(z.re),
        )
}

/// `erf(z)`.
pub fn cerf(z: c64) -> c64 {
    let (x, y) = (z.re, z.im);
    if x == 0.0 {
        let im = if y * y > 720.0 {
            INF.copysign(y)
        } else {
            (y * y).exp() * w_im(y)
        };
        return c64::new(x, im);
    }
    let re_z2 = (y - x) * (x + y);
    let im_z2 = -2.0 * x * y;
    if re_z2 < -750.0 {
        return c64::new(1f64.copysign(x), 0.0);
    }
    if x.is_nan() {
        return c64::new(NAN, if y == 0.0 { 0.0 } else { NAN });
    }
    if x.abs() < 5e-3 {
        if y.abs() < 5e-3 {
            let mz2 = c64::new(re_z2, im_z2);
            return z * (E1 + mz2 * (E3 + mz2 * E5));
        }
        if im_z2.abs() < 5e-3 {
            // The series in `x` around the imaginary axis.
            let (x2, y2) = (x * x, y * y);
            let expy2 = y2.exp();
            return c64::new(
                expy2
                    * x
                    * (E1 - x2 * (E3 + 2.0 * E3 * y2)
                        + x2 * x2
                            * (E5 + y2 * (0.451_351_666_838_205 + 0.150_450_555_612_735 * y2))),
                expy2 * (w_im(y) - x2 * y * (E1 - x2 * (0.564_189_583_547_756_3 + E3 * y2))),
            );
        }
    }
    if x > 0.0 {
        c64::new(1.0, 0.0) - re_z2.exp() * (cis(im_z2) * wofz(c64::new(-y, x)))
    } else {
        re_z2.exp() * (cis(im_z2) * wofz(c64::new(y, -x))) - 1.0
    }
}

/// `erfc(z)`, exact where that is small.
pub fn cerfc(z: c64) -> c64 {
    let (x, y) = (z.re, z.im);
    if x == 0.0 {
        let im = if y * y > 720.0 {
            -INF.copysign(y)
        } else {
            -(y * y).exp() * w_im(y)
        };
        return c64::new(1.0, im);
    }
    if y == 0.0 {
        let re = if x * x > 750.0 {
            if x >= 0.0 { 0.0 } else { 2.0 }
        } else if x >= 0.0 {
            (-x * x).exp() * erfcx(x)
        } else {
            2.0 - (-x * x).exp() * erfcx(-x)
        };
        return c64::new(re, -y);
    }
    let re_z2 = (y - x) * (x + y);
    let im_z2 = -2.0 * x * y;
    if re_z2 < -750.0 {
        return c64::new(if x >= 0.0 { 0.0 } else { 2.0 }, 0.0);
    }
    if x >= 0.0 {
        exp_polar(re_z2, im_z2) * wofz(c64::new(-y, x))
    } else {
        c64::new(2.0, 0.0) - exp_polar(re_z2, im_z2) * wofz(c64::new(y, -x))
    }
}

/// `exp(z^2) erfc(z)`.
pub fn cerfcx(z: c64) -> c64 {
    wofz(c64::new(-z.im, z.re))
}

/// `-i erf(i z)`.
pub fn cerfi(z: c64) -> c64 {
    let e = cerf(c64::new(-z.im, z.re));
    c64::new(e.im, -e.re)
}

/// The integral of Dawson, `exp(-z^2)` times that of `exp(t^2)` from 0 to `z`.
pub fn cdawsn(z: c64) -> c64 {
    const SPI2: f64 = 0.886_226_925_452_758;
    const D3: f64 = 2.0 / 3.0;
    const D5: f64 = 4.0 / 15.0;
    let (x, y) = (z.re, z.im);
    if y == 0.0 {
        return c64::new(SPI2 * w_im(x), -y);
    }
    if x == 0.0 {
        let y2 = y * y;
        let im = if y2 < 2.5e-5 {
            y * (1.0 + y2 * (D3 + y2 * D5))
        } else {
            SPI2 * if y >= 0.0 {
                y2.exp() - erfcx(y)
            } else {
                erfcx(-y) - y2.exp()
            }
        };
        return c64::new(x, im);
    }
    let re_z2 = (y - x) * (x + y);
    let im_z2 = -2.0 * x * y;
    let mz2 = c64::new(re_z2, im_z2);
    if y.is_nan() {
        return c64::new(if x == 0.0 { 0.0 } else { NAN }, NAN);
    }
    if y.abs() < 5e-3 {
        if x.abs() < 5e-3 {
            return z * (1.0 + mz2 * (D3 + mz2 * D5));
        }
        if im_z2.abs() < 5e-3 {
            return dawson_near_the_real_axis(x, y);
        }
    }
    let res = if y >= 0.0 {
        exp_polar(re_z2, im_z2) - wofz(z)
    } else {
        wofz(-z) - exp_polar(re_z2, im_z2)
    };
    SPI2 * c64::new(-res.im, res.re)
}

/// The series of Dawson's integral in `y` around the real axis.
fn dawson_near_the_real_axis(x: f64, y: f64) -> c64 {
    let x2 = x * x;
    let y2 = y * y;
    if x2 > 1600.0 {
        if x2 > 25e14 {
            let xy2 = (x * y) * (x * y);
            return c64::new(
                (0.5 + y2 * (0.5 + 0.25 * y2 - 0.166_666_666_666_666_66 * xy2)) / x,
                y * (-1.0
                    + y2 * (-0.666_666_666_666_666_6 + 0.133_333_333_333_333_33 * xy2
                        - 0.266_666_666_666_666_66 * y2))
                    / (2.0 * x2 - 1.0),
            );
        }
        return (1.0 / (-15.0 + x2 * (90.0 + x2 * (-60.0 + 8.0 * x2))))
            * c64::new(
                x * (33.0 + x2 * (-28.0 + 4.0 * x2) + y2 * (18.0 - 4.0 * x2 + 4.0 * y2)),
                y * (-15.0 + x2 * (24.0 - 4.0 * x2) + y2 * (4.0 * x2 - 10.0 - 4.0 * y2)),
            );
    }
    let d = dawsn(x);
    c64::new(
        d + y2 * (d + x - 2.0 * d * x2)
            + y2 * y2
                * (d * (0.5 - x2 * (2.0 - 0.666_666_666_666_666_6 * x2))
                    + x * (0.833_333_333_333_333_4 - 0.333_333_333_333_333_3 * x2)),
        y * (1.0 - 2.0 * d * x
            + y2 * 0.666_666_666_666_666_6 * (1.0 - x2 - d * x * (3.0 - 2.0 * x2))
            + y2 * y2
                * (0.266_666_666_666_666_66
                    - x2 * (0.6 - 0.133_333_333_333_333_33 * x2)
                    - d * x
                        * (1.0 - x2 * (1.333_333_333_333_333_3 - 0.266_666_666_666_666_66 * x2)))),
    )
}

/// The distribution function of the normal distribution at a complex argument.
pub fn cndtr(z: c64) -> c64 {
    0.5 * cerfc(-z * std::f64::consts::FRAC_1_SQRT_2)
}

/// The logarithm of [`cndtr`].
pub fn clog_ndtr(z: c64) -> c64 {
    if z.re > 6.0 {
        // Near 1: the logarithm of 1 - ndtr(-z).
        let w = -0.5 * cerfc(z * std::f64::consts::FRAC_1_SQRT_2);
        if w.norm() < 1e-8 {
            return w;
        }
    }
    let z = -z * std::f64::consts::FRAC_1_SQRT_2;
    let (x, y) = (z.re, z.im);
    let wrap = |mut t: f64| {
        if t > PI {
            t -= 2.0 * PI;
        }
        if t < -PI {
            t += 2.0 * PI;
        }
        t
    };
    let exponent = c64::new((y - x) * (x + y), wrap((-2.0 * x * y) % (2.0 * PI)));
    let result = exponent + wofz(c64::new(-y, x)).ln() - std::f64::consts::LN_2;
    c64::new(result.re, wrap(result.im))
}

/// The profile of Voigt: the density of the sum of a normal variable of deviation `sigma` and a
/// variable of Cauchy of half width `gamma`, at `x`.
pub fn voigt_profile(x: f64, sigma: f64, gamma: f64) -> f64 {
    const SQRT_2PI: f64 = 2.506_628_274_631_000_5;
    if sigma == 0.0 {
        if gamma == 0.0 {
            return if x.is_nan() {
                x
            } else if x == 0.0 {
                INF
            } else {
                0.0
            };
        }
        return gamma / PI / (x * x + gamma * gamma);
    }
    if gamma == 0.0 {
        return 1.0 / SQRT_2PI / sigma * (-(x / sigma) * (x / sigma) / 2.0).exp();
    }
    let part = |t: f64| t / sigma * std::f64::consts::FRAC_1_SQRT_2;
    let z = c64::new(part(x), part(gamma));
    wofz(z).re / sigma / SQRT_2PI
}
