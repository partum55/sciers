//! The algorithms of D. E. Amos (TOMS 644) for Bessel and Airy functions of a complex argument and
//! a real order `>= 0`, translated from `xsf/amos/amos.h` of SciPy. See `THIRD_PARTY.md`.
//!
//! `kode` is 1 for the function and 2 for the scaled one. `ierr` is Amos's: 1 for bad input, 2 for
//! overflow, 3 for a partial and 4 for a total loss of precision, 5 for no convergence. `nz` counts
//! the values that underflowed to 0. The sequences of orders that the original computes are only
//! ever of one or two terms here, so the parts for longer ones are left out.

// The constants and loops are those of the source.
#![allow(
    clippy::excessive_precision,
    clippy::needless_range_loop,
    clippy::needless_late_init
)]

use std::f64::consts::{FRAC_PI_2, PI};

use faer::c64;

use super::amos_tables::*;

type C = c64;

/// The relative accuracy asked for.
const TOL: f64 = f64::EPSILON;
/// `exp` of more than this overflows.
const ELIM: f64 = 2.303 * (1021.0 * std::f64::consts::LOG10_2 - 3.0);
/// Beyond this an exponent is tested more closely.
const ALIM: f64 = ELIM - 2.303 * 52.0 * std::f64::consts::LOG10_2;
/// The digits of a result.
const DIG: f64 = 52.0 * std::f64::consts::LOG10_2;
/// From this `|z|` on the asymptotic series for large `z` holds.
const RL: f64 = 1.2 * DIG + 3.0;
/// From this order on the uniform asymptotic expansions hold.
const FNUL: f64 = 10.0 + 6.0 * (DIG - 3.0);
/// The smallest magnitude that is scaled to keep its digits, and its reciprocal.
const BRY: [f64; 3] = [
    1e3 * f64::MIN_POSITIVE / TOL,
    TOL / (1e3 * f64::MIN_POSITIVE),
    f64::MAX,
];
const CSS: [f64; 3] = [1.0 / TOL, 1.0, TOL];
const CSR: [f64; 3] = [TOL, 1.0, 1.0 / TOL];
const AIC: f64 = 1.265_512_123_484_645_4;
const I: C = C::new(0.0, 1.0);

fn re(x: f64) -> C {
    C::new(x, 0.0)
}

/// `cos(t) + i sin(t)`.
fn cis(t: f64) -> C {
    let (s, c) = t.sin_cos();
    C::new(c, s)
}

/// `a / z` for real `a`, without overflow on the way.
fn rdiv(a: f64, z: C) -> C {
    re(a).fdiv(z)
}

/// The square root, with both parts to full precision.
pub(super) fn csqrt(z: C) -> C {
    if z.re == 0.0 && z.im == 0.0 {
        return C::new(0.0, z.im);
    }
    let big = z.re.abs().max(z.im.abs());
    if !big.is_finite() {
        return z.sqrt();
    }
    // Scaled so that neither the modulus nor its sum overflows or loses digits.
    let (w, back) = if big > 1e300 {
        (z * 0.25, 2.0)
    } else if big < 1e-300 {
        (z * 2f64.powi(108), 2f64.powi(-54))
    } else {
        (z, 1.0)
    };
    let t = (0.5 * (w.norm() + w.re.abs())).sqrt();
    let other = w.im.abs() / (2.0 * t);
    if w.re >= 0.0 {
        C::new(t * back, other.copysign(w.im) * back)
    } else {
        C::new(other * back, t.copysign(w.im) * back)
    }
}

fn big(c: C) -> f64 {
    c.re.abs().max(c.im.abs())
}

fn uchk(y: C, ascle: f64) -> bool {
    let (yr, yi) = (y.re.abs(), y.im.abs());
    let st = yr.min(yi);
    st <= ascle && yr.max(yi) < st / TOL
}

/// `ln(gamma(z))` for `z > 0`.
fn gamln(z: f64) -> f64 {
    const CON: f64 = 1.837_877_066_409_345_5;
    let mut nz = 0.0;
    if z <= 101.0 {
        nz = z.trunc();
        if z - nz <= 0.0 && (1.0..=100.0).contains(&nz) {
            return DGAMLN_GLN[nz as usize - 1];
        }
    }
    let fln = DIG.clamp(3.0, 20.0) - 3.0;
    let zmin = (1.8 + 0.3875 * fln).trunc() + 1.0;
    let (mut zdmy, mut zinc) = (z, 0.0);
    if z < zmin {
        zinc = zmin - nz;
        zdmy = z + zinc;
    }
    let mut zp = 1.0 / zdmy;
    let t1 = DGAMLN_CF[0] * zp;
    let mut s = t1;
    if zp >= TOL {
        let zsq = zp * zp;
        let tst = t1 * TOL;
        for c in &DGAMLN_CF[1..] {
            zp *= zsq;
            let trm = c * zp;
            if trm.abs() < tst {
                break;
            }
            s += trm;
        }
    }
    if zinc == 0.0 {
        let tlg = z.ln();
        return z * (tlg - 1.0) + 0.5 * (CON - tlg) + s;
    }
    let mut zp = 1.0;
    for i in 0..zinc as usize {
        zp *= z + i as f64;
    }
    let tlg = zdmy.ln();
    zdmy * (tlg - 1.0) - zp.ln() + 0.5 * (CON - tlg) + s
}

/// The power series of `I`, for small `|z|`. A negative result says that not all underflows.
fn seri(z: C, fnu: f64, kode: i32, y: &mut [C]) -> i32 {
    let n = y.len();
    let az = z.norm();
    let arm = 1e3 * f64::MIN_POSITIVE;
    if az == 0.0 || az < arm {
        let mut nz = n as i32;
        if fnu == 0.0 {
            nz -= 1;
        }
        y.fill(C::new(0.0, 0.0));
        if fnu == 0.0 {
            y[0] = re(1.0);
        }
        return if az == 0.0 { 0 } else { nz };
    }
    let mut nz = 0;
    let (mut crsc, mut ascle, mut ss, mut iflag) = (1.0, 0.0, 0.0, false);
    let half_z = 0.5 * z;
    let cz = if az > arm.sqrt() {
        half_z * half_z
    } else {
        re(0.0)
    };
    let acz = cz.norm();
    let ck = half_z.ln();
    let mut nn = n;
    'order: loop {
        let mut dfnu = fnu + (nn - 1) as f64;
        let mut fnup = dfnu + 1.0;
        let mut ak1 = ck * dfnu - gamln(fnup);
        if kode == 2 {
            ak1 -= z.re;
        }
        let rak1 = ak1.re;
        if rak1 > -ELIM {
            if rak1 <= -ALIM {
                iflag = true;
                ss = 1.0 / TOL;
                crsc = TOL;
                ascle = arm * ss;
            }
            let mut aa = rak1.exp();
            if iflag {
                aa *= ss;
            }
            let mut coef = aa * cis(ak1.im);
            let atol = TOL * acz / fnup;
            let il = nn.min(2);
            let mut under = false;
            for i in 1..=il {
                dfnu = fnu + (nn - i) as f64;
                fnup = dfnu + 1.0;
                let mut s1 = re(1.0);
                if acz >= TOL * fnup {
                    let mut term = re(1.0);
                    let (mut ak, mut s, mut aa) = (fnup + 2.0, fnup, 2.0);
                    loop {
                        let rs = 1.0 / s;
                        term *= cz;
                        term *= rs;
                        s1 += term;
                        s += ak;
                        ak += 2.0;
                        aa *= acz;
                        aa *= rs;
                        if aa <= atol || aa.is_nan() {
                            break;
                        }
                    }
                }
                let s2 = s1 * coef;
                if iflag && uchk(s2, ascle) {
                    under = true;
                    break;
                }
                y[nn - i] = s2 * crsc;
                if i != il {
                    coef *= rdiv(dfnu, half_z);
                }
            }
            if !under {
                return nz;
            }
        }
        nz += 1;
        y[nn - 1] = re(0.0);
        if acz > dfnu {
            return -nz;
        }
        nn -= 1;
        if nn == 0 {
            return nz;
        }
        continue 'order;
    }
}

/// `I` by the asymptotic series for large `|z|`, `Re z >= 0`.
fn asyi(z: C, fnu: f64, kode: i32, y: &mut [C]) -> i32 {
    let n = y.len();
    let az = z.norm();
    let arm = 1e3 * f64::MIN_POSITIVE;
    let dfnu = fnu;
    let mut ak1 = csqrt(rdiv(0.5 / PI, z));
    let cz = if kode == 2 { C::new(0.0, z.im) } else { z };
    if cz.re.abs() > ELIM {
        return -1;
    }
    let dnu2 = dfnu + dfnu;
    ak1 *= cz.exp();
    let mut fdn = if dnu2 > arm.sqrt() { dnu2 * dnu2 } else { 0.0 };
    let ez = z * 8.0;
    let aez = 8.0 * az;
    let s = TOL / aez;
    let jl = (RL + RL) as usize + 2;
    let mut p1 = re(0.0);
    if z.im != 0.0 {
        let inu = fnu as i64;
        let arg = (fnu - inu as f64) * PI;
        let ak = -arg.sin();
        let mut bk = arg.cos();
        if z.im < 0.0 {
            bk = -bk;
        }
        p1 = C::new(ak, bk);
        if inu % 2 == 1 {
            p1 = -p1;
        }
    }
    for k in 0..n {
        let mut sqk = fdn - 1.0;
        let atol = s * sqk.abs();
        let mut sgn = 1.0;
        let (mut cs1, mut cs2, mut ck, mut dk) = (re(1.0), re(1.0), re(1.0), ez);
        let (mut ak, mut aa, mut bb) = (0.0, 1.0, aez);
        let mut done = false;
        for _ in 1..=jl {
            ck *= rdiv(sqk, dk);
            cs2 += ck;
            sgn = -sgn;
            cs1 += ck * sgn;
            dk += ez;
            aa *= sqk.abs() / bb;
            bb += aez;
            ak += 8.0;
            sqk -= ak;
            if aa <= atol {
                done = true;
                break;
            }
        }
        if !done && aa > atol {
            return -2;
        }
        let mut s2 = cs1;
        if z.re + z.re < ELIM {
            s2 += p1 * cs2 * (-z - z).exp();
        }
        fdn += 8.0 * dfnu + 4.0;
        p1 = -p1;
        y[k] = s2 * ak1;
    }
    0
}

/// `I` by Miller's recurrence, normalized by a Neumann series.
fn mlri(z: C, fnu: f64, kode: i32, y: &mut [C]) -> i32 {
    let n = y.len();
    let scle = f64::MIN_POSITIVE / TOL;
    let az = z.norm();
    let iaz = az as i64;
    let ifnu = fnu as i64;
    let inu = ifnu + n as i64 - 1;
    let mut at = iaz as f64 + 1.0;
    let mut ck = rdiv(at, z);
    let rz = rdiv(2.0, z);
    let (mut p1, mut p2) = (re(0.0), re(1.0));
    let ack = (at + 1.0) / az;
    let rho = ack + (ack * ack - 1.0).sqrt();
    let rho2 = rho * rho;
    let mut tst = (rho2 + rho2) / ((rho2 - 1.0) * (rho - 1.0)) / TOL;
    let mut ak = at;
    let mut i = 1;
    loop {
        (p1, p2) = (p2, p1 - ck * p2);
        ck += rz;
        if p2.norm() > tst * ak * ak {
            break;
        }
        ak += 1.0;
        if i == 80 {
            return -2;
        }
        i += 1;
    }
    i += 1;
    let mut k: i64 = 0;
    if inu >= iaz {
        (p1, p2) = (re(0.0), re(1.0));
        at = inu as f64 + 1.0;
        ck = rdiv(at, z);
        let ack = at / az;
        tst = (ack / TOL).sqrt();
        let mut second = false;
        k = 1;
        loop {
            (p1, p2) = (p2, p1 - ck * p2);
            ck += rz;
            let ap = p2.norm();
            if ap >= tst {
                if second {
                    break;
                }
                let ack = ck.norm();
                let flam = ack + (ack * ack - 1.0).sqrt();
                let fkap = ap / p1.norm();
                let rho = flam.min(fkap);
                tst *= (rho / (rho * rho - 1.0)).sqrt();
                second = true;
            }
            if k == 80 {
                return -2;
            }
            k += 1;
        }
    }
    k += 1;
    let kk = (i + iaz).max(k + inu);
    let mut fkk = kk as f64;
    let (mut p1, mut p2) = (re(0.0), re(scle));
    let fnf = fnu - ifnu as f64;
    let tfnf = fnf + fnf;
    let mut bk = (gamln(fkk + tfnf + 1.0) - gamln(fkk + 1.0) - gamln(tfnf + 1.0)).exp();
    let mut sum = re(0.0);
    let mut step = |p1: &mut C, p2: &mut C| {
        (*p1, *p2) = (*p2, *p1 + (fkk + fnf) * rz * *p2);
        let ack = bk * (1.0 - tfnf / (fkk + tfnf));
        sum += (ack + bk) * *p1;
        bk = ack;
        fkk -= 1.0;
    };
    for _ in 1..=kk - inu {
        step(&mut p1, &mut p2);
    }
    y[n - 1] = p2;
    for i in 2..=n {
        step(&mut p1, &mut p2);
        y[n - i] = p2;
    }
    for _ in 1..=ifnu {
        step(&mut p1, &mut p2);
    }
    let mut pt = z;
    if kode == 2 {
        pt -= z.re;
    }
    let p1 = -fnf * rz.ln() + pt;
    let pt = p1 - gamln(1.0 + fnf);
    let p2 = p2 + sum;
    let p1 = 1.0 / p2.norm();
    let ck = pt.exp() * p1;
    let cnorm = ck * (p2.conj() * p1);
    for y in y {
        *y *= cnorm;
    }
    0
}

/// `K` at `n` orders from `fnu`, for `Re z >= 0`.
fn bknu(z: C, fnu: f64, kode: i32, y: &mut [C]) -> i32 {
    const KMAX: usize = 30;
    const R1: f64 = 2.0;
    const RTHPI: f64 = 1.253_314_137_315_500_3;
    const SPI: f64 = 1.909_859_317_102_744;
    const FPI: f64 = 1.897_699_993_315_177_4;
    const CC: [f64; 8] = [
        5.772_156_649_015_329e-1,
        -4.200_263_503_409_524e-2,
        -4.219_773_455_554_434e-2,
        7.218_943_246_663_1e-3,
        -2.152_416_741_149_51e-4,
        -2.013_485_478_078_824e-5,
        1.133_027_231_981_696e-6,
        6.116_095_104_481_416e-9,
    ];
    let n = y.len();
    let (xx, yy) = (z.re, z.im);
    let caz = z.norm();
    let nz = 0;
    let mut iflag = false;
    let rz = rdiv(2.0, z);
    let mut inu = (fnu + 0.5) as i64;
    let dnu = fnu - inu as f64;
    let dnu2 = if dnu.abs() != 0.5 && dnu.abs() > TOL {
        dnu * dnu
    } else {
        0.0
    };
    let mut kflag: usize = 2;
    let (mut s1, mut s2);
    if dnu.abs() != 0.5 && caz <= R1 {
        // Temme's series.
        let mut fc = 1.0;
        let mut smu = rz.ln();
        let fmu = smu * dnu;
        let csh = fmu.sinh();
        let cch = fmu.cosh();
        if dnu != 0.0 {
            fc = dnu * PI;
            fc *= 1.0 / fc.sin();
            smu = csh / dnu;
        }
        let a2 = 1.0 + dnu;
        let t2 = (-gamln(a2)).exp();
        let t1 = 1.0 / (t2 * fc);
        let g1 = if dnu.abs() <= 0.1 {
            let (mut ak, mut s) = (1.0, CC[0]);
            for c in &CC[1..] {
                ak *= dnu2;
                let tm = c * ak;
                s += tm;
                if tm.abs() < TOL {
                    break;
                }
            }
            -s
        } else {
            (t1 - t2) / (dnu + dnu)
        };
        let g2 = 0.5 * (t1 + t2);
        let mut f = fc * (g1 * cch + smu * g2);
        let pt = fmu.exp();
        let mut p = (0.5 / t2) * pt;
        let mut q = rdiv(0.5 / t1, pt);
        s1 = f;
        s2 = p;
        let (mut ak, mut a1, mut bk) = (1.0, 1.0, 1.0 - dnu2);
        let mut ck = re(1.0);
        let single = inu <= 0 && n <= 1;
        if caz >= TOL {
            let cz = z * z * 0.25;
            let t1 = 0.25 * caz * caz;
            loop {
                f = (f * ak + p + q) / bk;
                p *= 1.0 / (ak - dnu);
                q *= 1.0 / (ak + dnu);
                let rk = 1.0 / ak;
                ck *= cz * rk;
                s1 += ck * f;
                s2 += ck * (p - f * ak);
                a1 *= t1 * rk;
                bk += ak + ak + 1.0;
                ak += 1.0;
                if a1 <= TOL || a1.is_nan() {
                    break;
                }
            }
        }
        if single {
            y[0] = if kode == 1 { s1 } else { s1 * z.exp() };
            return nz;
        }
        if (fnu + 1.0) * smu.re.abs() > ALIM {
            kflag = 3;
        }
        s2 = s2 * CSS[kflag - 1] * rz;
        s1 *= CSS[kflag - 1];
        if kode != 1 {
            let f = z.exp();
            s1 *= f;
            s2 *= f;
        }
    } else {
        let mut coef = rdiv(RTHPI, csqrt(z));
        if kode != 2 {
            if xx > ALIM {
                iflag = true;
            } else {
                coef *= (-xx).exp() * C::new(yy.cos(), -yy.sin());
            }
        }
        let ak = (PI * dnu).cos().abs();
        let fhs = (0.25 - dnu2).abs();
        if dnu.abs() == 0.5 || ak == 0.0 || fhs == 0.0 {
            s1 = coef;
            s2 = coef;
        } else {
            // Miller's recurrence.
            let t1 =
                (52.0 * std::f64::consts::LOG10_2 * (10f64.ln() / 2f64.ln())).clamp(12.0, 60.0);
            let t2 = 2.0 / 3.0 * t1 - 6.0;
            let t1 = yy.atan2(xx).abs();
            let mut fk;
            let mut fhs = fhs;
            if t2 <= caz {
                let etest = ak / (PI * caz * TOL);
                fk = 1.0;
                if etest >= 1.0 {
                    let mut fks = 2.0;
                    let mut rk = caz + caz + 2.0;
                    let (mut a1, mut a2) = (0.0, 1.0);
                    let mut i = 1;
                    loop {
                        let ak = fhs / fks;
                        let bk = rk / (fk + 1.0);
                        (a1, a2) = (a2, bk * a2 - ak * a1);
                        rk += 2.0;
                        fks += fk + fk + 2.0;
                        fhs += fk + fk;
                        fk += 1.0;
                        if etest < a2.abs() * fk {
                            break;
                        }
                        if i == KMAX {
                            return -2;
                        }
                        i += 1;
                    }
                    fk += SPI * t1 * (t2 / caz).sqrt();
                    fhs = (0.25 - dnu2).abs();
                }
            } else {
                let a2 = caz.sqrt();
                let mut ak = ak * FPI / (TOL * a2.sqrt());
                let aa = 3.0 * t1 / (1.0 + caz);
                let bb = 14.7 * t1 / (28.0 + caz);
                ak = (ak.ln() + caz * aa.cos() / (1.0 + 0.008 * caz)) / bb.cos();
                fk = 0.12125 * ak * ak / caz + 1.5;
            }
            let k = fk as i64;
            fk = k as f64;
            let mut fks = fk * fk;
            let (mut p1, mut p2) = (re(0.0), re(TOL));
            let mut cs = p2;
            for _ in 1..=k {
                let a1 = fks - fk;
                let a2 = (fks + fk) / (a1 + fhs);
                let rk = 2.0 / (fk + 1.0);
                let t = C::new((fk + xx) * rk, yy * rk);
                (p1, p2) = (p2, (p2 * t - p1) * a2);
                cs += p2;
                fks = a1 - fk + 1.0;
                fk -= 1.0;
            }
            let pt = 1.0 / cs.norm();
            s1 = pt * p2;
            let cs = cs.conj() * pt;
            s1 *= coef * cs;
            if inu <= 0 && n <= 1 {
                s2 = s1;
            } else {
                let pt = 1.0 / p2.norm();
                let p1 = pt * p1;
                let p2 = p2.conj() * pt;
                let pt = p1 * p2;
                s2 = s1 * (1.0 + (dnu + 0.5 - pt).fdiv(z));
            }
        }
    }

    // The recurrence up to the order asked for, scaled where K is too small to hold.
    let mut ck = (dnu + 1.0) * rz;
    if n == 1 {
        inu -= 1;
    }
    let mut zd = z;
    let mut underflowed = iflag;
    if inu <= 0 {
        if n <= 1 {
            s1 = s2;
        }
    } else {
        let mut first = Some(1);
        if iflag {
            let elm = (-ELIM).exp();
            let mut xd = xx;
            let (mut ic, mut j) = (-1i64, 2usize);
            let mut cy = [re(0.0); 2];
            let mut found = None;
            for i in 1..=inu {
                (s1, s2) = (s2, ck * s2 + s1);
                ck += rz;
                let abs = s2.norm();
                let alas = abs.ln();
                if alas - xd >= -ELIM {
                    let p2 = -zd + s2.ln();
                    let p1 = (p2.re.exp() / TOL) * cis(p2.im);
                    if !uchk(p1, BRY[0]) {
                        j = 3 - j;
                        cy[j - 1] = p1;
                        if ic == i - 1 {
                            found = Some(i);
                            break;
                        }
                        ic = i;
                        continue;
                    }
                }
                if alas >= 0.5 * ELIM {
                    xd -= ELIM;
                    s1 *= elm;
                    s2 *= elm;
                    zd = C::new(xd, yy);
                }
            }
            match found {
                Some(i) => {
                    kflag = 1;
                    first = Some(i + 1);
                    s2 = cy[j - 1];
                    s1 = cy[2 - j];
                    underflowed = false;
                }
                None => {
                    first = None;
                    if n == 1 {
                        s1 = s2;
                    }
                }
            }
        }
        if let Some(first) = first {
            let mut p1 = CSR[kflag - 1];
            let mut ascle = BRY[kflag - 1];
            for _ in first..=inu {
                (s1, s2) = (s2, ck * s2 + s1);
                ck += rz;
                if kflag < 3 {
                    let p2 = s2 * p1;
                    if big(p2) > ascle {
                        kflag += 1;
                        ascle = BRY[kflag - 1];
                        s1 *= p1;
                        s2 = p2;
                        s1 *= CSS[kflag - 1];
                        s2 *= CSS[kflag - 1];
                        p1 = CSR[kflag - 1];
                    }
                }
            }
            if n == 1 {
                s1 = s2;
            }
        }
    }
    y[0] = s1;
    if n != 1 {
        y[1] = s2;
    }
    if !underflowed {
        for y in y.iter_mut() {
            *y *= CSR[kflag - 1];
        }
        return nz;
    }
    let nz = kscl(zd, y);
    let inu = n - nz;
    for y in y.iter_mut().skip(nz).take(inu) {
        *y *= CSR[0];
    }
    nz as i32
}

/// Undoes the scaling by `exp(z)` of the first values of `K`, setting those that underflow to 0.
fn kscl(zr: C, y: &mut [C]) -> usize {
    let n = y.len();
    let (mut nz, mut ic) = (0, 0);
    for i in 1..=n.min(2) {
        let s1 = y[i - 1];
        let acs = -zr.re + s1.norm().ln();
        nz += 1;
        y[i - 1] = re(0.0);
        if acs < -ELIM {
            continue;
        }
        let cs = -zr + s1.ln();
        let cs = (cs.re.exp() / TOL) * cis(cs.im);
        if !uchk(cs, BRY[0]) {
            y[i - 1] = cs;
            nz -= 1;
            ic = i;
        }
    }
    if n > 1 && ic <= 1 {
        y[0] = re(0.0);
        nz = 2;
    }
    nz
}

/// Adds the exponentially small part to the analytic continuation of `K`, when it matters.
fn s1s2(zr: C, s1: &mut C, s2: &mut C, ascle: f64, iuf: &mut i32) -> i32 {
    let mut as1 = s1.norm();
    let as2 = s2.norm();
    if (s1.re != 0.0 || s1.im != 0.0) && as1 != 0.0 {
        let aln = -zr.re - zr.re + as1.ln();
        let s1d = *s1;
        *s1 = re(0.0);
        as1 = 0.0;
        if aln >= -ALIM {
            let c1 = s1d.ln() - zr - zr;
            *s1 = c1.exp();
            as1 = s1.norm();
            *iuf += 1;
        }
    }
    if as1.max(as2) > ascle {
        return 0;
    }
    *s1 = re(0.0);
    *s2 = re(0.0);
    *iuf = 0;
    1
}

/// The ratios `I(fnu + k + 1, z) / I(fnu + k, z)`.
fn rati(z: C, fnu: f64, cy: &mut [C]) {
    let n = cy.len();
    let az = z.norm();
    let inu = fnu as i64;
    let idnu = inu + n as i64 - 1;
    let magz = az as i64;
    let amagz = magz as f64 + 1.0;
    let fnup = amagz.max(idnu as f64);
    let id = (idnu - magz - 1).min(0);
    let rz = rdiv(2.0, z);
    let mut t1 = fnup * rz;
    let mut p2 = -t1;
    let mut p1 = re(1.0);
    t1 += rz;
    let mut ap2 = p2.norm();
    let mut ap1 = p1.norm();
    let test1 = ((ap2 + ap2) / (ap1 * TOL)).sqrt();
    let mut test = test1;
    let rap1 = 1.0 / ap1;
    p1 *= rap1;
    p2 *= rap1;
    ap2 *= rap1;
    let mut k: i64 = 1;
    let mut second = false;
    loop {
        k += 1;
        ap1 = ap2;
        (p1, p2) = (p2, p1 - t1 * p2);
        t1 += rz;
        ap2 = p2.norm();
        if ap1 > test || ap2.is_nan() {
            break;
        }
        if !second {
            let ak = t1.norm() * 0.5;
            let flam = ak + (ak * ak - 1.0).sqrt();
            let rho = (ap2 / ap1).min(flam);
            test = test1 * (rho / (rho * rho - 1.0)).sqrt();
            second = true;
        }
    }
    let kk = k + 1 - id;
    let dfnu = fnu + (n - 1) as f64;
    let mut t1 = kk as f64;
    let mut p1 = re(1.0 / ap2);
    let mut p2 = re(0.0);
    for _ in 1..=kk {
        (p1, p2) = (rz * (dfnu + t1) * p1 + p2, p1);
        t1 -= 1.0;
    }
    if p1.re == 0.0 && p1.im == 0.0 {
        p1 = C::new(TOL, TOL);
    }
    cy[n - 1] = p2.fdiv(p1);
    if n == 1 {
        return;
    }
    let mut k = n - 1;
    let mut t1 = k as f64;
    let cdfnu = fnu * rz;
    for _ in 2..=n {
        let mut pt = cdfnu + t1 * rz + cy[k];
        if pt.re == 0.0 && pt.im == 0.0 {
            pt = C::new(TOL, TOL);
        }
        cy[k - 1] = rdiv(1.0, pt);
        t1 -= 1.0;
        k -= 1;
    }
}

/// `I` from the ratios of `rati` and the Wronskian with `K`.
fn wrsk(zr: C, fnu: f64, kode: i32, y: &mut [C], cw: &mut [C]) -> i32 {
    let n = y.len();
    let nw = bknu(zr, fnu, kode, cw);
    if nw != 0 {
        return if nw == -2 { -2 } else { -1 };
    }
    rati(zr, fnu, y);
    let mut cinu = re(1.0);
    if kode != 1 {
        cinu = cis(zr.im);
    }
    let acw = cw[1].norm();
    let cscl = if acw <= BRY[0] {
        1.0 / TOL
    } else if acw >= 1.0 / BRY[0] {
        TOL
    } else {
        1.0
    };
    let c1 = cw[0] * cscl;
    let c2 = cw[1] * cscl;
    let mut st = y[0];
    let ct = zr * (c2 + st * c1);
    let rct = 1.0 / ct.norm();
    let ct = ct.conj() * rct;
    cinu *= ct * rct;
    y[0] = cinu * cscl;
    for i in 2..=n {
        cinu *= st;
        st = y[i - 1];
        y[i - 1] = cinu * cscl;
    }
    0
}

/// What the uniform expansion of `I` and `K` for large orders is made of (`ZUNIK`).
#[derive(Clone, Copy)]
struct Unik {
    init: usize,
    phi: C,
    zeta1: C,
    zeta2: C,
    sum: C,
    cwrk: [C; 16],
}

impl Unik {
    fn new() -> Self {
        let o = C::new(0.0, 0.0);
        Unik {
            init: 0,
            phi: o,
            zeta1: o,
            zeta2: o,
            sum: o,
            cwrk: [o; 16],
        }
    }

    /// `ikflg` is 1 for `I` and 2 for `K`; `ipmtr` asks for the exponents only.
    fn eval(&mut self, zr: C, fnu: f64, ikflg: usize, ipmtr: bool) {
        const CON: [f64; 2] = [3.989_422_804_014_327e-1, 1.253_314_137_315_500_3];
        if self.init == 0 {
            let rfn = 1.0 / fnu;
            let test = f64::MIN_POSITIVE * 1e3;
            let ac = fnu * test;
            if zr.re.abs() <= ac && zr.im.abs() <= ac {
                self.zeta1 = re(2.0 * test.ln().abs() + fnu);
                self.zeta2 = re(fnu);
                self.phi = re(1.0);
                return;
            }
            let t = zr * rfn;
            let s = 1.0 + t * t;
            let sr = csqrt(s);
            let zn = (1.0 + sr).fdiv(t);
            self.zeta1 = fnu * zn.ln();
            self.zeta2 = fnu * sr;
            let t = rdiv(1.0, sr);
            let sr = t * rfn;
            self.cwrk[15] = csqrt(sr);
            self.phi = self.cwrk[15] * CON[ikflg - 1];
            if ipmtr {
                return;
            }
            let t2 = rdiv(1.0, s);
            self.cwrk[0] = re(1.0);
            let mut crfn = re(1.0);
            let mut ac = 1.0;
            let mut l = 0;
            let mut last = 15;
            for k in 2..16 {
                let mut s = re(0.0);
                for _ in 1..=k {
                    l += 1;
                    s = s * t2 + ZUNIK_C[l];
                }
                crfn *= sr;
                self.cwrk[k - 1] = crfn * s;
                ac *= rfn;
                let c = self.cwrk[k - 1];
                if ac < TOL && c.re.abs() + c.im.abs() < TOL {
                    last = k;
                    break;
                }
            }
            self.init = last;
        }
        let mut total = re(0.0);
        let mut sign = 1.0;
        for c in &self.cwrk[..self.init] {
            total += sign * c;
            if ikflg == 2 {
                sign = -sign;
            }
        }
        self.sum = total;
        self.phi = self.cwrk[15] * CON[ikflg - 1];
    }
}

/// What the uniform expansion for large orders through Airy functions is made of (`ZUNHJ`).
struct Unhj {
    phi: C,
    arg: C,
    zeta1: C,
    zeta2: C,
    asum: C,
    bsum: C,
}

fn unhj(z: C, fnu: f64, exponents_only: bool) -> Unhj {
    const EX1: f64 = 1.0 / 3.0;
    const EX2: f64 = 2.0 / 3.0;
    const THPI: f64 = 4.712_388_980_384_69;
    let o = re(0.0);
    let mut out = Unhj {
        phi: o,
        arg: o,
        zeta1: o,
        zeta2: o,
        asum: o,
        bsum: o,
    };
    let rfnu = 1.0 / fnu;
    let test = f64::MIN_POSITIVE * 1e3;
    let ac = fnu * test;
    if z.re.abs() <= ac && z.im.abs() <= ac {
        out.zeta1 = re(2.0 * test.ln().abs() + fnu);
        out.zeta2 = re(fnu);
        out.phi = re(1.0);
        out.arg = re(1.0);
        return out;
    }
    let zb = z * rfnu;
    let rfnu2 = rfnu * rfnu;
    let fn13 = fnu.powf(EX1);
    let fn23 = fn13 * fn13;
    let rfn13 = 1.0 / fn13;
    let mut w2 = 1.0 - zb * zb;
    if w2.im == 0.0 && w2.im.is_sign_negative() {
        w2 = re(w2.re);
    }
    let aw2 = w2.norm();
    if aw2 <= 0.25 {
        // Power series around the turning point.
        let mut p = [o; 30];
        let mut ap = [0.0; 30];
        p[0] = re(1.0);
        ap[0] = 1.0;
        let mut suma = re(ZUNHJ_GAMA[0]);
        let mut kmax = 1;
        if aw2 >= TOL {
            for k in 1..30 {
                p[k] = p[k - 1] * w2;
                suma += p[k] * ZUNHJ_GAMA[k];
                ap[k] = ap[k - 1] * aw2;
                kmax = k + 1;
                if ap[k] < TOL {
                    break;
                }
            }
        }
        let zeta = w2 * suma;
        out.arg = zeta * fn23;
        let za = csqrt(suma);
        out.zeta2 = csqrt(w2) * fnu;
        out.zeta1 = out.zeta2 * (1.0 + zeta * za * EX2);
        out.phi = csqrt(za + za) * rfn13;
        if exponents_only {
            return out;
        }
        let mut sumb = o;
        for k in 0..kmax {
            sumb += p[k] * ZUNHJ_BETA[k];
        }
        let mut asum = o;
        let mut bsum = sumb;
        let (mut l1, mut l2) = (0, 30);
        let btol = TOL * (bsum.re.abs() + bsum.im.abs());
        let mut atol = TOL;
        let mut pp = 1.0;
        let (mut ias, mut ibs) = (false, false);
        if rfnu2 >= TOL {
            for _ in 2..8 {
                atol /= rfnu2;
                pp *= rfnu2;
                if !ias {
                    let mut suma = o;
                    for k in 0..kmax {
                        suma += p[k] * ZUNHJ_ALFA[l1 + k];
                        if ap[k] < atol {
                            break;
                        }
                    }
                    asum += suma * pp;
                    if pp < TOL {
                        ias = true;
                    }
                }
                if !ibs {
                    let mut sumb = o;
                    for k in 0..kmax {
                        sumb += p[k] * ZUNHJ_BETA[l2 + k];
                        if ap[k] < atol {
                            break;
                        }
                    }
                    bsum += sumb * pp;
                    if pp < btol {
                        ibs = true;
                    }
                }
                if ias && ibs {
                    break;
                }
                l1 += 30;
                l2 += 30;
            }
        }
        out.asum = asum + 1.0;
        out.bsum = bsum * (rfnu * rfn13);
        return out;
    }
    let mut w = csqrt(w2);
    if w.re < 0.0 {
        w.re = 0.0;
    }
    if w.im < 0.0 {
        w.im = 0.0;
    }
    let za = (1.0 + w).fdiv(zb);
    let mut zc = za.ln();
    zc.im = zc.im.clamp(0.0, FRAC_PI_2);
    if zc.re < 0.0 {
        zc.re = 0.0;
    }
    let zth = (zc - w) * 1.5;
    out.zeta1 = zc * fnu;
    out.zeta2 = w * fnu;
    let azth = zth.norm();
    let mut ang = THPI;
    if zth.re < 0.0 || zth.im >= 0.0 {
        ang = FRAC_PI_2;
        if zth.re != 0.0 {
            ang = (zth.im / zth.re).atan();
            if zth.re < 0.0 {
                ang += PI;
            }
        }
    }
    let pp = azth.powf(EX2);
    ang *= EX2;
    let zetar = pp * ang.cos();
    let mut zetai = pp * ang.sin();
    if zetai < 0.0 {
        zetai = 0.0;
    }
    let zeta = C::new(zetar, zetai);
    out.arg = zeta * fn23;
    let rtzta = zth.fdiv(zeta);
    let za = rtzta.fdiv(w);
    out.phi = csqrt(za + za) * rfn13;
    if exponents_only {
        return out;
    }
    let mut cr = [o; 14];
    let mut dr = [o; 14];
    let mut up = [o; 14];
    let tfn = rdiv(rfnu, w);
    let rzth = rdiv(rfnu, zth);
    let zc = rzth * ZUNHJ_AR[1];
    let t2 = rdiv(1.0, w2);
    up[1] = (t2 * ZUNHJ_C[1] + ZUNHJ_C[2]) * tfn;
    let mut bsum = up[1] + zc;
    let mut asum = o;
    if rfnu >= TOL {
        let mut przth = rzth;
        let mut ptfn = tfn;
        up[0] = re(1.0);
        let mut pp = 1.0;
        let btol = TOL * (bsum.re.abs() + bsum.im.abs());
        let mut ks = 0;
        let mut kp1 = 2;
        let mut l = 3;
        let (mut ias, mut ibs) = (false, false);
        for lr in (2..13).step_by(2) {
            let lrp1 = lr + 1;
            for _ in lr..=lrp1 {
                ks += 1;
                kp1 += 1;
                l += 1;
                let mut za = re(ZUNHJ_C[l - 1]);
                for _ in 2..=kp1 {
                    l += 1;
                    za = za * t2 + ZUNHJ_C[l - 1];
                }
                ptfn *= tfn;
                up[kp1 - 1] = ptfn * za;
                cr[ks - 1] = przth * ZUNHJ_BR[ks];
                przth *= rzth;
                dr[ks - 1] = przth * ZUNHJ_AR[ks + 1];
            }
            pp *= rfnu2;
            if !ias {
                let mut suma = up[lr];
                let mut ju = lrp1;
                for jr in 1..lrp1 {
                    ju -= 1;
                    suma += cr[jr - 1] * up[ju - 1];
                }
                asum += suma;
                if pp < TOL && asum.re.abs() + asum.im.abs() < TOL {
                    ias = true;
                }
            }
            if !ibs {
                let mut sumb = up[lr + 1] + up[lr] * zc;
                let mut ju = lrp1;
                for jr in 1..lrp1 {
                    ju -= 1;
                    sumb += dr[jr - 1] * up[ju - 1];
                }
                bsum += sumb;
                if pp < btol && bsum.re.abs() + bsum.im.abs() < TOL {
                    ibs = true;
                }
            }
            if ias && ibs {
                break;
            }
        }
    }
    out.asum = asum + 1.0;
    out.bsum = bsum * rdiv(-rfn13, rtzta);
    out
}

/// Tests whether the first or last value of a sequence overflows or underflows, by the leading
/// terms of the uniform expansions. -1 is an overflow; otherwise the count of zeros set.
fn uoik(z: C, fnu: f64, kode: i32, ikflg: usize, y: &mut [C]) -> i32 {
    let mut nn = y.len();
    let zr = if z.re < 0.0 { -z } else { z };
    let zb = zr;
    let turned = zr.im.abs() > z.re.abs() * 3f64.sqrt();
    let mut zn = C::new(0.0, 0.0);
    if turned {
        zn = -zr * I;
        if zr.im <= 0.0 {
            zn.re = -zn.re;
        }
    }
    // The exponent, the factor and the argument of the Airy function at the order `gnu`.
    let leading = |gnu: f64| {
        if !turned {
            let mut u = Unik::new();
            u.eval(zr, gnu, ikflg, true);
            (u.zeta2 - u.zeta1, u.phi, C::new(0.0, 0.0))
        } else {
            let h = unhj(zn, gnu, true);
            (h.zeta2 - h.zeta1, h.phi, h.arg)
        }
    };
    let mut gnu = fnu.max(1.0);
    if ikflg != 1 {
        let fnn = nn as f64;
        gnu = (fnu + fnn - 1.0).max(fnn);
    }
    let (mut cz, phi, arg) = leading(gnu);
    if kode == 2 {
        cz -= zb;
    }
    if ikflg == 2 {
        cz = -cz;
    }
    // Whether a value with the exponent `cz` underflows although `rcz > -ELIM`.
    let vanishes = |mut cz: C, rcz: f64, phi: C, arg: C| {
        cz += phi.ln();
        if turned {
            cz -= 0.25 * arg.ln() + AIC;
        }
        uchk((rcz.exp() / TOL) * cis(cz.im), BRY[0])
    };
    let correction = |phi: C, arg: C| {
        let mut c = phi.norm().ln();
        if turned {
            c -= 0.25 * arg.norm().ln() + AIC;
        }
        c
    };
    let mut rcz = cz.re;
    if rcz > ELIM {
        return -1;
    }
    if rcz >= ALIM {
        if rcz + correction(phi, arg) > ELIM {
            return -1;
        }
    } else {
        let mut zero = rcz < -ELIM;
        if !zero && rcz <= -ALIM {
            rcz += correction(phi, arg);
            zero = rcz <= -ELIM || vanishes(cz, rcz, phi, arg);
        }
        if zero {
            y.fill(C::new(0.0, 0.0));
            return nn as i32;
        }
    }
    let mut nuf = 0;
    if ikflg == 2 || y.len() == 1 {
        return nuf;
    }
    loop {
        let (mut cz, phi, arg) = leading(fnu + (nn - 1) as f64);
        if kode == 2 {
            cz -= zb;
        }
        let mut rcz = cz.re;
        if rcz >= -ELIM {
            if rcz > -ALIM {
                return nuf;
            }
            rcz += correction(phi, arg);
            if rcz > -ELIM && !vanishes(cz, rcz, phi, arg) {
                return nuf;
            }
        }
        y[nn - 1] = C::new(0.0, 0.0);
        nn -= 1;
        nuf += 1;
        if nn == 0 {
            return nuf;
        }
    }
}

/// `I` for large orders, `Re z >= 0`, `|Im z| <= sqrt(3) Re z` (`ZUNI1`), or nearer the
/// imaginary axis (`ZUNI2`).
fn uni(z: C, fnu: f64, kode: i32, y: &mut [C], nlast: &mut usize, turned: bool) -> i32 {
    let n = y.len();
    let mut nz = 0;
    let mut nd = n;
    *nlast = 0;
    let inu = fnu as i64;
    let cip = [re(1.0), I, re(-1.0), -I];
    let (mut zn, mut zb, mut cid) = (-z * I, z, -I);
    let zar = cis(FRAC_PI_2 * (fnu - inu as f64));
    let mut c2 = zar * cip[((inu + n as i64 - 1) % 4) as usize];
    if z.im <= 0.0 {
        zn = -zn;
        zn = zn.conj();
        zb = zb.conj();
        cid = -cid;
        c2 = c2.conj();
    }
    let first = fnu.max(1.0);
    let s1 = if turned {
        let h = unhj(zn, first, false);
        if kode != 1 {
            -h.zeta1 + fnu * rdiv(fnu, zb + h.zeta2)
        } else {
            -h.zeta1 + h.zeta2
        }
    } else {
        let mut u = Unik::new();
        u.eval(z, first, 1, true);
        if kode != 1 {
            -u.zeta1 + first * rdiv(first, z + u.zeta2)
        } else {
            -u.zeta1 + u.zeta2
        }
    };
    if s1.re.abs() > ELIM {
        if s1.re > 0.0 {
            return -1;
        }
        y.fill(C::new(0.0, 0.0));
        return n as i32;
    }
    let mut iflag: usize = 2;
    loop {
        let nn = nd.min(2);
        let mut failed = None;
        for i in 1..=nn {
            let fnx = fnu + (nd - i) as f64;
            // The exponent, the correction of its test and the value without the exponent.
            let mut h = None;
            let mut u = Unik::new();
            let s1 = if turned {
                let v = unhj(zn, fnx, false);
                let s1 = if kode != 1 {
                    -v.zeta1 + fnx * rdiv(fnx, zb + v.zeta2) + z.im.abs() * I
                } else {
                    -v.zeta1 + v.zeta2
                };
                h = Some(v);
                s1
            } else {
                u.eval(z, fnx, 1, false);
                if kode != 1 {
                    -u.zeta1 + fnx * rdiv(fnx, z + u.zeta2) + C::new(0.0, z.im)
                } else {
                    -u.zeta1 + u.zeta2
                }
            };
            let mut rs1 = s1.re;
            if rs1.abs() > ELIM {
                failed = Some(rs1);
                break;
            }
            if i == 1 {
                iflag = 2;
            }
            if rs1.abs() >= ALIM {
                rs1 += match &h {
                    Some(v) => v.phi.norm().ln() - 0.25 * v.arg.norm().ln() - AIC,
                    None => u.phi.norm().ln(),
                };
                if rs1.abs() > ELIM {
                    failed = Some(rs1);
                    break;
                }
                if i == 1 {
                    iflag = if rs1 >= 0.0 { 3 } else { 1 };
                }
            }
            let mut s2 = match &h {
                Some(v) => {
                    let ai = airy(v.arg, 0, 2).0;
                    let dai = airy(v.arg, 1, 2).0;
                    v.phi * (ai * v.asum + dai * v.bsum)
                }
                None => u.phi * u.sum,
            };
            s2 *= (s1.re.exp() * CSS[iflag - 1]) * cis(s1.im);
            if iflag == 1 && uchk(s2, BRY[0]) {
                failed = Some(rs1);
                break;
            }
            if turned {
                if z.im <= 0.0 {
                    s2 = s2.conj();
                }
                s2 *= c2;
                c2 *= cid;
            }
            y[nd - i] = s2 * CSR[iflag - 1];
        }
        let Some(rs1) = failed else {
            return nz;
        };
        if rs1 > 0.0 {
            return -1;
        }
        y[nd - 1] = C::new(0.0, 0.0);
        nz += 1;
        nd -= 1;
        if nd == 0 {
            return nz;
        }
        let nuf = uoik(z, fnu, kode, 1, &mut y[..nd]);
        if nuf < 0 {
            return -1;
        }
        nd -= nuf as usize;
        nz += nuf;
        if nd == 0 {
            return nz;
        }
        if fnu + (nd - 1) as f64 >= FNUL {
            c2 = zar * cip[((inu + nd as i64 - 1) % 4) as usize];
            if z.im <= 0.0 {
                c2 = c2.conj();
            }
            continue;
        }
        *nlast = nd;
        return nz;
    }
}

/// `I` at orders too low for the uniform expansions, down from `nui` orders above (`ZBUNI`).
fn buni(z: C, fnu: f64, kode: i32, y: &mut [C], nui: usize, nlast: &mut usize) -> i32 {
    let n = y.len();
    let turned = z.im.abs() > z.re.abs() * 3f64.sqrt();
    if nui == 0 {
        return uni(z, fnu, kode, y, nlast, turned);
    }
    let mut fnui = nui as f64;
    let dfnu = fnu + (n - 1) as f64;
    let mut cy = [C::new(0.0, 0.0); 2];
    let nw = uni(z, dfnu + fnui, kode, &mut cy, nlast, turned);
    if nw < 0 {
        return nw;
    }
    if nw != 0 {
        *nlast = n;
        return 0;
    }
    let ay = cy[0].norm();
    let bry = [BRY[0], BRY[1], BRY[1]];
    let (mut iflag, mut ax): (usize, f64) = if ay <= bry[0] {
        (1, 1.0 / TOL)
    } else if ay >= bry[1] {
        (3, TOL)
    } else {
        (2, 1.0)
    };
    let mut ascle = bry[iflag - 1];
    let (mut cscl, mut cscr) = (ax, 1.0 / ax);
    let mut s1 = cy[1] * cscl;
    let mut s2 = cy[0] * cscl;
    let rz = rdiv(2.0, z);
    for i in 0..nui + n - 1 {
        // Down to the order `dfnu`, then to the one below it in a sequence of two.
        let order = if i < nui { dfnu + fnui } else { fnu + 1.0 };
        (s1, s2) = (s2, order * rz * s2 + s1);
        fnui -= 1.0;
        if i + 1 >= nui {
            y[n - 1 - (i + 1 - nui)] = s2 * cscr;
        }
        if iflag < 3 {
            let st = s2 * cscr;
            if big(st) > ascle {
                iflag += 1;
                ascle = bry[iflag - 1];
                s1 *= cscr;
                s2 = st;
                ax *= TOL;
                cscl = ax;
                cscr = 1.0 / ax;
                s1 *= cscl;
                s2 *= cscl;
            }
        }
    }
    0
}

/// `I` at `n` orders from `fnu`, for `Re z >= 0` (`ZBINU`). Negative results: -1 overflow, -2 no
/// convergence.
fn binu(z: C, fnu: f64, kode: i32, y: &mut [C]) -> i32 {
    let n = y.len();
    let mut nz = 0;
    let az = z.norm();
    let mut nn = n;
    let mut dfnu = fnu + (n - 1) as f64;
    if az <= 2.0 || az * az * 0.25 <= dfnu + 1.0 {
        let nw = seri(z, fnu, kode, &mut y[..nn]);
        let inw = nw.abs();
        nz += inw;
        nn -= inw as usize;
        if nn == 0 || nw >= 0 {
            return nz;
        }
        dfnu = fnu + (nn - 1) as f64;
    }
    let done = |nw: i32, nz: i32| match nw {
        -2 => -2,
        w if w < 0 => -1,
        _ => nz,
    };
    if az < RL {
        if dfnu <= 1.0 {
            return done(mlri(z, fnu, kode, &mut y[..nn]), nz);
        }
    } else if dfnu <= 1.0 || az + az >= dfnu * dfnu {
        return done(asyi(z, fnu, kode, &mut y[..nn]), nz);
    }
    let nw = uoik(z, fnu, kode, 1, &mut y[..nn]);
    if nw < 0 {
        return done(nw, nz);
    }
    nz += nw;
    nn -= nw as usize;
    if nn == 0 {
        return nz;
    }
    dfnu = fnu + (nn - 1) as f64;
    if dfnu > FNUL || az > FNUL {
        let nui = ((FNUL - dfnu) as i64 + 1).max(0) as usize;
        let mut nlast = 0;
        let nw = buni(z, fnu, kode, &mut y[..nn], nui, &mut nlast);
        if nw < 0 {
            return done(nw, nz);
        }
        nz += nw;
        if nlast == 0 {
            return nz;
        }
        nn = nlast;
    }
    if az <= RL {
        return done(mlri(z, fnu, kode, &mut y[..nn]), nz);
    }
    let mut cw = [C::new(0.0, 0.0); 2];
    let nw = uoik(z, fnu, kode, 2, &mut cw);
    if nw < 0 {
        y[..nn].fill(C::new(0.0, 0.0));
        return nn as i32;
    }
    if nw > 0 {
        return -1;
    }
    done(wrsk(z, fnu, kode, &mut y[..nn], &mut cw), nz)
}

/// `I` in the left half plane from `I` and `K` in the right one.
fn acai(z: C, fnu: f64, kode: i32, mr: i32, y: &mut [C]) -> i32 {
    let n = y.len();
    let mut nz = 0;
    let zn = -z;
    let az = z.norm();
    let dfnu = fnu + (n - 1) as f64;
    if az > 2.0 && az * az * 0.25 > dfnu + 1.0 {
        let nw = if az >= RL {
            asyi(zn, fnu, kode, y)
        } else {
            mlri(zn, fnu, kode, y)
        };
        if nw < 0 {
            return if nw == -2 { -2 } else { -1 };
        }
    } else {
        seri(zn, fnu, kode, y);
    }
    let mut cy = [C::new(0.0, 0.0); 1];
    let nw = bknu(zn, fnu, kode, &mut cy);
    if nw != 0 {
        return if nw == -2 { -2 } else { -1 };
    }
    let sgn = if mr < 0 { PI } else { -PI };
    let mut csgn = C::new(0.0, sgn);
    if kode != 1 {
        csgn *= cis(-zn.im);
    }
    let inu = fnu as i64;
    let mut cspn = cis((fnu - inu as f64) * sgn);
    if inu % 2 == 1 {
        cspn = -cspn;
    }
    let mut c1 = cy[0];
    let mut c2 = y[0];
    if kode != 1 {
        let mut iuf = 0;
        nz += s1s2(zn, &mut c1, &mut c2, BRY[0], &mut iuf);
    }
    y[0] = cspn * c1 + csgn * c2;
    nz
}

/// `K` in the left half plane from `I` and `K` in the right one.
fn acon(z: C, fnu: f64, kode: i32, mr: i32, y: &mut [C]) -> i32 {
    let n = y.len();
    let mut nz = 0;
    let zn = -z;
    let mut nw = binu(zn, fnu, kode, y);
    if nw >= 0 {
        let mut cy = [C::new(0.0, 0.0); 2];
        nw = bknu(zn, fnu, kode, &mut cy[..n.min(2)]);
        if nw == 0 {
            let sgn = if mr < 0 { PI } else { -PI };
            let mut csgn = C::new(0.0, sgn);
            if kode != 1 {
                csgn *= cis(-zn.im);
            }
            let inu = fnu as i64;
            let mut cspn = cis((fnu - inu as f64) * sgn);
            if inu % 2 == 1 {
                cspn = -cspn;
            }
            let mut iuf = 0;
            for i in 0..n {
                let mut c1 = cy[i];
                let mut c2 = y[i];
                if kode != 1 {
                    nz += s1s2(zn, &mut c1, &mut c2, BRY[0], &mut iuf);
                }
                y[i] = cspn * c1 + csgn * c2;
                cspn = -cspn;
            }
            return nz;
        }
    }
    if nw == -2 { -2 } else { -1 }
}

/// `K` for large orders, by the expansion in elementary functions (`ZUNK1`).
fn unk1(z: C, fnu: f64, kode: i32, mr: i32, y: &mut [C]) -> i32 {
    let n = y.len();
    let zr = if z.re < 0.0 { -z } else { z };
    let mut saved = [Unik::new(); 2];
    let mut cy = [C::new(0.0, 0.0); 2];
    let (mut kdflg, mut kflag, mut nz, mut j) = (1usize, 1usize, 0i32, 2usize);
    for i in 1..=n {
        j = 3 - j;
        let fnx = fnu + (i - 1) as f64;
        let u = &mut saved[j - 1];
        *u = Unik::new();
        u.eval(zr, fnx, 2, false);
        let s1 = if kode != 1 {
            u.zeta1 - fnx * rdiv(fnx, zr + u.zeta2)
        } else {
            u.zeta1 - u.zeta2
        };
        let mut rs1 = s1.re;
        if rs1.abs() <= ELIM {
            if kdflg == 1 {
                kflag = 2;
            }
            let mut ok = true;
            if rs1.abs() >= ALIM {
                rs1 += u.phi.norm().ln();
                if rs1.abs() > ELIM {
                    ok = false;
                } else if kdflg == 1 {
                    kflag = if rs1 >= 0.0 { 3 } else { 1 };
                }
            }
            if ok {
                let mut s2 = u.phi * u.sum;
                s2 *= (s1.re.exp() * CSS[kflag - 1]) * cis(s1.im);
                if !(kflag == 1 && uchk(s2, BRY[0])) {
                    cy[kdflg - 1] = s2;
                    y[i - 1] = s2 * CSR[kflag - 1];
                    kdflg = 2;
                    continue;
                }
            }
        }
        if rs1 > 0.0 || z.re < 0.0 {
            return -1;
        }
        kdflg = 1;
        y[i - 1] = C::new(0.0, 0.0);
        nz += 1;
        if i > 1 && y[i - 2] != C::new(0.0, 0.0) {
            y[i - 2] = C::new(0.0, 0.0);
            nz += 1;
        }
    }
    if mr == 0 {
        return nz;
    }
    nz = 0;
    let sgn = if mr < 0 { PI } else { -PI };
    let csgn = C::new(0.0, sgn);
    let inu = fnu as i64;
    let fnf = fnu - inu as f64;
    let mut cspn = cis(fnf * sgn);
    if (inu + n as i64 - 1) % 2 == 1 {
        cspn = -cspn;
    }
    let mut iuf = 0;
    let mut kk = n;
    let (mut kdflg, mut iflag) = (1usize, 2usize);
    for _ in 1..=n {
        let fnx = fnu + (kk - 1) as f64;
        let mut u = saved[j - 1];
        j = 3 - j;
        u.eval(zr, fnx, 1, false);
        let s1 = if kode != 1 {
            -u.zeta1 + fnx * rdiv(fnx, zr + u.zeta2)
        } else {
            -u.zeta1 + u.zeta2
        };
        let mut rs1 = s1.re;
        let mut held = rs1.abs() <= ELIM;
        if held {
            if kdflg == 1 {
                iflag = 2;
            }
            if rs1.abs() >= ALIM {
                rs1 += u.phi.norm().ln();
                if rs1.abs() > ELIM {
                    held = false;
                } else if kdflg == 1 {
                    iflag = if rs1 >= 0.0 { 3 } else { 1 };
                }
            }
        }
        let mut s2 = C::new(0.0, 0.0);
        if held {
            s2 = csgn * u.phi * u.sum;
            s2 *= (s1.re.exp() * CSS[iflag - 1]) * cis(s1.im);
            if iflag == 1 && uchk(s2, BRY[0]) {
                s2 = C::new(0.0, 0.0);
            }
        } else if rs1 > 0.0 {
            return -1;
        }
        cy[kdflg - 1] = s2;
        let c2 = s2;
        s2 *= CSR[iflag - 1];
        let mut s1 = y[kk - 1];
        if kode != 1 {
            nz += s1s2(zr, &mut s1, &mut s2, BRY[0], &mut iuf);
        }
        y[kk - 1] = s1 * cspn + s2;
        kk -= 1;
        cspn = -cspn;
        kdflg = if c2 == C::new(0.0, 0.0) { 1 } else { 2 };
    }
    nz
}

/// `K` for large orders near the imaginary axis, by the expansion in Airy functions (`ZUNK2`).
fn unk2(z: C, fnu: f64, kode: i32, mr: i32, y: &mut [C]) -> i32 {
    const CR1: C = C::new(1.0, 1.732_050_807_568_877_3);
    const CR2: C = C::new(-0.5, -0.866_025_403_784_438_6);
    let n = y.len();
    let zr = if z.re < 0.0 { -z } else { z };
    let yy = zr.im;
    let mut zn = -zr * I;
    let mut zb = zr;
    let inu = fnu as i64;
    let fnf = fnu - inu as f64;
    let ang = -FRAC_PI_2 * fnf;
    let car = ang.cos();
    let sar = ang.sin();
    let c2 = C::new(FRAC_PI_2 * sar, -FRAC_PI_2 * car);
    let cip = [re(1.0), -I, re(-1.0), I];
    let mut cs = CR1 * c2 * cip[(inu % 4) as usize];
    if yy <= 0.0 {
        zn = -zn;
        zn = zn.conj();
        zb = zb.conj();
    }
    let mut saved: [Option<Unhj>; 2] = [None, None];
    let mut cy = [C::new(0.0, 0.0); 2];
    let (mut kdflg, mut kflag, mut nz, mut j) = (1usize, 1usize, 0i32, 2usize);
    for i in 1..=n {
        j = 3 - j;
        let fnx = fnu + (i - 1) as f64;
        let h = unhj(zn, fnx, false);
        let s1 = if kode != 1 {
            h.zeta1 - fnx * rdiv(fnx, zb + h.zeta2)
        } else {
            h.zeta1 - h.zeta2
        };
        let mut rs1 = s1.re;
        let mut ok = rs1.abs() <= ELIM;
        if ok {
            if kdflg == 1 {
                kflag = 2;
            }
            if rs1.abs() >= ALIM {
                rs1 += h.phi.norm().ln() - 0.25 * h.arg.norm().ln() - AIC;
                if rs1.abs() > ELIM {
                    ok = false;
                } else if kdflg == 1 {
                    kflag = if rs1 >= 0.0 { 3 } else { 1 };
                }
            }
        }
        if ok {
            let c2 = h.arg * CR2;
            let ai = airy(c2, 0, 2).0;
            let dai = airy(c2, 1, 2).0;
            let mut s2 = cs * h.phi * (ai * h.asum + CR2 * dai * h.bsum);
            s2 *= (s1.re.exp() * CSS[kflag - 1]) * cis(s1.im);
            if !(kflag == 1 && uchk(s2, BRY[0])) {
                if yy <= 0.0 {
                    s2 = s2.conj();
                }
                cy[kdflg - 1] = s2;
                y[i - 1] = s2 * CSR[kflag - 1];
                cs *= -I;
                kdflg = 2;
                saved[j - 1] = Some(h);
                continue;
            }
        }
        saved[j - 1] = Some(h);
        if rs1 > 0.0 || z.re < 0.0 {
            return -1;
        }
        kdflg = 1;
        y[i - 1] = C::new(0.0, 0.0);
        cs *= -I;
        nz += 1;
        if i != 1 && y[i - 2] != C::new(0.0, 0.0) {
            y[i - 2] = C::new(0.0, 0.0);
            nz += 1;
        }
    }
    if mr == 0 {
        return nz;
    }
    nz = 0;
    let sgn = if mr < 0 { PI } else { -PI };
    let mut csgn = C::new(0.0, sgn);
    if yy <= 0.0 {
        csgn = -csgn;
    }
    let ifn = inu + n as i64 - 1;
    let mut cspn = cis(fnf * sgn);
    if ifn % 2 == 1 {
        cspn = -cspn;
    }
    let mut cs = C::new(car, -sar) * csgn;
    let cip = [re(1.0), -I, re(-1.0), I];
    cs *= cip[(ifn % 4) as usize].conj();
    let mut iuf = 0;
    let mut kk = n;
    let (mut kdflg, mut iflag) = (1usize, 2usize);
    for _ in 1..=n {
        let h = saved[j - 1].take().expect("set by the first loop");
        j = 3 - j;
        let fnx = fnu + (kk - 1) as f64;
        let s1 = if kode != 1 {
            -h.zeta1 + fnx * rdiv(fnx, zb + h.zeta2)
        } else {
            -h.zeta1 + h.zeta2
        };
        let mut rs1 = s1.re;
        let mut held = rs1.abs() <= ELIM;
        if held {
            if kdflg == 1 {
                iflag = 2;
            }
            if rs1.abs() >= ALIM {
                rs1 += h.phi.norm().ln() - 0.25 * h.arg.norm().ln() - AIC;
                if rs1.abs() > ELIM {
                    held = false;
                } else if kdflg == 1 {
                    iflag = if rs1 >= 0.0 { 3 } else { 1 };
                }
            }
        }
        let mut s2 = C::new(0.0, 0.0);
        if held {
            let ai = airy(h.arg, 0, 2).0;
            let dai = airy(h.arg, 1, 2).0;
            s2 = cs * h.phi * (ai * h.asum + dai * h.bsum);
            s2 *= (s1.re.exp() * CSS[iflag - 1]) * cis(s1.im);
            if iflag == 1 && uchk(s2, BRY[0]) {
                s2 = C::new(0.0, 0.0);
            }
        } else if rs1 > 0.0 {
            return -1;
        }
        if yy <= 0.0 {
            s2 = s2.conj();
        }
        cy[kdflg - 1] = s2;
        let c2 = s2;
        s2 *= CSR[iflag - 1];
        let mut s1 = y[kk - 1];
        if kode != 1 {
            nz += s1s2(zr, &mut s1, &mut s2, BRY[0], &mut iuf);
        }
        y[kk - 1] = s1 * cspn + s2;
        kk -= 1;
        cspn = -cspn;
        cs *= -I;
        kdflg = if c2 == C::new(0.0, 0.0) { 1 } else { 2 };
    }
    nz
}

fn bunk(z: C, fnu: f64, kode: i32, mr: i32, y: &mut [C]) -> i32 {
    if z.im.abs() <= z.re.abs() * 1.7321 {
        unk1(z, fnu, kode, mr, y)
    } else {
        unk2(z, fnu, kode, mr, y)
    }
}

/// The largest `|z|` and order: beyond it no digit is left, and beyond its square root half.
const LARGEST: f64 = 0.5 * 2_147_483_647.0;

/// The checks of the size of `z` and the order: 4 or 3, or 0.
fn range(az: f64, fnu: f64, largest: f64) -> i32 {
    if az > largest || fnu > largest {
        4
    } else if az > largest.sqrt() || fnu > largest.sqrt() {
        3
    } else {
        0
    }
}

/// The Hankel function of the kind `m`, 1 or 2.
pub(super) fn besh(z: C, fnu: f64, kode: i32, m: i32) -> (C, i32, i32) {
    let mut cy = [C::new(f64::NAN, f64::NAN); 1];
    if (z.re == 0.0 && z.im == 0.0) || fnu < 0.0 {
        return (cy[0], 1, 0);
    }
    let mm = 3 - m - m;
    let fmm = f64::from(mm);
    let zn = z * C::new(0.0, -fmm);
    let (xn, yn) = (zn.re, zn.im);
    let az = z.norm();
    let mut ierr = range(az, fnu, 0.5 / TOL);
    if ierr == 4 {
        return (cy[0], 4, 0);
    }
    let ufl = f64::MIN_POSITIVE * 1e3;
    if az < ufl {
        return (cy[0], 2, 0);
    }
    let mut nz = 0;
    if fnu <= FNUL {
        if fnu > 1.0 && fnu <= 2.0 && az <= TOL {
            if -fnu * (0.5 * az).ln() > ELIM {
                return (cy[0], 2, 0);
            }
        } else if fnu > 2.0 {
            let nuf = uoik(zn, fnu, kode, 2, &mut cy);
            if nuf < 0 {
                return (cy[0], 2, 0);
            }
            nz += nuf;
            if nuf == 1 {
                if xn < 0.0 {
                    return (cy[0], 2, 0);
                }
                return (cy[0], ierr, nz);
            }
        }
        if xn < 0.0 || (xn == 0.0 && yn < 0.0 && m == 2) {
            let nw = acon(zn, fnu, kode, -mm, &mut cy);
            if nw < 0 {
                return (cy[0], if nw == -1 { 2 } else { 5 }, 0);
            }
            nz = nw;
        } else {
            nz = bknu(zn, fnu, kode, &mut cy);
        }
    } else {
        let mut mr = 0;
        let mut zn = zn;
        if !(xn >= 0.0 && (xn != 0.0 || yn >= 0.0 || m != 2)) {
            mr = -mm;
            if xn == 0.0 && yn < 0.0 {
                zn = -zn;
            }
        }
        let nw = bunk(zn, fnu, kode, mr, &mut cy);
        if nw < 0 {
            return (cy[0], if nw == -1 { 2 } else { 5 }, 0);
        }
        nz += nw;
    }
    let sgn = if mm > 0 { -FRAC_PI_2 } else { FRAC_PI_2 };
    let inu = fnu as i64;
    let inuh = inu / 2;
    let ir = inu - 2 * inuh;
    let arg = (fnu - (inu - ir) as f64) * sgn;
    let rhpi = 1.0 / sgn;
    let mut csgn = C::new(-rhpi * arg.sin(), rhpi * arg.cos());
    if inuh % 2 == 1 {
        csgn = -csgn;
    }
    let rtol = 1.0 / TOL;
    let mut w = cy[0];
    let mut atol = 1.0;
    if big(w) <= ufl * rtol {
        w *= rtol;
        atol = TOL;
    }
    w *= csgn;
    ierr = if nz < 0 { 5 } else { ierr };
    (w * atol, ierr, nz)
}

/// `I`.
pub(super) fn besi(z: C, fnu: f64, kode: i32) -> (C, i32, i32) {
    let mut cy = [C::new(f64::NAN, f64::NAN); 1];
    if fnu < 0.0 {
        return (cy[0], 1, 0);
    }
    let az = z.norm();
    let ierr = range(az, fnu, LARGEST);
    if ierr == 4 {
        return (cy[0], 4, 0);
    }
    let mut zn = z;
    let mut csgn = re(1.0);
    if z.re < 0.0 {
        zn = -z;
        let inu = fnu as i64;
        let mut arg = (fnu - inu as f64) * PI;
        if z.im < 0.0 {
            arg = -arg;
        }
        csgn = cis(arg);
        if inu % 2 == 1 {
            csgn = -csgn;
        }
    }
    let nz = binu(zn, fnu, kode, &mut cy);
    if nz < 0 {
        return (cy[0], if nz == -2 { 5 } else { 2 }, 0);
    }
    if z.re > 0.0 || nz == 1 {
        return (cy[0], ierr, nz);
    }
    let rtol = 1.0 / TOL;
    let mut w = cy[0];
    let mut atol = 1.0;
    if big(w) <= f64::MIN_POSITIVE * rtol * 1e3 {
        w *= rtol;
        atol = TOL;
    }
    (atol * (w * csgn), 0, nz)
}

/// `J`.
pub(super) fn besj(z: C, fnu: f64, kode: i32) -> (C, i32, i32) {
    let mut cy = [C::new(f64::NAN, f64::NAN); 1];
    if fnu < 0.0 {
        return (cy[0], 1, 0);
    }
    let az = z.norm();
    let ierr = range(az, fnu, 0.5 / TOL);
    if ierr == 4 {
        return (cy[0], 4, 0);
    }
    let inu = fnu as i64;
    let inuh = inu / 2;
    let ir = inu - 2 * inuh;
    let mut csgn = cis((fnu - (inu - ir) as f64) * FRAC_PI_2);
    if inuh % 2 == 1 {
        csgn = -csgn;
    }
    // -z * i, by parts so that a part that is 0 stays so.
    let mut zn = C::new(z.im, -z.re);
    if z.im < 0.0 {
        zn = -zn;
        csgn = csgn.conj();
    }
    let nz = binu(zn, fnu, kode, &mut cy);
    if nz < 0 {
        return (cy[0], if nz == -2 { 5 } else { 2 }, 0);
    }
    if nz == 1 {
        return (cy[0], ierr, nz);
    }
    let rtol = 1.0 / TOL;
    let mut w = cy[0];
    let mut atol = 1.0;
    if big(w) <= f64::MIN_POSITIVE * rtol * 1e3 {
        w *= rtol;
        atol = TOL;
    }
    (atol * (w * csgn), ierr, nz)
}

/// `K`.
pub(super) fn besk(z: C, fnu: f64, kode: i32) -> (C, i32, i32) {
    let mut cy = [C::new(f64::NAN, f64::NAN); 1];
    if (z.re == 0.0 && z.im == 0.0) || fnu < 0.0 {
        return (cy[0], 1, 0);
    }
    let az = z.norm();
    let ierr = range(az, fnu, LARGEST);
    if ierr == 4 {
        return (cy[0], 4, 0);
    }
    if az < f64::MIN_POSITIVE * 1e3 {
        return (cy[0], 2, 0);
    }
    let mr = if z.im < 0.0 { -1 } else { 1 };
    if fnu <= FNUL {
        if fnu > 2.0 {
            let nuf = uoik(z, fnu, kode, 2, &mut cy);
            if nuf < 0 {
                return (cy[0], 2, 0);
            }
            if nuf == 1 {
                if z.re < 0.0 {
                    return (cy[0], 2, 0);
                }
                return (cy[0], ierr, nuf);
            }
        } else if fnu > 1.0 && az <= TOL && -fnu * (0.5 * az).ln() > ELIM {
            return (cy[0], 2, 0);
        }
        let nw = if z.re >= 0.0 {
            bknu(z, fnu, kode, &mut cy)
        } else {
            acon(z, fnu, kode, mr, &mut cy)
        };
        if nw < 0 {
            return (cy[0], if nw == -1 { 2 } else { 5 }, 0);
        }
        return (cy[0], ierr, nw);
    }
    let nw = bunk(z, fnu, kode, if z.re < 0.0 { mr } else { 0 }, &mut cy);
    if nw < 0 {
        return (cy[0], if nw == -1 { 2 } else { 5 }, 0);
    }
    (cy[0], ierr, nw)
}

/// `Y`, from the two Hankel functions.
pub(super) fn besy(z: C, fnu: f64, kode: i32) -> (C, i32, i32) {
    let nan = C::new(f64::NAN, f64::NAN);
    if (z.re == 0.0 && z.im == 0.0) || fnu < 0.0 {
        return (nan, 1, 0);
    }
    let (h1, ierr, nz1) = besh(z, fnu, kode, 1);
    if ierr != 0 && ierr != 3 {
        return (h1, ierr, 0);
    }
    let (h2, ierr, nz2) = besh(z, fnu, kode, 2);
    if ierr != 0 && ierr != 3 {
        return (h1, ierr, 0);
    }
    let hci = C::new(0.0, 0.5);
    if kode != 2 {
        return (hci * (h2 - h1), ierr, nz1.min(nz2));
    }
    let ex = cis(z.re);
    let tay = (z.im + z.im).abs();
    let ey = if tay < ELIM { (-tay).exp() } else { 0.0 };
    let (c1, c2) = if z.im < 0.0 {
        (ex, ey * ex.conj())
    } else {
        (ey * ex, ex.conj())
    };
    let rtol = 1.0 / TOL;
    let ascle = 1e3 * f64::MIN_POSITIVE * rtol;
    let product = |mut w: C, c: C| {
        let mut atol = 1.0;
        if big(w) <= ascle {
            w *= rtol;
            atol = TOL;
        }
        w * c * atol
    };
    let st = product(h2, c2) - product(h1, c1);
    let nz = i32::from(st == C::new(0.0, 0.0) && ey == 0.0);
    (st * hci, ierr, nz)
}

/// The series of `Ai`, `Bi` or a derivative for `|z| <= 1`: the two sums.
fn airy_series(z: C, fid: f64) -> (C, C) {
    let az = z.norm();
    let (mut s1, mut s2) = (re(1.0), re(1.0));
    let aa = az * az;
    if aa >= TOL / az {
        let (mut trm1, mut trm2) = (re(1.0), re(1.0));
        let mut atrm = 1.0;
        let z3 = z * z * z;
        let az3 = az * aa;
        let mut d1 = (2.0 + fid) * (3.0 + fid + fid);
        let mut d2 = (3.0 - fid - fid) * (4.0 - fid);
        let mut ad = d1.min(d2);
        let mut ak = 24.0 + 9.0 * fid;
        let mut bk = 30.0 - 9.0 * fid;
        for _ in 1..26 {
            trm1 *= z3 / d1;
            s1 += trm1;
            trm2 *= z3 / d2;
            s2 += trm2;
            atrm *= az3 / ad;
            d1 += ak;
            d2 += bk;
            ad = d1.min(d2);
            if atrm < TOL * ad {
                break;
            }
            ak += 18.0;
            bk += 18.0;
        }
    }
    (s1, s2)
}

/// `2 z^(3/2) / 3` for the large arguments of the Airy functions, on the side of the branch that
/// they need.
fn airy_zeta(z: C, csq: C) -> C {
    let mut zta = z * csq * (2.0 / 3.0);
    if z.re < 0.0 {
        zta.re = -zta.re.abs();
    }
    if z.im == 0.0 && z.re <= 0.0 {
        zta.re = 0.0;
    }
    zta
}

/// `Ai(z)` for `id = 0`, `Ai'(z)` for 1.
pub(super) fn airy(z: C, id: i32, kode: i32) -> (C, i32, i32) {
    const C1: f64 = 0.355_028_053_887_817_24;
    const C2: f64 = 0.258_819_403_792_806_8;
    const COEF: f64 = 0.183_776_298_473_930_68;
    let az = z.norm();
    let fid = f64::from(id);
    let zero = C::new(0.0, 0.0);
    if az <= 1.0 {
        if az < TOL {
            let tiny = 1e3 * f64::MIN_POSITIVE;
            if id != 1 {
                let s1 = if az > tiny { C2 * z } else { zero };
                return (C1 - s1, 0, 0);
            }
            let s1 = if az > tiny.sqrt() { z * z * 0.5 } else { zero };
            return (-C2 + s1 * C1, 0, 0);
        }
        let (s1, s2) = airy_series(z, fid);
        let mut ai = if id != 1 {
            s1 * C1 - z * s2 * C2
        } else {
            let mut ai = -s2 * C2;
            if az > TOL {
                ai += z * z * s1 * C1 / (1.0 + fid);
            }
            ai
        };
        if kode != 1 {
            ai *= (z * csqrt(z) * (2.0 / 3.0)).exp();
        }
        return (ai, 0, 0);
    }
    let fnu = (1.0 + fid) / 3.0;
    let largest = LARGEST.min(0.5 / TOL).powf(2.0 / 3.0);
    if az > largest {
        return (re(f64::NAN), 4, 0);
    }
    let ierr = if az > largest.sqrt() { 3 } else { 0 };
    let csq = csqrt(z);
    let zta = airy_zeta(z, csq);
    let mut iflag = false;
    let mut sfac = 1.0;
    let mut cy = [zero; 1];
    let nz;
    let mut aa = zta.re;
    if aa < 0.0 || z.re <= 0.0 {
        if kode != 2 && aa <= -ALIM {
            aa = -aa + 0.25 * az.ln();
            iflag = true;
            sfac = TOL;
            if aa > ELIM {
                return (zero, 2, 0);
            }
        }
        let mr = if z.im < 0.0 { -1 } else { 1 };
        let nn = acai(zta, fnu, kode, mr, &mut cy);
        if nn < 0 {
            return if nn == -1 {
                (zero, ierr, 1)
            } else {
                (zero, 5, 0)
            };
        }
        nz = nn;
    } else {
        if kode != 2 && aa >= ALIM {
            aa = -aa - 0.25 * az.ln();
            iflag = true;
            sfac = 1.0 / TOL;
            if aa < -ELIM {
                return (zero, ierr, 1);
            }
        }
        nz = bknu(zta, fnu, kode, &mut cy);
    }
    let mut s1 = cy[0] * COEF;
    if !iflag {
        let v = if id != 1 { csq * s1 } else { -z * s1 };
        return (v, ierr, nz);
    }
    s1 *= sfac;
    if id != 1 {
        s1 *= csq;
    } else {
        s1 *= -z;
    }
    (s1 / sfac, ierr, nz)
}

/// `Bi(z)` for `id = 0`, `Bi'(z)` for 1.
pub(super) fn biry(z: C, id: i32, kode: i32) -> (C, i32, i32) {
    const C1: f64 = 0.614_926_627_446_000_7;
    const C2: f64 = 0.448_288_357_353_826_36;
    const COEF: f64 = 0.577_350_269_189_625_8;
    let az = z.norm();
    let fid = f64::from(id);
    let zero = C::new(0.0, 0.0);
    if az <= 1.0 {
        if az < TOL {
            return (re(C1 * (1.0 - fid) + fid * C2), 0, 0);
        }
        let (s1, s2) = airy_series(z, fid);
        let mut bi = if id != 1 {
            s1 * C1 + z * s2 * C2
        } else {
            let mut bi = s2 * C2;
            if az > TOL {
                bi += z * z * s1 * C1 / (1.0 + fid);
            }
            bi
        };
        if kode != 1 {
            let zta = z * csqrt(z) * (2.0 / 3.0);
            bi *= (-zta.re.abs()).exp();
        }
        return (bi, 0, 0);
    }
    let largest = LARGEST.min(0.5 / TOL).powf(2.0 / 3.0);
    if az > largest {
        return (re(f64::NAN), 4, 0);
    }
    let ierr = if az > largest.sqrt() { 3 } else { 0 };
    let csq = csqrt(z);
    let mut zta = airy_zeta(z, csq);
    let mut sfac = 1.0;
    let aa = zta.re;
    if kode != 2 {
        let mut bb = aa.abs();
        if bb >= ALIM {
            bb += 0.25 * az.ln();
            sfac = TOL;
            if bb > ELIM {
                return (re(f64::NAN), 2, 0);
            }
        }
    }
    let mut fmr = 0.0;
    if aa < 0.0 || z.re <= 0.0 {
        fmr = if z.im < 0.0 { -PI } else { PI };
        zta = -zta;
    }
    let mut cy = [zero; 1];
    let fnu = (1.0 + fid) / 3.0;
    let nz = binu(zta, fnu, kode, &mut cy);
    if nz < 0 {
        return (re(f64::NAN), if nz == -1 { 2 } else { 5 }, 0);
    }
    let s1 = cy[0] * cis(fmr * fnu) * sfac;
    let fnu = (2.0 - fid) / 3.0;
    let mut cy = [zero; 2];
    binu(zta, fnu, kode, &mut cy);
    let cy0 = cy[0] * sfac;
    let cy1 = cy[1] * sfac;
    let s2 = cy0 * (fnu + fnu) * rdiv(1.0, zta) + cy1;
    let mut s1 = (s1 + s2 * cis(fmr * (fnu - 1.0))) * COEF;
    if id != 1 {
        s1 *= csq;
    } else {
        s1 *= z;
    }
    (s1 / sfac, ierr, 0)
}
