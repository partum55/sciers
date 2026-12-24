//! Partial fraction expansions: `residue`, `residuez`, their inverses and `unique_roots`.
//!
//! Follows `scipy/signal/_signaltools.py`.

use faer::c64;
use numers::{Array, DType, Result, poly};

use super::{complex, cvector, expand, narrow, product, value};
use crate::field::work_dtype;

fn zero() -> c64 {
    c64::new(0.0, 0.0)
}

/// How a group of close poles is made one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootType {
    /// The greatest, by real part and then by imaginary part.
    Max,
    /// The smallest.
    Min,
    /// The mean.
    Avg,
}

fn order(a: &c64, b: &c64) -> std::cmp::Ordering {
    a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im))
}

fn grouped(p: &[c64], tol: f64, rtype: RootType) -> (Vec<c64>, Vec<usize>) {
    let mut used = vec![false; p.len()];
    let (mut unique, mut multiplicity) = (Vec::new(), Vec::new());
    for i in 0..p.len() {
        if used[i] {
            continue;
        }
        let group: Vec<usize> = (0..p.len())
            .filter(|&j| !used[j] && (p[j] - p[i]).norm() <= tol)
            .collect();
        let values = group.iter().map(|&j| p[j]);
        unique.push(match rtype {
            RootType::Max => values.max_by(order).unwrap_or(p[i]),
            RootType::Min => values.min_by(order).unwrap_or(p[i]),
            RootType::Avg => values.sum::<c64>() / group.len() as f64,
        });
        multiplicity.push(group.len());
        group.iter().for_each(|&j| used[j] = true);
    }
    (unique, multiplicity)
}

/// `scipy.signal.unique_roots`: the roots of `p` with those closer than `tol` made one, and how
/// many each stands for.
pub fn unique_roots(p: &Array, tol: f64, rtype: RootType) -> Result<(Array, Vec<usize>)> {
    let dtype = work_dtype(&[p])?;
    let (unique, multiplicity) = grouped(&complex(p)?, tol, rtype);
    Ok((narrow(&unique, &[unique.len()], dtype)?, multiplicity))
}

/// For each power of each pole, the product of the other factors of the denominator, and the
/// denominator.
fn factors(poles: &[c64], multiplicity: &[usize], powers: bool) -> (Vec<Vec<c64>>, Vec<c64>) {
    let monomial = |p: c64| expand(&[p]);
    let mut current = vec![c64::new(1.0, 0.0)];
    let mut suffixes = vec![current.clone()];
    for (&pole, &mult) in poles.iter().zip(multiplicity).skip(1).rev() {
        (0..mult).for_each(|_| current = product(&current, &monomial(pole)));
        suffixes.push(current.clone());
    }
    suffixes.reverse();
    let mut out = Vec::new();
    let mut current = vec![c64::new(1.0, 0.0)];
    for ((&pole, &mult), suffix) in poles.iter().zip(multiplicity).zip(&suffixes) {
        let mut block = Vec::new();
        for i in 0..mult {
            if i == 0 || powers {
                block.push(product(&current, suffix));
            }
            current = product(&current, &monomial(pole));
        }
        out.extend(block.into_iter().rev());
    }
    (out, current)
}

fn at(c: &[c64], x: c64) -> c64 {
    c.iter().fold(zero(), |s, &c| s * x + c)
}

/// The quotient and the remainder of two polynomials.
fn divide(num: &[c64], den: &[c64]) -> (Vec<c64>, Vec<c64>) {
    if num.len() < den.len() {
        return (vec![zero()], num.to_vec());
    }
    let mut rest = num.to_vec();
    let q: Vec<c64> = (0..=num.len() - den.len())
        .map(|i| {
            let q = rest[i] / den[0];
            for (j, &d) in den.iter().enumerate() {
                rest[i + j] -= q * d;
            }
            q
        })
        .collect();
    (q, rest.split_off(num.len() - den.len() + 1))
}

/// `p + q`, both highest power first.
fn add(p: &[c64], q: &[c64]) -> Vec<c64> {
    let n = p.len().max(q.len());
    let mut out = vec![zero(); n];
    for c in [p, q] {
        out[n - c.len()..]
            .iter_mut()
            .zip(c)
            .for_each(|(o, c)| *o += c);
    }
    out
}

fn residues_of(poles: &[c64], multiplicity: &[usize], numerator: &[c64]) -> Vec<c64> {
    let (denominators, _) = factors(poles, multiplicity, false);
    let mut out = Vec::new();
    for ((&pole, &mult), factor) in poles.iter().zip(multiplicity).zip(denominators) {
        if mult == 1 {
            out.push(at(numerator, pole) / at(&factor, pole));
            continue;
        }
        let monomial = expand(&[pole]);
        let (factor, d) = divide(&factor, &monomial);
        let mut numer = numerator.to_vec();
        let mut block = Vec::new();
        for _ in 0..mult {
            let (q, n) = divide(&numer, &monomial);
            let r = n.last().copied().unwrap_or(zero()) / d.last().copied().unwrap_or(zero());
            let less: Vec<c64> = factor.iter().map(|f| -r * f).collect();
            numer = add(&q, &less);
            block.push(r);
        }
        out.extend(block.into_iter().rev());
    }
    out
}

/// A partial fraction expansion: `residues[i] / (s - poles[i])^n`, with `n` counting the repeats
/// of a pole, and the direct polynomial `k`.
#[derive(Clone, Debug)]
pub struct Residue {
    pub r: Array,
    pub p: Array,
    pub k: Array,
}

/// `scipy.signal.residue` of `b(s) / a(s)`, or `residuez` of `b(z^-1) / a(z^-1)` if `inverse`.
/// Poles closer than `tol` are one repeated pole.
pub fn residue(b: &Array, a: &Array, tol: f64, rtype: RootType, inverse: bool) -> Result<Residue> {
    let complex_input = matches!(work_dtype(&[b, a])?, DType::C64 | DType::C128);
    let trim = |c: &Array| -> Result<Vec<c64>> {
        let mut c = complex(c)?;
        let is = |c: &c64| *c != zero();
        if inverse {
            c.truncate(c.iter().rposition(is).map_or(0, |i| i + 1));
        } else {
            c.drain(..c.iter().position(is).unwrap_or(c.len()));
        }
        Ok(c)
    };
    let (mut b, mut a) = (trim(b)?, trim(a)?);
    if a.is_empty() {
        return Err(value("Denominator `a` is zero.".into()));
    }
    if inverse && a[0] == zero() {
        return Err(value(
            "First coefficient of determinant `a` must be non-zero.".into(),
        ));
    }
    let input = if complex_input {
        cvector(a.clone())?
    } else {
        super::vector(a.iter().map(|a| a.re).collect())?
    };
    let poles = complex(&poly::roots(&input)?)?;
    let real_poles = !complex_input && poles.iter().all(|p| p.im == 0.0);
    // By magnitude.
    let sorted = |v: &[c64]| {
        let mut index: Vec<usize> = (0..v.len()).collect();
        index.sort_by(|&i, &j| v[i].norm().total_cmp(&v[j].norm()));
        index
    };
    let dtype = |real: bool| if real { DType::F64 } else { DType::C128 };
    let make = |v: &[c64], real: bool| narrow(v, &[v.len()], dtype(real));
    if b.is_empty() {
        let sorted_poles: Vec<c64> = sorted(&poles).into_iter().map(|i| poles[i]).collect();
        return Ok(Residue {
            r: make(&vec![zero(); poles.len()], true)?,
            p: make(&sorted_poles, real_poles)?,
            k: make(&[], true)?,
        });
    }
    if inverse {
        b.reverse();
        a.reverse();
    }
    let mut k = Vec::new();
    if b.len() >= a.len() {
        (k, b) = divide(&b, &a);
    }
    let (unique, counts) = grouped(&poles, tol, rtype);
    let order = sorted(&unique);
    let unique: Vec<c64> = order.iter().map(|&i| unique[i]).collect();
    let counts: Vec<usize> = order.iter().map(|&i| counts[i]).collect();
    let at_poles: Vec<c64> = if inverse {
        unique.iter().map(|p| p.inv()).collect()
    } else {
        unique.clone()
    };
    let mut r = residues_of(&at_poles, &counts, &b);
    let mut p = Vec::with_capacity(poles.len());
    let mut i = 0;
    for (&pole, &count) in unique.iter().zip(&counts) {
        for power in 1..=count {
            p.push(pole);
            r[i] = if inverse {
                r[i] * (-pole).powi(power as i32) / a[0]
            } else {
                r[i] / a[0]
            };
            i += 1;
        }
    }
    if inverse {
        k.reverse();
    }
    let real_values = !complex_input && real_poles;
    Ok(Residue {
        r: make(&r, real_values)?,
        p: make(&p, real_poles)?,
        k: make(&k, !complex_input)?,
    })
}

/// Groups poles that follow each other within `tol`; the first of a group stands for it.
fn following(p: &[c64], tol: f64) -> (Vec<c64>, Vec<usize>) {
    let (mut unique, mut multiplicity): (Vec<c64>, Vec<usize>) = (Vec::new(), Vec::new());
    for &pole in p {
        match (unique.last(), multiplicity.last_mut()) {
            (Some(&last), Some(n)) if (pole - last).norm() <= tol => *n += 1,
            _ => {
                unique.push(pole);
                multiplicity.push(1);
            }
        }
    }
    (unique, multiplicity)
}

/// `scipy.signal.invres`, or `invresz` if `inverse`: the numerator and denominator of an expansion
/// as [`residue`] gives it.
pub fn invres(r: &Array, p: &Array, k: &Array, tol: f64, inverse: bool) -> Result<(Array, Array)> {
    let complex_input = matches!(work_dtype(&[r, p, k])?, DType::C64 | DType::C128);
    let (r, p, mut k) = (complex(r)?, complex(p)?, complex(k)?);
    let (unique, counts) = following(&p, tol);
    let (factors, denominator) = factors(&unique, &counts, true);
    let is = |c: &c64| *c != zero();
    if inverse {
        k.truncate(k.iter().rposition(is).map_or(0, |i| i + 1));
    } else {
        k.drain(..k.iter().position(is).unwrap_or(k.len()));
    }
    // In `z^-1`, coefficients are held lowest power first.
    let turned = |v: &[c64]| -> Vec<c64> {
        match inverse {
            true => v.iter().rev().copied().collect(),
            false => v.to_vec(),
        }
    };
    let mut numerator = if k.is_empty() {
        vec![zero()]
    } else {
        product(&turned(&k), &turned(&denominator))
    };
    for (&residue, factor) in r.iter().zip(factors) {
        let term: Vec<c64> = turned(&factor).into_iter().map(|f| f * residue).collect();
        numerator = add(&numerator, &term);
    }
    if inverse {
        numerator.reverse();
    }
    let dtype = if complex_input {
        DType::C128
    } else {
        DType::F64
    };
    Ok((
        narrow(&numerator, &[numerator.len()], dtype)?,
        narrow(&denominator, &[denominator.len()], dtype)?,
    ))
}
