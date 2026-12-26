//! The [Matrix Market](https://math.nist.gov/MatrixMarket/formats.html) format of dense and sparse matrices, with the
//! rules of `scipy.io.mmread` and `mmwrite`.
//!
//! ```
//! use sciers::io::matrix_market::{Matrix, Options, read, write};
//!
//! let text = b"%%MatrixMarket matrix coordinate real symmetric\n2 2 2\n1 1 1.5\n2 1 4\n";
//! let (header, matrix) = read(text)?;
//! assert_eq!((header.rows, header.cols, header.entries), (2, 2, 2));
//! let Matrix::Coordinate { data, .. } = &matrix else { unreachable!() };
//! assert_eq!(data.to_vec::<f64>(), Some(vec![1.5, 4.0, 4.0])); // the entry above the diagonal is there too
//!
//! let mut out = Vec::new();
//! write(&mut out, &matrix, &Options::default())?;
//! assert!(out.ends_with(b"2 2 3\n1 1 1.5\n2 1 4\n1 2 4\n"));
//! # Ok::<(), sciers::Error>(())
//! ```

use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use numers::complex::Complex;
use numers::dtype::Item;
use numers::{Array, DType, Error, Order, Result};

use crate::par;

/// Whether every element is in the file, column after column, or some with their positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Array,
    Coordinate,
}

/// What the elements are. `Double` is a common misspelling of `Real`, and `UnsignedInteger` an extension of SciPy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    Real,
    Double,
    Complex,
    Integer,
    UnsignedInteger,
    Pattern,
}

/// Which elements above the diagonal follow from those below it, and are not in the file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Symmetry {
    #[default]
    General,
    Symmetric,
    SkewSymmetric,
    Hermitian,
}

/// The names of the variants in a file.
macro_rules! names {
    ($t:ident: $($v:ident = $name:literal),*) => {
        impl $t {
            pub fn name(self) -> &'static str {
                match self { $($t::$v => $name),* }
            }
            /// The variant of a name, in any case.
            pub fn parse(name: &str) -> Option<$t> {
                [$($t::$v),*].into_iter().find(|v| v.name().eq_ignore_ascii_case(name))
            }
        }
    };
}
names!(Format: Array = "array", Coordinate = "coordinate");
names!(Field: Real = "real", Double = "double", Complex = "complex", Integer = "integer",
    UnsignedInteger = "unsigned-integer", Pattern = "pattern");
names!(Symmetry: General = "general", Symmetric = "symmetric", SkewSymmetric = "skew-symmetric",
    Hermitian = "hermitian");

/// What the first lines of a file say.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub format: Format,
    pub field: Field,
    pub symmetry: Symmetry,
    pub rows: usize,
    pub cols: usize,
    /// The number of entries in a sparse file, `rows * cols` for a dense one.
    pub entries: usize,
    /// The comments, without the `%` that each line starts with.
    pub comment: String,
    /// How many lines the header takes.
    lines: usize,
}

/// A matrix of a file. The arrays of a sparse one have the same length; entries at the same place add up.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // There is one of a file, so its size does not matter.
pub enum Matrix {
    Array(Array),
    Coordinate {
        shape: (usize, usize),
        row: Array,
        col: Array,
        data: Array,
    },
}

/// How to write a matrix.
#[derive(Clone, Debug, Default)]
pub struct Options<'a> {
    pub comment: &'a str,
    /// If it is not general, only the elements on and below the diagonal are written.
    pub symmetry: Symmetry,
    /// The number of significant digits. As many as it takes to read the same number back, if `None`.
    pub precision: Option<usize>,
    /// Whether to write only the positions of a sparse matrix.
    pub pattern: bool,
}

/// What is wrong with a line.
enum Bad {
    Syntax(&'static str),
    Range,
}

impl Bad {
    fn at(self, line: usize) -> Error {
        match self {
            Bad::Syntax(what) => Error::Value(format!("Line {line}: {what}")),
            Bad::Range => Error::Bounds(format!("Line {line}: Integer out of range.")),
        }
    }
}

const INVALID_INT: Bad = Bad::Syntax("Invalid integer value.");

fn is_blank(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r')
}

fn skip_blanks(s: &[u8]) -> &[u8] {
    let n = s.iter().take_while(|&&b| is_blank(b)).count();
    &s[n..]
}

/// The decimal digits that `s` starts with as a number, and how many there are.
#[inline]
fn digits(s: &[u8]) -> std::result::Result<(u64, usize), Bad> {
    let n = s.iter().take_while(|b| b.is_ascii_digit()).count();
    if n == 0 {
        return Err(INVALID_INT);
    }
    let value = s[..n].iter().try_fold(0u64, |v, &b| {
        v.checked_mul(10)?.checked_add(u64::from(b - b'0'))
    });
    Ok((value.ok_or(Bad::Range)?, n))
}

/// An integer that `s` starts with, and the rest.
#[inline]
fn integer(s: &[u8]) -> std::result::Result<(i64, &[u8]), Bad> {
    let negative = s.first() == Some(&b'-');
    let (value, n) = digits(&s[usize::from(negative)..])?;
    let value = match negative {
        true => 0i64.checked_sub_unsigned(value),
        false => i64::try_from(value).ok(),
    };
    Ok((value.ok_or(Bad::Range)?, &s[n + usize::from(negative)..]))
}

/// A floating-point number that `s` starts with, and the rest. An exponent can have the `D` of Fortran.
#[inline]
fn float(s: &[u8]) -> std::result::Result<(f64, &[u8]), Bad> {
    const INVALID: Bad = Bad::Syntax("Invalid floating-point value.");
    let count = |at: usize| s[at..].iter().take_while(|b| b.is_ascii_digit()).count();
    let start = usize::from(s.first() == Some(&b'-'));
    let whole = count(start);
    let mut end = start + whole;
    let mut fraction = 0;
    if s.get(end) == Some(&b'.') {
        fraction = count(end + 1);
        end += 1 + fraction;
    }
    let mut fortran = None;
    if whole + fraction == 0 {
        let sign = if start == 1 { -1.0 } else { 1.0 };
        let rest = &s[start..];
        let is = |word: &str| {
            rest.get(..word.len())
                .is_some_and(|w| w.eq_ignore_ascii_case(word.as_bytes()))
        };
        return match () {
            () if is("infinity") => Ok((sign * f64::INFINITY, &rest[8..])),
            () if is("inf") => Ok((sign * f64::INFINITY, &rest[3..])),
            () if is("nan") => Ok((f64::NAN, &rest[3..])),
            () => Err(INVALID),
        };
    }
    if let Some(b'e' | b'E' | b'd' | b'D') = s.get(end) {
        let sign = usize::from(matches!(s.get(end + 1), Some(b'+' | b'-')));
        let n = count((end + 1 + sign).min(s.len()));
        if n > 0 {
            fortran = matches!(s[end], b'd' | b'D').then_some(end);
            end += 1 + sign + n;
        }
    }
    let text = std::str::from_utf8(&s[..end]).map_err(|_| INVALID)?;
    let value = match fortran {
        None => text.parse(),
        Some(d) => format!("{}e{}", &text[..d], &text[d + 1..]).parse(),
    };
    Ok((value.map_err(|_| INVALID)?, &s[end..]))
}

/// The integer in decimal at the end of `out`.
#[inline]
fn push_integer(out: &mut Vec<u8>, mut n: u64) {
    let mut buffer = [0; 20];
    let mut at = buffer.len();
    loop {
        at -= 1;
        buffer[at] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    out.extend_from_slice(&buffer[at..]);
}

/// The shortest text of `x` that reads as `x`, or that of a number of significant digits, as the library Ryu, which SciPy
/// uses, would write it.
macro_rules! push_float {
    ($out:expr, $x:expr, $precision:expr) => {{
        let (out, x): (&mut Vec<u8>, _) = ($out, $x);
        // Writing to a vector does not fail.
        if x.is_infinite() {
            out.extend_from_slice(if x > 0.0 { b"Infinity" } else { b"-Infinity" });
        } else if x.is_nan() {
            out.extend_from_slice(if $precision.is_none() { b"NaN" } else { b"nan" });
        } else if let Some(p) = $precision {
            // More digits than any number has would only be zeros.
            let _ = write!(out, "{x:.*e}", p.clamp(1, 1100) - 1);
            // The exponent has a sign and two digits in C.
            let e = out
                .iter()
                .rposition(|&b| b == b'e')
                .map_or(out.len(), |e| e + 1);
            let negative = out[e] == b'-';
            if !negative {
                out.insert(e, b'+');
            }
            if out.len() == e + 2 {
                out.insert(e + 1, b'0');
            }
        } else {
            let _ = write!(out, "{x:E}");
            if out.ends_with(b"E0") {
                out.truncate(out.len() - 2);
            }
        }
    }};
}

/// An element of a matrix as it is in a file.
trait Value: Item {
    const FIELD: Field;
    /// What stands for the elements of a pattern.
    const ONE: Self;
    /// Unsigned integers have no negatives.
    const HAS_NEGATIVE: bool = true;
    fn read(s: &[u8]) -> std::result::Result<Self, Bad>;
    fn push(self, out: &mut Vec<u8>, precision: Option<usize>);
    fn negative(self) -> Self;
    fn conjugate(self) -> Self {
        self
    }

    /// The element on the other side of the diagonal.
    fn mirrored(self, symmetry: Symmetry) -> Self {
        match symmetry {
            Symmetry::SkewSymmetric => self.negative(),
            Symmetry::Hermitian => self.conjugate(),
            _ => self,
        }
    }
}

macro_rules! real {
    ($t:ty) => {
        impl Value for $t {
            const FIELD: Field = Field::Real;
            const ONE: Self = 1.0;
            fn read(s: &[u8]) -> std::result::Result<Self, Bad> {
                float(s).map(|(x, _)| x as $t)
            }
            fn push(self, out: &mut Vec<u8>, precision: Option<usize>) {
                push_float!(out, self, precision);
            }
            fn negative(self) -> Self {
                -self
            }
        }

        impl Value for Complex<$t> {
            const FIELD: Field = Field::Complex;
            const ONE: Self = Complex { re: 1.0, im: 0.0 };
            fn read(s: &[u8]) -> std::result::Result<Self, Bad> {
                let (re, rest) = float(s)?;
                let (im, _) = float(skip_blanks(rest))?;
                Ok(Complex {
                    re: re as $t,
                    im: im as $t,
                })
            }
            fn push(self, out: &mut Vec<u8>, precision: Option<usize>) {
                push_float!(out, self.re, precision);
                out.push(b' ');
                push_float!(out, self.im, precision);
            }
            fn negative(self) -> Self {
                Complex {
                    re: -self.re,
                    im: -self.im,
                }
            }
            fn conjugate(self) -> Self {
                Complex {
                    re: self.re,
                    im: -self.im,
                }
            }
        }
    };
}
real!(f32);
real!(f64);

impl Value for i64 {
    const FIELD: Field = Field::Integer;
    const ONE: Self = 1;
    fn read(s: &[u8]) -> std::result::Result<Self, Bad> {
        integer(s).map(|(x, _)| x)
    }
    fn push(self, out: &mut Vec<u8>, _precision: Option<usize>) {
        if self < 0 {
            out.push(b'-');
        }
        push_integer(out, self.unsigned_abs());
    }
    fn negative(self) -> Self {
        self.wrapping_neg()
    }
}

impl Value for u64 {
    const FIELD: Field = Field::UnsignedInteger;
    const ONE: Self = 1;
    const HAS_NEGATIVE: bool = false;
    fn read(s: &[u8]) -> std::result::Result<Self, Bad> {
        digits(s).map(|(x, _)| x)
    }
    fn push(self, out: &mut Vec<u8>, _precision: Option<usize>) {
        push_integer(out, self);
    }
    fn negative(self) -> Self {
        self.wrapping_neg()
    }
}

/// The integers of row and column numbers: `i32` if they fit.
trait Position: Item {
    fn of(i: usize) -> Self;
    fn at(self) -> usize;
}

macro_rules! position {
    ($t:ty) => {
        impl Position for $t {
            fn of(i: usize) -> Self {
                i as $t
            }
            fn at(self) -> usize {
                self as usize
            }
        }
    };
}
position!(i32);
position!(i64);

impl Header {
    /// Reads the lines up to that with the size of the matrix, and leaves `source` after it.
    pub fn read(source: &mut impl BufRead) -> Result<Header> {
        let mut lines = 0;
        let mut next = |line: &mut Vec<u8>| {
            line.clear();
            lines += 1;
            source
                .read_until(b'\n', line)
                .map_err(|e| Error::Io(e.to_string()))?;
            let ended = line.last() == Some(&b'\n');
            line.truncate(line.trim_ascii_end().len());
            Ok::<_, Error>((lines, ended))
        };
        let mut line = Vec::new();
        next(&mut line)?;
        let banner = String::from_utf8_lossy(&line).into_owned();
        let mut words = banner.split_ascii_whitespace();
        if !matches!(words.next(), Some("%%MatrixMarket" | "%MatrixMarket")) {
            return Err(Bad::Syntax("Not a Matrix Market file. Missing banner.").at(1));
        }
        let mut word = || words.next().unwrap_or("");
        let element = |name: &str| {
            Error::Value(format!(
                "Line 1: Invalid MatrixMarket header element: {name}"
            ))
        };
        let object = word();
        if object.eq_ignore_ascii_case("vector") {
            return Err(Error::Value(
                "Vector Matrix Market files not supported.".into(),
            ));
        } else if !object.eq_ignore_ascii_case("matrix") {
            return Err(element(object));
        }
        let name = word();
        let format = Format::parse(name).ok_or_else(|| element(name))?;
        let name = word();
        let field = Field::parse(name).ok_or_else(|| element(name))?;
        let name = word();
        let symmetry = Symmetry::parse(name).ok_or_else(|| element(name))?;

        let mut comments = Vec::new();
        let (sizes, at) = loop {
            let (at, ended) = next(&mut line)?;
            match skip_blanks(&line) {
                [] if !ended => {
                    return Err(Bad::Syntax("Invalid MatrixMarket header: Premature EOF").at(at));
                }
                [] => {}
                [b'%', comment @ ..] => {
                    comments.push(String::from_utf8_lossy(comment).into_owned());
                }
                sizes => break (sizes, at),
            }
        };
        let expected = if format == Format::Array { 2 } else { 3 };
        let (mut size, mut rest) = ([0; 3], sizes);
        for (k, s) in size.iter_mut().enumerate().take(expected) {
            let (value, left) = integer(skip_blanks(rest)).map_err(|e| e.at(at))?;
            *s = usize::try_from(value).map_err(|_| {
                let what = if k < 2 { "dimensions" } else { "NNZ" };
                Error::Value(format!("Line {at}: Matrix {what} can't be negative."))
            })?;
            rest = left;
        }
        if !skip_blanks(rest).is_empty() {
            return Err(Error::Value(format!(
                "Line {at}: Header dimension line not of length {expected}"
            )));
        }
        let [rows, cols, entries] = size;
        let entries = match format {
            Format::Array => rows.checked_mul(cols).ok_or(Error::Overflow)?,
            Format::Coordinate => entries,
        };
        Ok(Header {
            format,
            field,
            symmetry,
            rows,
            cols,
            entries,
            comment: comments.join("\n"),
            lines: at,
        })
    }
}

/// Some lines of a file.
#[derive(Default)]
struct Part<'a> {
    text: &'a [u8],
    /// The number of the first line.
    line: usize,
    /// How many of the lines are not blank.
    entries: usize,
}

/// The lines of `text`, which starts at line `line`, in parts to read in parallel.
fn split(text: &[u8], mut line: usize) -> Vec<Part<'_>> {
    const PART: usize = 1 << 18;
    let (mut parts, mut rest) = (Vec::new(), text);
    while !rest.is_empty() {
        let from = PART.min(rest.len());
        let end = rest[from..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(rest.len(), |n| from + n + 1);
        let (part, after) = rest.split_at(end);
        parts.push(Part {
            text: part,
            ..Part::default()
        });
        rest = after;
    }
    par::for_each(parts.iter_mut().collect(), text.len(), |_, p| {
        // The lines are counted where the numbers of the parts will be.
        for l in p.text.split_inclusive(|&b| b == b'\n') {
            p.line += 1;
            p.entries += usize::from(!skip_blanks(l.strip_suffix(b"\n").unwrap_or(l)).is_empty());
        }
    });
    for p in &mut parts {
        line += std::mem::replace(&mut p.line, line);
    }
    parts
}

/// Calls `f` with each line of `part` that is not blank and with the slots for it, of which each line has one in each of
/// the slices behind `slots`.
fn each_line<'a>(
    part: &Part<'a>,
    too_long: &'static str,
    slots: usize,
    mut f: impl FnMut(usize, &'a [u8]) -> std::result::Result<(), Bad>,
) -> Result<()> {
    let mut entry = 0;
    for (n, line) in part.text.split(|&b| b == b'\n').enumerate() {
        let line = skip_blanks(line);
        if line.is_empty() {
            continue;
        }
        let read = if entry < slots {
            f(entry, line)
        } else {
            Err(Bad::Syntax(too_long))
        };
        read.map_err(|e| e.at(part.line + n))?;
        entry += 1;
    }
    Ok(())
}

/// The error for `missing` lines too few.
fn truncated(missing: usize) -> Error {
    Error::Value(format!("Truncated file. Expected another {missing} lines."))
}

/// `n` slots for entries of at least `width` bytes each, if `text` is long enough to have them.
fn enough(text: &[u8], n: usize, width: usize) -> Result<()> {
    let most = (text.len() + 1) / width;
    if n > most {
        return Err(truncated(n - most));
    }
    Ok(())
}

/// Splits the first `n` elements, or all if there are fewer, off a slice.
fn take<'a, T>(rest: &mut &'a mut [T], n: usize) -> &'a mut [T] {
    let all = std::mem::take(rest);
    let (first, left) = all.split_at_mut(n.min(all.len()));
    *rest = left;
    first
}

/// The first `n` values of the lines of a dense matrix.
fn values<T: Value>(text: &[u8], line: usize, n: usize) -> Result<Vec<T>> {
    enough(text, n, 2)?;
    let parts = split(text, line);
    let found: usize = parts.iter().map(|p| p.entries).sum();
    let mut out = vec![T::ONE; n];
    let mut results: Vec<Result<()>> = parts.iter().map(|_| Ok(())).collect();
    let mut rest = out.as_mut_slice();
    let work = parts
        .iter()
        .zip(&mut results)
        .map(|(p, r)| (p, take(&mut rest, p.entries), r))
        .collect();
    par::for_each(work, text.len(), |_, (part, out, result)| {
        const LONG: &str = "Too many values in array (file too long)";
        *result = each_line(part, LONG, out.len(), |k, line| {
            out[k] = T::read(line)?;
            Ok(())
        });
    });
    results.into_iter().collect::<Result<()>>()?;
    if found < n {
        return Err(truncated(n - found));
    }
    Ok(out)
}

/// Whether the elements above the diagonal can be made from those of `T` below it.
fn check_mirror<T: Value>(symmetry: Symmetry) -> Result<()> {
    if symmetry == Symmetry::SkewSymmetric && !T::HAS_NEGATIVE {
        return Err(Error::Bounds(
            "A skew-symmetric matrix cannot have unsigned integers.".into(),
        ));
    }
    Ok(())
}

fn dense<T: Value>(h: &Header, text: &[u8]) -> Result<Matrix> {
    let line = h.lines + 1;
    if h.symmetry == Symmetry::General {
        let columns = values::<T>(text, line, h.entries)?;
        let a = Array::from_vec(columns, &[h.cols, h.rows])?;
        return Ok(Matrix::Array(a.t().try_copy(Order::C)?));
    }
    check_mirror::<T>(h.symmetry)?;
    let n = h.rows;
    if n != h.cols {
        return Err(Error::Value(format!(
            "A {} matrix must be square, not {n} x {}.",
            h.symmetry.name(),
            h.cols
        )));
    }
    // A skew-symmetric matrix has zeros on its diagonal, which are not in the file.
    let skip = usize::from(h.symmetry == Symmetry::SkewSymmetric);
    // `n * n` is within range, as the header was read.
    let lower = n * n.saturating_sub(1) / 2 + if skip == 0 { n } else { 0 };
    let columns = values::<T>(text, line, lower)?;
    let mut a = Array::zeros(T::DTYPE, &[n, n], Order::C)?;
    let mut from = columns.into_iter();
    if let Some(out) = a.as_mut_slice::<T>() {
        for j in 0..n {
            for i in j + skip..n {
                let Some(x) = from.next() else { break };
                out[j * n + i] = x.mirrored(h.symmetry);
                out[i * n + j] = x;
            }
        }
    }
    Ok(Matrix::Array(a))
}

fn sparse<I: Position, T: Value>(h: &Header, text: &[u8]) -> Result<Matrix> {
    let n = h.entries;
    let pattern = h.field == Field::Pattern;
    if h.symmetry != Symmetry::General {
        check_mirror::<T>(h.symmetry)?;
    }
    enough(text, n, 4)?;
    let parts = split(text, h.lines + 1);
    let found: usize = parts.iter().map(|p| p.entries).sum();
    let (mut row, mut col) = (vec![I::of(0); n], vec![I::of(0); n]);
    let mut data = vec![T::ONE; n];
    let mut results: Vec<Result<()>> = parts.iter().map(|_| Ok(())).collect();
    let (mut rows, mut cols, mut xs) = (&mut row[..], &mut col[..], &mut data[..]);
    let work = parts
        .iter()
        .zip(&mut results)
        .map(|(p, r)| {
            let k = p.entries;
            (
                p,
                take(&mut rows, k),
                take(&mut cols, k),
                take(&mut xs, k),
                r,
            )
        })
        .collect();
    par::for_each(work, text.len(), |_, (part, row, col, x, result)| {
        const LONG: &str = "Too many lines in file (file too long)";
        *result = each_line(part, LONG, x.len(), |k, line| {
            let (i, rest) = integer(line)?;
            let (j, rest) = integer(skip_blanks(rest))?;
            if !pattern {
                x[k] = T::read(skip_blanks(rest))?;
            }
            let within = |i: i64, n: usize, what| match usize::try_from(i) {
                Ok(i) if (1..=n).contains(&i) => Ok(I::of(i - 1)),
                _ => Err(Bad::Syntax(what)),
            };
            row[k] = within(i, h.rows, "Row index out of bounds")?;
            col[k] = within(j, h.cols, "Column index out of bounds")?;
            Ok(())
        });
    });
    results.into_iter().collect::<Result<()>>()?;
    if found < n {
        return Err(truncated(n - found));
    }
    if h.symmetry != Symmetry::General {
        for k in 0..n {
            let (i, j) = (row[k], col[k]);
            if i.at() == j.at() {
                continue;
            }
            if j.at() >= h.rows || i.at() >= h.cols {
                return Err(Error::Value(format!(
                    "Entry {}, {} has no place on the other side of the diagonal.",
                    i.at() + 1,
                    j.at() + 1
                )));
            }
            row.push(j);
            col.push(i);
            data.push(data[k].mirrored(h.symmetry));
        }
    }
    let len = data.len();
    Ok(Matrix::Coordinate {
        shape: (h.rows, h.cols),
        row: Array::from_vec(row, &[len])?,
        col: Array::from_vec(col, &[len])?,
        data: Array::from_vec(data, &[len])?,
    })
}

/// Calls the generic function with the type of the elements of a file, `f64`, `Complex<f64>`, `i64` or `u64`.
macro_rules! with_field {
    ($field:expr, $T:ident => $body:expr) => {
        match $field {
            Field::Real | Field::Double | Field::Pattern => {
                type $T = f64;
                $body
            }
            Field::Complex => {
                type $T = Complex<f64>;
                $body
            }
            Field::Integer => {
                type $T = i64;
                $body
            }
            Field::UnsignedInteger => {
                type $T = u64;
                $body
            }
        }
    };
}

/// The matrix in the text of a file. A sparse matrix that the file says is symmetric has the entries above the diagonal
/// too, after the others.
pub fn read(text: &[u8]) -> Result<(Header, Matrix)> {
    let mut body = text;
    let h = Header::read(&mut body)?;
    let matrix = match h.format {
        Format::Array if h.field == Field::Pattern => {
            return Err(Error::Value("Array matrices may not be pattern.".into()));
        }
        Format::Array => with_field!(h.field, T => dense::<T>(&h, body)),
        Format::Coordinate if i32::try_from(h.rows.max(h.cols)).is_ok() => {
            with_field!(h.field, T => sparse::<i32, T>(&h, body))
        }
        Format::Coordinate => with_field!(h.field, T => sparse::<i64, T>(&h, body)),
    }?;
    Ok((h, matrix))
}

/// Writes `n` entries, each by a call of `push` with its number, many at a time and in parallel.
fn write_entries(
    out: &mut impl Write,
    n: usize,
    push: impl Fn(&mut Vec<u8>, usize) + Sync + Send,
) -> Result<()> {
    const PART: usize = 1 << 13;
    let mut buffers = vec![Vec::new(); 128.min(n.div_ceil(PART))];
    let mut from = 0;
    while from < n {
        let count = (n - from).min(PART * buffers.len());
        let used = count.div_ceil(PART);
        // About as many elementary operations as that for each entry.
        let work = count.saturating_mul(64);
        par::for_each(buffers[..used].iter_mut().collect(), work, |k, buffer| {
            buffer.clear();
            let start = from + k * PART;
            for entry in start..(start + PART).min(from + count) {
                push(buffer, entry);
            }
        });
        for buffer in &buffers[..used] {
            out.write_all(buffer)
                .map_err(|e| Error::Io(e.to_string()))?;
        }
        from += count;
    }
    Ok(())
}

/// The elements of `x` in row-major order as those of `T`.
fn elements<T: Item>(x: &Array) -> Result<Vec<T>> {
    let x = x.astype(T::DTYPE)?;
    x.to_vec::<T>()
        .ok_or_else(|| Error::Type("unexpected dtype".into()))
}

fn write_as<T: Value>(out: &mut impl Write, matrix: &Matrix, options: &Options) -> Result<()> {
    let (format, rows, cols) = match matrix {
        Matrix::Array(a) => {
            let &[rows, cols] = a.shape() else {
                return Err(Error::Value("Only 2D arrays supported.".into()));
            };
            (Format::Array, rows, cols)
        }
        Matrix::Coordinate { shape, .. } => (Format::Coordinate, shape.0, shape.1),
    };
    let symmetry = options.symmetry;
    if symmetry != Symmetry::General && rows != cols {
        return Err(Error::Value(format!(
            "A {} matrix must be square, not {rows} x {cols}.",
            symmetry.name()
        )));
    }
    let pattern = options.pattern && format == Format::Coordinate;
    let field = if pattern { Field::Pattern } else { T::FIELD };
    let mut head = |entries: Option<usize>| {
        writeln!(
            out,
            "%%MatrixMarket matrix {} {} {}\n%{}\n{rows} {cols}{}",
            format.name(),
            field.name(),
            symmetry.name(),
            options.comment.replace('\n', "\n%"),
            entries.map_or(String::new(), |n| format!(" {n}")),
        )
        .map_err(|e| Error::Io(e.to_string()))
    };
    match matrix {
        Matrix::Array(a) => {
            head(None)?;
            let x = elements::<T>(&a.t())?;
            write_entries(out, x.len(), |text, k| {
                let (j, i) = (k / rows, k % rows);
                let given = match symmetry {
                    Symmetry::General => true,
                    Symmetry::SkewSymmetric => i > j,
                    _ => i >= j,
                };
                if given {
                    x[k].push(text, options.precision);
                    text.push(b'\n');
                }
            })
        }
        Matrix::Coordinate { row, col, data, .. } => {
            let (mut i, mut j) = (elements::<i64>(row)?, elements::<i64>(col)?);
            let mut x = if pattern {
                vec![T::ONE; i.len()]
            } else {
                elements::<T>(data)?
            };
            if i.len() != j.len() || i.len() != x.len() {
                return Err(Error::Value(
                    "row, col and data must have the same length.".into(),
                ));
            }
            if symmetry != Symmetry::General {
                let below: Vec<usize> = (0..i.len()).filter(|&k| i[k] >= j[k]).collect();
                x = below.iter().map(|&k| x[k]).collect();
                (i, j) = below.iter().map(|&k| (i[k], j[k])).unzip();
            }
            head(Some(i.len()))?;
            write_entries(out, i.len(), |text, k| {
                (i[k] + 1).push(text, None);
                text.push(b' ');
                (j[k] + 1).push(text, None);
                if !pattern {
                    text.push(b' ');
                    x[k].push(text, options.precision);
                }
                text.push(b'\n');
            })
        }
    }
}

/// Writes a dense matrix as an array, or a sparse one as coordinates. Integers and booleans are written as integers.
pub fn write(out: &mut impl Write, matrix: &Matrix, options: &Options) -> Result<()> {
    let (Matrix::Array(x) | Matrix::Coordinate { data: x, .. }) = matrix;
    match x.dtype() {
        DType::Bool | DType::I8 | DType::I16 | DType::I32 | DType::I64 => {
            write_as::<i64>(out, matrix, options)
        }
        DType::U8 | DType::U16 => write_as::<i64>(out, matrix, options),
        DType::U32 | DType::U64 => write_as::<u64>(out, matrix, options),
        DType::F16 | DType::F32 => write_as::<f32>(out, matrix, options),
        DType::F64 => write_as::<f64>(out, matrix, options),
        DType::C64 => write_as::<Complex<f32>>(out, matrix, options),
        DType::C128 => write_as::<Complex<f64>>(out, matrix, options),
        other => Err(Error::Type(format!(
            "Matrix Market files cannot hold elements of type {other}"
        ))),
    }
}

fn open(path: &Path) -> Result<File> {
    File::open(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))
}

/// The header of a file.
pub fn mminfo(path: impl AsRef<Path>) -> Result<Header> {
    Header::read(&mut BufReader::new(open(path.as_ref())?))
}

/// The matrix in a file: see [`read`].
pub fn mmread(path: impl AsRef<Path>) -> Result<Matrix> {
    let mut text = Vec::new();
    std::io::Read::read_to_end(&mut open(path.as_ref())?, &mut text)
        .map_err(|e| Error::Io(e.to_string()))?;
    read(&text).map(|(_, matrix)| matrix)
}

/// Writes a matrix to a file, over what was in it: see [`write()`].
pub fn mmwrite(path: impl AsRef<Path>, matrix: &Matrix, options: &Options) -> Result<()> {
    let mut file = File::create(path).map_err(|e| Error::Io(e.to_string()))?;
    write(&mut file, matrix, options)
}
