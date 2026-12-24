"""``scipy.signal.windows`` on the Rust core.

All windows are ``float64`` numbers. ``xp=`` converts the result to that array library.
"""

import numbers as _numbers
import operator as _operator
import warnings as _warnings

import numers as _nm

from .._sciers import _signal

__all__ = ["barthann", "bartlett", "blackman", "blackmanharris", "bohman", "boxcar", "chebwin", "cosine", "dpss",
           "exponential", "flattop", "gaussian", "general_cosine", "general_gaussian", "general_hamming",
           "get_window", "hamming", "hann", "kaiser", "kaiser_bessel_derived", "lanczos", "nuttall", "parzen",
           "taylor", "triang", "tukey"]


def _out(w, xp, device):
    if xp is None:
        if device not in (None, "cpu"):
            raise ValueError(f"Unsupported device {device!r}")
        return w
    return xp.asarray(w) if device is None else xp.asarray(w, device=device)


def _length(M):
    if int(M) != M or M < 0:
        raise ValueError("Window length M must be a non-negative integer")
    return int(M)


def _window(name, M, sym, params=(), xp=None, device=None):
    w = _signal.window(name, _length(M), bool(sym), [float(p) for p in params])
    return _out(w, xp, device)


def general_cosine(M, a, sym=True):
    """A weighted sum of cosines with the weights ``a``."""
    w = _window("general_cosine", M, sym, a)
    # In the array library of the weights.
    xp = getattr(a, "__array_namespace__", None)
    return w if xp is None else xp().asarray(w)


def boxcar(M, sym=True, *, xp=None, device=None):
    """The rectangular window."""
    return _window("boxcar", M, sym, (), xp, device)


def triang(M, sym=True, *, xp=None, device=None):
    """The triangular window."""
    return _window("triang", M, sym, (), xp, device)


def parzen(M, sym=True, *, xp=None, device=None):
    """The window of Parzen."""
    return _window("parzen", M, sym, (), xp, device)


def bohman(M, sym=True, *, xp=None, device=None):
    """The window of Bohman."""
    return _window("bohman", M, sym, (), xp, device)


def blackman(M, sym=True, *, xp=None, device=None):
    """The window of Blackman."""
    return _window("blackman", M, sym, (), xp, device)


def nuttall(M, sym=True, *, xp=None, device=None):
    """The window of Blackman and Harris with the coefficients of Nuttall."""
    return _window("nuttall", M, sym, (), xp, device)


def blackmanharris(M, sym=True, *, xp=None, device=None):
    """The window of Blackman and Harris."""
    return _window("blackmanharris", M, sym, (), xp, device)


def flattop(M, sym=True, *, xp=None, device=None):
    """The flat top window."""
    return _window("flattop", M, sym, (), xp, device)


def bartlett(M, sym=True, *, xp=None, device=None):
    """The window of Bartlett: triangular, with zeros at its ends."""
    return _window("bartlett", M, sym, (), xp, device)


def hann(M, sym=True, *, xp=None, device=None):
    """The window of Hann."""
    return _window("hann", M, sym, (), xp, device)


def tukey(M, alpha=0.5, sym=True, *, xp=None, device=None):
    """The window of Tukey, a fraction ``alpha`` of which is in cosine tapers."""
    return _window("tukey", M, sym, [alpha], xp, device)


def barthann(M, sym=True, *, xp=None, device=None):
    """The window of Bartlett and Hann."""
    return _window("barthann", M, sym, (), xp, device)


def general_hamming(M, alpha, sym=True, *, xp=None, device=None):
    """``alpha - (1 - alpha) * cos(2 * pi * n / (M - 1))``."""
    return _window("general_hamming", M, sym, [alpha], xp, device)


def hamming(M, sym=True, *, xp=None, device=None):
    """The window of Hamming."""
    return _window("hamming", M, sym, (), xp, device)


def kaiser(M, beta, sym=True, *, xp=None, device=None):
    """The window of Kaiser with the shape ``beta``."""
    return _window("kaiser", M, sym, [beta], xp, device)


def kaiser_bessel_derived(M, beta, *, sym=True, xp=None, device=None):
    """The window derived from that of Kaiser, of even length."""
    if not sym:
        raise ValueError("Kaiser-Bessel Derived windows are only defined for symmetric shapes")
    if M < 1:
        return _out(_nm.zeros(0), xp, device)
    return _window("kaiser_bessel_derived", M, sym, [beta], xp, device)


def gaussian(M, std, sym=True, *, xp=None, device=None):
    """The Gaussian window with the standard deviation ``std``."""
    return _window("gaussian", M, sym, [std], xp, device)


def general_gaussian(M, p, sig, sym=True, *, xp=None, device=None):
    """``exp(-abs(n / sig) ** (2 * p) / 2)``."""
    return _window("general_gaussian", M, sym, [p, sig], xp, device)


def chebwin(M, at, sym=True, *, xp=None, device=None):
    """The window of Dolph and Chebyshev, with side lobes ``at`` decibels down."""
    if abs(at) < 45:
        _warnings.warn("This window is not suitable for spectral analysis for attenuation values lower than about "
                       "45dB because the equivalent noise bandwidth of a Chebyshev window does not grow monotonically "
                       "with increasing sidelobe attenuation when the attenuation is smaller than about 45 dB.",
                       stacklevel=2)
    return _window("chebwin", M, sym, [at], xp, device)


def cosine(M, sym=True, *, xp=None, device=None):
    """The cosine window."""
    return _window("cosine", M, sym, (), xp, device)


def exponential(M, center=None, tau=1.0, sym=True, *, xp=None, device=None):
    """``exp(-abs(n - center) / tau)``."""
    if sym and center is not None:
        raise ValueError("If sym==True, center must be None.")
    return _window("exponential", M, sym, [tau] if center is None else [tau, center], xp, device)


def taylor(M, nbar=4, sll=30, norm=True, sym=True, *, xp=None, device=None):
    """The window of Taylor, with ``nbar`` side lobes near ``sll`` decibels down."""
    return _window("taylor", M, sym, [_operator.index(nbar), sll, bool(norm)], xp, device)


def dpss(M, NW, Kmax=None, sym=True, norm=None, return_ratios=False, *, xp=None, device=None):
    """The first ``Kmax`` discrete prolate spheroidal (Slepian) sequences, or only the first."""
    if norm is None:
        norm = "approximate" if Kmax is None else 2
    if norm not in (2, "approximate", "subsample"):
        raise ValueError(f"norm must be one of (2, 'approximate', 'subsample'), got {norm}")
    singleton = Kmax is None
    Kmax = 1 if singleton else Kmax
    M = _length(M)
    if M <= 1:
        w = _out(_nm.ones(M), xp, device)
        if not return_ratios:
            return w
        return w, 1.0 if singleton else _out(_nm.ones(1), xp, device)
    Kmax = _operator.index(Kmax)
    if not 0 < Kmax <= M:
        raise ValueError("Kmax must be greater than 0 and less than M")
    w, ratios = _signal.dpss(M, float(NW), Kmax, bool(sym), "two" if norm == 2 else norm)
    if singleton:
        w, ratios = w[0], ratios[0]
    w = _out(w, xp, device)
    return (w, _out(ratios, xp, device)) if return_ratios else w


def lanczos(M, *, sym=True, xp=None, device=None):
    """The window of Lanczos, a sinc."""
    return _window("lanczos", M, sym, (), xp, device)


# The names of every window, and whether it needs parameters (None: may have them).
_NAMES = {
    ("barthann", "brthan", "bth"): (barthann, False),
    ("bartlett", "bart", "brt"): (bartlett, False),
    ("blackman", "black", "blk"): (blackman, False),
    ("blackmanharris", "blackharr", "bkh"): (blackmanharris, False),
    ("bohman", "bman", "bmn"): (bohman, False),
    ("boxcar", "box", "ones", "rect", "rectangular"): (boxcar, False),
    ("chebwin", "cheb"): (chebwin, True),
    ("cosine", "halfcosine"): (cosine, False),
    ("dpss",): (dpss, True),
    ("exponential", "poisson"): (exponential, None),
    ("flattop", "flat", "flt"): (flattop, False),
    ("gaussian", "gauss", "gss"): (gaussian, True),
    ("general cosine", "general_cosine"): (general_cosine, True),
    ("general gaussian", "general_gaussian", "general gauss", "general_gauss", "ggs"): (general_gaussian, True),
    ("general hamming", "general_hamming"): (general_hamming, True),
    ("hamming", "hamm", "ham"): (hamming, False),
    ("hann", "han"): (hann, False),
    ("kaiser", "ksr"): (kaiser, True),
    ("kaiser bessel derived", "kaiser_bessel_derived", "kbd"): (kaiser_bessel_derived, True),
    ("lanczos", "sinc"): (lanczos, False),
    ("nuttall", "nutl", "nut"): (nuttall, False),
    ("parzen", "parz", "par"): (parzen, False),
    ("taylor", "taylorwin"): (taylor, None),
    ("triangle", "triang", "tri"): (triang, False),
    ("tukey", "tuk"): (tukey, None),
}
_WINDOWS = {name: window for names, window in _NAMES.items() for name in names}


def get_window(window, Nx, fftbins=True, *, xp=None, device=None):
    """The window of ``Nx`` numbers that a name, ``(name, parameters...)`` or the ``beta`` of Kaiser describes,
    periodic if ``fftbins``, else symmetric.
    """
    if not (Nx > 0 and isinstance(Nx, _numbers.Integral)):
        raise ValueError(f"Parameter {Nx=} is not a positive integer")
    if not isinstance(fftbins, bool):
        raise ValueError(f"Parameter {fftbins=} is not of type bool!")  # noqa: TRY004, as SciPy
    if not isinstance(window, str | tuple):
        try:
            beta = float(window)
        except Exception as e:
            raise ValueError(f"Parameter {window=} must be a tuple, a string or a float!") from e
        return kaiser(Nx, beta, not fftbins, xp=xp, device=device)
    if isinstance(window, tuple) and not isinstance(window[0], str):
        raise ValueError(f"First tuple entry of parameter {window=} is not a str!")  # noqa: TRY004, as SciPy

    sym = not fftbins
    name, args = (window, ()) if isinstance(window, str) else (window[0], window[1:])
    if name.endswith("_symmetric"):
        sym, name = True, name.removesuffix("_symmetric")
    elif name.endswith("_periodic"):
        sym, name = False, name.removesuffix("_periodic")
    if name not in _WINDOWS:
        raise ValueError(f"Invalid window name '{name}' in parameter {window=}!")
    function, needs = _WINDOWS[name]
    if args and needs is False:
        raise ValueError(f"'{name}' does not allow parameters, but {window=}!")
    if not args and needs:
        raise ValueError(f"'{name}' must have parameters, but {window=}!")

    if function is dpss:
        if len(args) != 1:
            raise ValueError(f"Window {name} must have one parameter but {window=}")
        return dpss(Nx, args[0], sym=sym, xp=xp, device=device)
    if function is general_cosine:
        if not (xp is None and device is None):
            raise ValueError("'general_cosine' does not accept the parameters xp and device not being None!")
        return general_cosine(Nx, *args, sym=sym)
    return function(Nx, *args, sym=sym, xp=xp, device=device)
