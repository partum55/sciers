"""The noncentral distributions, distribution functions solved for a parameter, and more distributions."""

from ._base import _elementwise

__all__ = ["bdtrik", "bdtrin", "btdtria", "btdtrib", "chdtriv", "chndtr", "chndtridf", "chndtrinc", "chndtrix",
           "fdtridfd", "gdtria", "gdtrib", "gdtrix", "kolmogi", "kolmogorov", "nbdtrik", "nbdtrin", "ncfdtr",
           "ncfdtri", "ncfdtridfd", "ncfdtridfn", "ncfdtrinc", "nctdtr", "nctdtridf", "nctdtrinc", "nctdtrit",
           "nrdtrimn", "nrdtrisd", "owens_t", "pdtrik", "smirnov", "smirnovi", "stdtridf", "tklmbda"]

chndtr = _elementwise("chndtr", "x df nc", "The distribution function of the noncentral chi-square distribution.")
chndtrix = _elementwise("chndtrix", "p df nc", "The ``x`` with ``chndtr(x, df, nc) = p``.")
chndtridf = _elementwise("chndtridf", "x p nc", "The degrees of freedom ``df`` with ``chndtr(x, df, nc) = p``.")
chndtrinc = _elementwise("chndtrinc", "x df p", "The noncentrality ``nc`` with ``chndtr(x, df, nc) = p``.")
ncfdtr = _elementwise("ncfdtr", "dfn dfd nc f", "The distribution function of the noncentral F distribution.")
ncfdtri = _elementwise("ncfdtri", "dfn dfd nc p", "The ``f`` with ``ncfdtr(dfn, dfd, nc, f) = p``.")
ncfdtridfd = _elementwise("ncfdtridfd", "dfn p nc f", "The ``dfd`` with ``ncfdtr(dfn, dfd, nc, f) = p``.")
ncfdtridfn = _elementwise("ncfdtridfn", "p dfd nc f", "The ``dfn`` with ``ncfdtr(dfn, dfd, nc, f) = p``.")
ncfdtrinc = _elementwise("ncfdtrinc", "dfn dfd p f", "The noncentrality ``nc`` with ``ncfdtr(dfn, dfd, nc, f) = p``.")
nctdtr = _elementwise("nctdtr", "df nc t", "The distribution function of the noncentral t distribution.")
nctdtrit = _elementwise("nctdtrit", "df nc p", "The ``t`` with ``nctdtr(df, nc, t) = p``.")
nctdtridf = _elementwise("nctdtridf", "p nc t", "The degrees of freedom ``df`` with ``nctdtr(df, nc, t) = p``.")
nctdtrinc = _elementwise("nctdtrinc", "df p t", "The noncentrality ``nc`` with ``nctdtr(df, nc, t) = p``.")
btdtria = _elementwise("btdtria", "p b x", "The ``a`` with ``betainc(a, b, x) = p``.")
btdtrib = _elementwise("btdtrib", "a p x", "The ``b`` with ``betainc(a, b, x) = p``.")
bdtrik = _elementwise("bdtrik", "y n p", "The ``k``, a real number, with ``bdtr(k, n, p) = y``.")
bdtrin = _elementwise("bdtrin", "k y p", "The ``n``, a real number, with ``bdtr(k, n, p) = y``.")
nbdtrik = _elementwise("nbdtrik", "y n p", "The ``k``, a real number, with ``nbdtr(k, n, p) = y``.")
nbdtrin = _elementwise("nbdtrin", "k y p", "The ``n``, a real number, with ``nbdtr(k, n, p) = y``.")
gdtria = _elementwise("gdtria", "p b x", "The ``a`` with ``gdtr(a, b, x) = p``.")
gdtrib = _elementwise("gdtrib", "a p x", "The ``b`` with ``gdtr(a, b, x) = p``.")
gdtrix = _elementwise("gdtrix", "a b p", "The ``x`` with ``gdtr(a, b, x) = p``.")
pdtrik = _elementwise("pdtrik", "p m", "The ``k``, a real number, with ``pdtr(k, m) = p``.")
chdtriv = _elementwise("chdtriv", "p x", "The ``v`` with ``chdtr(v, x) = p``.")
fdtridfd = _elementwise("fdtridfd", "dfn p x", "The ``dfd`` with ``fdtr(dfn, dfd, x) = p``.")
stdtridf = _elementwise("stdtridf", "p t", "The degrees of freedom ``df`` with ``stdtr(df, t) = p``.")
nrdtrimn = _elementwise("nrdtrimn", "p std x",
                         "The mean of the normal distribution with deviation ``std`` whose ``p`` quantile is ``x``.")
nrdtrisd = _elementwise("nrdtrisd", "mn p x",
                         "The deviation of the normal distribution with mean ``mn`` whose ``p`` quantile is ``x``.")
kolmogorov = _elementwise("kolmogorov", "y", "The survival function of Kolmogorov's distribution.")
kolmogi = _elementwise("kolmogi", "p", "The inverse of ``kolmogorov``.")
smirnov = _elementwise("smirnov", "n d", "The survival function of Smirnov's one-sided distribution of ``n`` points.")
smirnovi = _elementwise("smirnovi", "n p", "The ``d`` with ``smirnov(n, d) = p``.")
owens_t = _elementwise("owens_t", "h a", "Owen's T function.")
tklmbda = _elementwise("tklmbda", "x lmbda", "The distribution function of the Tukey-Lambda distribution.")
