# Third-party notices

Parts of `sciers::cluster`, `sciers::fft`, `sciers::linalg`, `sciers::optimize`, `sciers::integrate`, `sciers::interpolate`,
`sciers::signal`, `sciers::spatial` and `sciers::special`, and of the Python package in `python/sciers`, are translations
of, or closely follow, the software below.

`integrate::quad` follows the algorithms of QUADPACK (R. Piessens, E. de Doncker-Kapenga, C. W. Überhuber and D. K.
Kahaner), which is in the public domain. The coefficients of DOP853 are by E. Hairer, as SciPy has them.

## SciPy

`diff`, `dogbox`, `linear`, `linesearch`, `minimize`, `newton_cg`, `powell`, `roots`, `scalar` and `trust` follow
`scipy/optimize`.
In `integrate`, `samples`, `gauss` and `ivp` follow `scipy/integrate`. `fft::fht` and the functions around it follow
`scipy/fft/_fftlog_backend.py`. `interpolate` follows `scipy/interpolate`; its
`smoothing` follows `curfit` of FITPACK (P. Dierckx) as `_fitpack_repro.py` there describes it. In `special`, `binom` tells
its cases apart as SciPy does. In `signal`, `windows`, `conv`, `analytic` and `resample` follow `scipy/signal`, and so
do `filters`: `apply`, `design`, `response`, `residue`, `fir`, `lti`, `place`, `spline` (also `_splinemodule.h`) and
`smooth`. `filters::remez` is not SciPy's: it is written from J. H. McClellan, T. W. Parks and L. R. Rabiner, "A computer
program for designing optimum FIR linear phase digital filters" (1973). Its grid and its search for the extremal
frequencies follow the program published with that paper closely.
In `spatial`, `distance`, `kdtree`, `pairs` and `geometry` follow `scipy/spatial`, with the notices below under "spatial",
and `transform` follows `scipy/spatial/transform`, whose Euler and Davenport angles are the algorithm of E. Bernardes
and S. Viollet (PLoS ONE 17(11), 2022).
The kernels of `sparse` follow those of `scipy/sparse/sparsetools` (`csr.h`, `csc.h`, `coo.h`, `dia.h`, `bsr.h`,
`bool_ops.h`, `util.h`), which have no notices of their own and are under SciPy's licence above. The modules of
`python/sciers/sparse` are those of `scipy/sparse`, adapted to numers with shortened docstrings; `_sparsetools.py` has
the signatures of SciPy's routines over the Rust kernels, and `_csparsetools.py` follows `_csparsetools.pyx.in`.
`sparse::csgraph` follows `scipy/sparse/csgraph`: the shortest paths, traversals and conversions by Jake Vanderplas,
Yen's algorithm by Tomer Sery, the strongly connected components by Sebastiano Vigna, the reverse Cuthill-McKee ordering
by Paul Nation (from QuTiP), all under BSD licences, and the Python modules of `python/sciers/sparse/csgraph`. Its
minimum weight matching is a port of `LAPJVS.P` by Anton Volgenant, with the notice below under "csgraph".
In `linalg`, the matrix equations, functions of matrices and derivative of the exponential in `schur` follow
`scipy/linalg` (`_solvers.py`, `_matfuncs.py`, `_matfuncs_inv_ssq.py`, `_matfuncs_sqrtm.py`, `_expm_frechet.py`).
In `cluster`, `linkage`, `hierarchy`, `leaf_order` and `vq` follow `scipy/cluster`, with the notices below under
"cluster". The iterative solvers, estimators and functions of `sparse::linalg` follow `scipy/sparse/linalg`: the Krylov
solvers of `_isolve`, `minres` (a translation of the MATLAB code of the Systems Optimization Laboratory), `lgmres` and
`gcrotmk` by Pauli Virtanen and `lsmr` by David Fong and Michael Saunders, all under SciPy's licence, `_onenormest.py`
and `_expm_multiply.py`; `lsqr` and `_funm_multiply_krylov.py` have the notices below under "sparse.linalg". The modules
of `python/sciers/sparse/linalg` that are not the direct or eigenvalue solvers are those of `_interface.py`,
`_matfuncs.py`, `_norm.py` and `_special_sparse_arrays.py`, adapted to numers. The modules of `python/sciers` follow the Python code, signatures and messages of SciPy's
modules of the same names.

Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
   disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products
   derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## upfirdn

`signal::upfirdn` and its extensions beyond the ends follow `scipy/signal/_upfirdn_apply.pyx`, which was adapted from the
"upfirdn" library with this license:

```text
Copyright (c) 2009, Motorola, Inc

All Rights Reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

* Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

* Neither the name of Motorola nor the names of its contributors may be
used to endorse or promote products derived from this software without
specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## spatial

These parts of `scipy/spatial` have authors of their own, and are under the same terms as SciPy above.

- The distances follow `src/distance_impl.h` and `distance_pybind.cpp`, and `python/sciers/spatial` follows
  `distance.py`: Copyright (c) 2007, 2008, Damian Eads. All rights reserved. (New BSD license; the three conditions and the
  disclaimer are those above, with the author's name in the third.)
- The kd-tree follows `ckdtree/`, `_ckdtree.pyx` and `_kdtree.py`: Copyright Anne M. Archibald 2008; additional
  contributions by Patrick Varilly and Sturla Molden 2012; revision by Sturla Molden 2015; balanced construction written
  by Jake Vanderplas for scikit-learn. Released under the SciPy license.
- `directed_hausdorff` follows `_hausdorff.pyx`: Copyright (C) Tyler Reddy, Richard Gowers, and Max Linke, 2016.
  Distributed under the same BSD license as SciPy.
- `procrustes` follows `_procrustes.py`, written by Justin Kucynski and ported from scikit-bio by Yoshiki Vazquez-Baeza.

## spatial: hulls, triangulations and Voronoi diagrams

`spatial/polytope.rs`, `spatial/exact.rs`, `spatial/hull.rs` and `spatial/delaunay.rs` hold no code of Qhull. They are
written from C. B. Barber, D. P. Dobkin and H. T. Huhdanpaa, The Quickhull algorithm for convex hulls (ACM Transactions on
Mathematical Software 22, 1996). `python/sciers/spatial/_qhull.py` follows the interface of `scipy/spatial/_qhull.pyx`
(Copyright (C) Pauli Virtanen, 2010), and `_plotutils.py` that of `scipy/spatial/_plotutils.py`, under SciPy's licence.

`spatial/spherical.rs` and `python/sciers/spatial/_spherical_voronoi.py` follow `scipy/spatial/_spherical_voronoi.py`:
Copyright (C) Tyler Reddy, Ross Hemsley, Edd Edmondson, Nikolai Nowaczyk, Joe Pitt-Francis, 2015. Distributed under the
same BSD license as SciPy.

`optimization="lloyd"` of `stats.qmc` follows `scipy/stats/_qmc.py`, which is based on
<https://github.com/stefanv/lloyd>:

```
MIT License

Copyright (c) 2021-04-21 Stéfan van der Walt

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## interpolate: scattered points, FITPACK and rational functions

`interpolate/scattered.rs` follows `scipy/interpolate/_interpnd.pyx` (Pauli Virtanen, 2010), `_scattered.py` and `_legacy.py`
have the arguments of `_ndgriddata.py` and `_rbf.py`, and `ndppoly.rs` those of `NdPPoly` in `_interpolate.py`, under SciPy's
licence above.

`interpolate/{smoothing,surface,sphere}.rs` follow `curfit`, `percur`, `parcur`, `clocur`, `surfit`, `regrid`, `sphere` and
`spgrid` of FITPACK by P. Dierckx, as SciPy carries it in `scipy/interpolate/src/dfitpack.c`, a translation to C that has no
notice of its own and that SciPy distributes under its licence above. `_curves.py` and `knot_sets` follow
`scipy/interpolate/_fitpack_repro.py`, and `_surfaces.py` the classes of `_fitpack2.py` and `_fitpack_impl.py`.

`interpolate/rational.rs` and `_rational.py` follow `scipy/interpolate/_bary_rational.py`, under the notice below.

```
Copyright (c) 2017, The Chancellor, Masters and Scholars of the University
of Oxford, and the Chebfun Developers. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    * Neither the name of the University of Oxford nor the names of its
      contributors may be used to endorse or promote products derived from
      this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

`python/sciers/interpolate/_legacy.py` follows `scipy/interpolate/_rbf.py`, under the notice below.

```
Copyright (c) 2006-2007, Robert Hetland <hetland@tamu.edu>
Copyright (c) 2007, John Travers <jtravs@gmail.com>

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
       notice, this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above
       copyright notice, this list of conditions and the following
       disclaimer in the documentation and/or other materials provided
       with the distribution.

    * Neither the name of Robert Hetland nor the names of any
       contributors may be used to endorse or promote products derived
       from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## integrate: differential equations, Lebedev rules and weights

`ivp/lsoda.rs` follows LSODA of ODEPACK (L. R. Petzold and A. C. Hindmarsh, Lawrence Livermore National Laboratory), and
`ivp/vode.rs` DVODE and ZVODE (P. N. Brown, A. C. Hindmarsh and G. D. Byrne), all in the public domain, as SciPy's
translations in `scipy/integrate/src` (`lsoda.c`, `vode.c`, `zvode.c`) have them; these are under SciPy's licence above.
`weight.rs` follows `dqawoe`, `dqawfe`, `dqawse` and `dqawce` of QUADPACK, in the public domain. `bvp.rs`, `quad_vec.rs` and
`cubature.rs` follow `_bvp.py`, `_quad_vec.py`, `_cubature.py` and `_rules` of `scipy/integrate`, under SciPy's licence.

`ivp/dopri.rs` follows DOPRI5 and DOP853 of E. Hairer and G. Wanner (Solving Ordinary Differential Equations I, 2nd
edition, Springer, 1993) as SciPy's translation `dop.c` has them, which is under this licence:

Copyright (C) 2025 SciPy developers

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

    a. Redistributions of source code must retain the above copyright notice,
       this list of conditions and the following disclaimer.
    b. Redistributions in binary form must reproduce the above copyright
       notice, this list of conditions and the following disclaimer in the
       documentation and/or other materials provided with the distribution.
    c. Names of the SciPy Developers may not be used to endorse or promote
       products derived from this software without specific prior written
       permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS
BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
THE POSSIBILITY OF SUCH DAMAGE.

The table of `lebedev.rs` is that of `getLebedevSphere` by Robert Parrish, for the rules of V. I. Lebedev and D. N. Laikov
(A quadrature formula for the sphere of the 131st algebraic order of accuracy, Doklady Mathematics 59 (3), 1999):

Copyright (c) 2010, Robert Parrish
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in
      the documentation and/or other materials provided with the distribution

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

## cluster

These parts of `scipy/cluster` have authors of their own.

- `hierarchy.py`, which `python/sciers/cluster/hierarchy.py` follows: Copyright (C) Damian Eads, 2007-2008. All rights
  reserved. (New BSD license; the three conditions and the disclaimer are those above, with the author's name in the
  third.)
- `vq` follows `_vq.pyx`, originally written in C by Damian Eads and translated to Cython by David Warde-Farley. Released
  under the SciPy license.
- The optimal leaf ordering follows `_optimal_leaf_ordering.pyx`, adapted from github.com/adrianveres/Polo, under the MIT
  license:

  Copyright (c) 2016 Adrian Veres

  Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
  documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
  rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
  persons to whom the Software is furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
  Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
  WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
  COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
  OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## csgraph

The minimum weight matching of `sparse::csgraph` follows `_lapjvsp` of `scipy/sparse/csgraph/_matching.pyx`, a port of
`LAPJVS.P`. BSD-3-Clause (the three conditions and the disclaimer are those above, with the names below in the third):

Copyright 1987-, A. Volgenant/Amsterdam School of Economics, University of Amsterdam. Distributed under 3-clause BSD
license with permission from University of Amsterdam.

## MINPACK

`hybrid` and `levenberg` follow the algorithms of MINPACK. This product includes software developed by the University of
Chicago, as Operator of Argonne National Laboratory. Its license, from <https://www.netlib.org/minpack/disclaimer>:

```text
Minpack Copyright Notice (1999) University of Chicago.  All rights reserved

Redistribution and use in source and binary forms, with or
without modification, are permitted provided that the
following conditions are met:

1. Redistributions of source code must retain the above
copyright notice, this list of conditions and the following
disclaimer.

2. Redistributions in binary form must reproduce the above
copyright notice, this list of conditions and the following
disclaimer in the documentation and/or other materials
provided with the distribution.

3. The end-user documentation included with the
redistribution, if any, must include the following
acknowledgment:

   "This product includes software developed by the
   University of Chicago, as Operator of Argonne National
   Laboratory.

Alternately, this acknowledgment may appear in the software
itself, if and wherever such third-party acknowledgments
normally appear.

4. WARRANTY DISCLAIMER. THE SOFTWARE IS SUPPLIED "AS IS"
WITHOUT WARRANTY OF ANY KIND. THE COPYRIGHT HOLDER, THE
UNITED STATES, THE UNITED STATES DEPARTMENT OF ENERGY, AND
THEIR EMPLOYEES: (1) DISCLAIM ANY WARRANTIES, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO ANY IMPLIED WARRANTIES
OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, TITLE
OR NON-INFRINGEMENT, (2) DO NOT ASSUME ANY LEGAL LIABILITY
OR RESPONSIBILITY FOR THE ACCURACY, COMPLETENESS, OR
USEFULNESS OF THE SOFTWARE, (3) DO NOT REPRESENT THAT USE OF
THE SOFTWARE WOULD NOT INFRINGE PRIVATELY OWNED RIGHTS, (4)
DO NOT WARRANT THAT THE SOFTWARE WILL FUNCTION
UNINTERRUPTED, THAT IT IS ERROR-FREE OR THAT ANY ERRORS WILL
BE CORRECTED.

5. LIMITATION OF LIABILITY. IN NO EVENT WILL THE COPYRIGHT
HOLDER, THE UNITED STATES, THE UNITED STATES DEPARTMENT OF
ENERGY, OR THEIR EMPLOYEES: BE LIABLE FOR ANY INDIRECT,
INCIDENTAL, CONSEQUENTIAL, SPECIAL OR PUNITIVE DAMAGES OF
ANY KIND OR NATURE, INCLUDING BUT NOT LIMITED TO LOSS OF
PROFITS OR LOSS OF DATA, FOR ANY REASON WHATSOEVER, WHETHER
SUCH LIABILITY IS ASSERTED ON THE BASIS OF CONTRACT, TORT
(INCLUDING NEGLIGENCE OR STRICT LIABILITY), OR OTHERWISE,
EVEN IF ANY OF SAID PARTIES HAS BEEN WARNED OF THE
POSSIBILITY OF SUCH LOSS OR DAMAGES.
```

## Boost.Math

The coefficients of Lanczos's approximation in `special::gamma` are those of Boost.Math (`lanczos13m53`).

Boost Software License - Version 1.0 - August 17th, 2003

Permission is hereby granted, free of charge, to any person or organization obtaining a copy of the software and
accompanying documentation covered by this license (the "Software") to use, reproduce, display, distribute, execute, and
transmit the Software, and to prepare derivative works of the Software, and to permit third-parties to whom the Software
is furnished to do so, all subject to the following:

The copyright notices in the Software and this entire statement, including the above license grant, this restriction and
the following disclaimer, must be included in all copies of the Software, in whole or in part, and all derivative works of
the Software, unless such copies or derivative works are solely in the form of machine-executable object code generated by
a source language processor.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, TITLE AND NON-INFRINGEMENT. IN NO EVENT SHALL THE
COPYRIGHT HOLDERS OR ANYONE DISTRIBUTING THE SOFTWARE BE LIABLE FOR ANY DAMAGES OR OTHER LIABILITY, WHETHER IN CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## ndimage

`sciers::ndimage` follows the C code in `scipy/ndimage/src` by Peter J. Verveer (`ni_filters.c`, `ni_support.c`,
`ni_morphology.c`, `ni_measure.c`, `ni_interpolation.c`, `ni_fourier.c`, `nd_image.c`), under the licence below, and
`ni_splines.c` and `_ni_label.pyx` there, which are under SciPy's licence above. `python/sciers/ndimage.py` follows the
Python modules of `scipy.ndimage`.

Copyright (C) 2003-2005 Peter J. Verveer

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
   disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided with the distribution.
3. The name of the author may not be used to endorse or promote products derived from this software without specific
   prior written permission.

THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## signal: spectra, peaks and waveforms

In `signal::spectral`, `peaks`, `waveforms` and `lombscargle` follow `scipy/signal` (`_peak_finding.py`,
`_peak_finding_utils.pyx`, `_wavelets.py`, `_waveforms.py`, `_max_len_seq.py` by Eric Larson, `_spectral_py.py`), under
SciPy's license above. `czt` follows `scipy/signal/_czt.py` by Paul Kienzle and Nadav Horesh, which is in the public
domain.

`stft` and `welch` in `signal::spectral`, and the classes and functions of `python/sciers/signal/_spectral.py` over
them, follow `scipy/signal/_short_time_fft.py` and `_spectral_py.py`, under SciPy's license above.

## linalg: structured matrices

`linalg::structured` follows `scipy/linalg` under SciPy's license above: the special matrices follow
`_special_matrices.py`, `matmul_toeplitz` and `solve_circulant` follow `_basic.py`, `count_sketch` follows `_sketches.py`,
and the Levinson recursion of `solve_toeplitz` follows `_solve_toeplitz.pyx`, which was adapted from `toeplitz.f90` by
Alan Miller, released into the public domain.

The factorizations, the eigenproblems of banded and tridiagonal matrices, the updates of QR factorizations and `matrix_balance` are
written from the books and papers that their modules name, not from LAPACK's or SciPy's code.

## linalg: BLAS, LAPACK and interpolative decompositions

`linalg::blas` has the functions, arguments and semantics of the reference BLAS. `rotg`, `rotmg` and `rotm` follow its
`drotg.f90` and `zrotg.f90` (by Edward Anderson, Lockheed Martin), `drotmg.f` and `drotm.f`, from version 3.12.1 of LAPACK,
with the notice below; the others are written from the definitions. The signatures, defaults and checks of
`python/sciers/linalg/_blas_families.py`, `_f2py.py` and `blas.py` follow `scipy/linalg/fblas*.pyf.src` and `blas.py`, under
SciPy's license above.

`linalg::interpolative` follows `scipy/linalg/_decomp_interpolative.pyx` (Copyright (C) 2024 SciPy developers, under the
three conditions and the disclaimer above): the pivoted QR decomposition that ends early, the random transform and the
estimates of ranks and norms. That file is a rewrite of the Fortran package ID by P.-G. Martinsson, V. Rokhlin,
Y. Shkolnisky and M. Tygert, whose own code was not used. `python/sciers/linalg/interpolative.py` follows
`scipy/linalg/interpolative.py`, Copyright (C) 2013 Kenneth L. Ho, under the same three conditions and disclaimer.

`linalg::lapack` gives the results of LAPACK 3.12, so its parts follow the algorithms of these files of the reference (`d*.f`,
and `z*.f` where complex numbers need something else) in storage, pivots, scaling and `info`, with the notice below. In
`lu.rs`: `getrf`, `gecon`, `gerfs`, `gesvx`, `geequ`, `geequb`, `laqge`, `getc2`, `gesc2`, `gbtf2`, `gbtrs`, `gbcon`, `gtsv`,
`gttrf`, `gtts2`, `gtcon`, `gtrfs`, `gtsvx` and `trcon`. In `chol.rs`: `potrf2`, `poequ`, `laqsy`, `posvx`, `pstf2`, `pbtf2`,
`pttrf`, `ptcon`, `ptrfs` and `ptsvx`. In `sym.rs`: `sytf2`, `hetf2`, `sycon`, `sysvx`, `sytri`, `syconv`, `syequb`, `sytd2` and
`latrd`. In `qr.rs`: `larfgp`, `laqp2`, `gerq2`, `ungr2`, `larz`, `latrz`, `geqrt2`, `tpqrt2`, `tprfb`, `gels`, `gelsy` and
`gglse`. In `mat.rs`: `lacn2`. In `schur.rs`: `gebal`, `trsen` and `tgsen`; in `linalg::schur`, `laexc`. Eigenvalues, singular values, Schur forms and
Sylvester equations come from faer and from the modules above. The signatures, defaults and checks of
`python/sciers/linalg/_lapack_families.py` and `lapack.py` follow `scipy/linalg/flapack*.pyf.src` and `lapack.py`, under
SciPy's license above.

LAPACK and the reference BLAS:

```
Copyright (c) 1992-2013 The University of Tennessee and The University
                        of Tennessee Research Foundation.  All rights
                        reserved.
Copyright (c) 2000-2013 The University of California Berkeley. All
                        rights reserved.
Copyright (c) 2006-2013 The University of Colorado Denver.  All rights
                        reserved.

$COPYRIGHT$

Additional copyrights may follow

$HEADER$

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

- Redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions and the following disclaimer listed
  in this license in the documentation and/or other materials
  provided with the distribution.

- Neither the name of the copyright holders nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

The copyright holders provide no reassurances that the source code
provided does not infringe any patent, copyright, or any other
intellectual property rights of third parties.  The copyright holders
disclaim any liability to any recipient for claims brought against
recipient by any third party for infringement of that parties
intellectual property rights.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## sparse: direct solvers

`python/sciers/sparse/linalg/_direct.py` follows `scipy/sparse/linalg/_dsolve/linsolve.py` and, for the names of
SuperLU's options and their checks, `_superluobject.c`, under SciPy's license above. The LU of
`sparse::linalg::direct` is written from the papers that its module names; SuperLU was read for its behaviour, such as
which entry is the pivot, and none of its code is here.

## sparse.linalg

`lsqr` follows `scipy/sparse/linalg/_isolve/lsqr.py`, from the code of C. C. Paige and M. A. Saunders. BSD-3-Clause (the
three conditions and the disclaimer are those above, with Stanford University and its contributors in the third):

Copyright (c) 2006, Systems Optimization Laboratory. All rights reserved.

`funm_multiply_krylov` follows `scipy/sparse/linalg/_funm_multiply_krylov.py`, from the code of Stefan Guttel and
Nicolas Guidotti. BSD-3-Clause (the three conditions and the disclaimer are those above):

Copyright (C) 2025 Nicolas Guidotti and Stefan Guttel. All rights reserved.

## sparse.linalg: eigenvalues and singular values

`python/sciers/sparse/linalg/_eigen.py` follows `scipy/sparse/linalg/_eigen/arpack/arpack.py` (the signatures, checks,
inverses of shift-invert and exceptions of `eigs` and `eigsh`), `_svds.py` (the checks of `svds`) and `lobpcg/lobpcg.py`,
and `sparse::linalg::eigen` follows `lobpcg.py` (`lobpcg`) and `_svds.py` (`svds` by the Gram matrix), under SciPy's
license above.

The restarts of `eigs`, `eigsh` and the `'propack'` solver of `svds` are written from the papers that the modules name.
The convergence test, the number of vectors that a restart keeps, the shift-invert, buckling and Cayley modes, their back
transformations and the purification of their vectors follow ARPACK as SciPy ships it
(`scipy/sparse/linalg/_eigen/arpack/arnaud`, a C translation of ARPACK); no PROPACK code is used. ARPACK is under
BSD-3-Clause (the three conditions and the disclaimer are those above, with the copyright holders in place of SciPy's
in the third):

Copyright (c) 1996-2008 Rice University. Developed by D.C. Sorensen, R.B. Lehoucq, C. Yang, and K. Maschhoff.

## optimize: assignment, linear and integer programs

`optimize::linear_sum_assignment` follows `scipy/optimize/rectangular_lsap/rectangular_lsap.cpp`, the algorithm of D. F.
Crouse (2016). BSD-3-Clause (the conditions and the disclaimer are those above, under "SciPy"). Author: PM Larsen.

`optimize::quadratic_assignment_faq` and `quadratic_assignment_2opt` follow `scipy/optimize/_qap.py`, whose scaling of a
matrix to a doubly stochastic one was adapted from <https://github.com/btaba/sinkhorn_knopp>, under SciPy's license
above. `python/sciers/optimize/_linprog.py` follows the argument checks, options and messages of `_linprog.py`,
`_linprog_util.py`, `_linprog_highs.py` and `_milp.py` in `scipy/optimize`, under the same license.

The simplex method, presolve and branch and bound behind `linprog` and `milp`, and `isotonic_regression`, are written
from the published methods; none of HiGHS's code was read or is here.

## optimize: trust regions

`optimize::trust_region` follows `_trustregion.py`, `_trustregion_dogleg.py`, `_trustregion_ncg.py` and
`_trustregion_exact.py` of `scipy/optimize`; the Hessians behind it follow `_differentiable_functions.py`, and
`QuasiNewtonHessian` follows `_hessian_update_strategy.py`. All under SciPy's licence above.

`optimize::trust_constr` follows `scipy/optimize/_trustregion_constr` (Antonio Horta Ribeiro and SciPy's developers), and
the handling of its constraints `_constraints.py` and `_differentiable_functions.py`, under SciPy's licence above; the
Python module `optimize/_trust_constr.py` follows the arguments, reports and messages there.

`RegionMethod::Krylov` is written from the method of N. I. M. Gould, S. Lucidi, M. Roma and Ph. L. Toint (SIAM J. Optim. 9,
1999), with the tolerances and the early stop of trlib (`scipy/optimize/_trlib`):

MIT License

Copyright (c) 2016--2017 Felix Lenders

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## optimize: methods without derivatives

`optimize::cobyla` is a port of PRIMA's COBYLA as SciPy bundles it (`subprojects/pyprima`), and
`python/sciers/optimize/_derivative_free.py` follows the handling of constraints and bounds in it and in
`scipy/optimize/_cobyla_py.py`. PRIMA is under this license:

BSD 3-Clause License

Copyright (c) 2020--2025, Zaikun ZHANG ( https://www.zhangzk.net )

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following
conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
   disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products
   derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

`optimize::cobyqa` is a port of COBYQA as SciPy bundles it (`subprojects/cobyqa`), and the Python side follows
`scipy/optimize/_cobyqa_py.py`. COBYQA is under the BSD 3-Clause License, with the conditions and the disclaimer above:

Copyright (c) 2021-2026, Tom M. Ragonneau and Zaikun Zhang

`optimize::tnc` follows J.-S. Roy's TNC 1.3 as SciPy bundles it (`scipy/optimize/tnc/tnc.c`), a C version of
S. G. Nash's TNBC, and the Python side follows `scipy/optimize/_tnc.py`. TNC is under the MIT License:

```
Copyright (c) 2002-2005, Jean-Sebastien Roy (js@jeannot.org)

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be included
in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## optimize: roots of systems, brackets and arrays

`optimize::nonlin_solve`, `Broyden` and `Krylov` follow `scipy/optimize/_nonlin.py` (Copyright (C) 2009, Pauli Virtanen,
under SciPy's licence above), and `python/sciers/optimize/_nonlin.py` follows its arguments and messages. `df_sane`
follows `_spectral.py` and the line searches for it in `_linesearch.py`; `toms748`, `newton_array` and `fixed_point` follow
`_zeros_py.py` and `_minpack_py.py` there.

## optimize: global optimizers

`optimize::differential_evolution` and `python/sciers/optimize/_global.py` follow
`scipy/optimize/_differentialevolution.py` (added by Andrew Nelson, 2014), under SciPy's licence above.
`optimize::dual_annealing` follows `_dual_annealing.py` (Copyright (c) 2018 Sylvain Gubian and Yang Xiang), under the
same licence.
`optimize::basinhopping` follows `_basinhopping.py`, `brute` and the line search `line_search_wolfe` follow
`_optimize.py` and `_linesearch.py`, and `python/sciers/optimize/_legacy.py` follows the arguments of those and of
`_lbfgsb_py.py` and `_slsqp_py.py`, all under SciPy's licence above.

`optimize::shgo` and `python/sciers/optimize/_shgo.py` follow `scipy/optimize/_shgo.py` and the complex of
`_shgo_lib/_complex.py` and `_vertex.py` (by Stefan Endres and coworkers), under SciPy's licence above.

`optimize::direct` is a port of `scipy/optimize/_direct` (`DIRect.c`, `DIRsubrout.c`, `DIRserial.c`), the C version by
Steven G. Johnson of the DIRECT 2.0.4 Fortran program of Joerg Gablonsky; its arguments and messages follow
`_direct_py.py` (SciPy's licence above). DIRECT's notice:

```
Copyright (c) 1999, 2000, 2001 North Carolina State University

This program is distributed under the MIT License (see
http://www.opensource.org/licenses/mit-license.php):

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## special

`special::stirling2` follows `scipy/special/stirling2.h` (the recurrence and Temme's approximation). `agm`, `boxcox1p` and
`pseudo_huber` follow `_agm.pxd`, `_boxcox.pxd` and `_convex_analysis.pxd` there. What the inverses of the distributions,
`powm1` and `gdtrib` answer at the edges of their domains, and the errors that `errstate` reports, follow
`scipy/special/boost_special_functions.h`, `sf_error` and xsf's `cdflib.h`. The Python functions `factorial2`,
`factorialk`, `multigammaln`, `errstate`, `geterr` and `seterr` follow those of `scipy/special`. All of these are under
SciPy's licence above; xsf is under the same terms, copyright (c) 2024 SciPy.

`special::ellipj` follows `ellpj.h` of xsf's Cephes, `j0`, `j1`, `y0`, `y1`, `i0` and `i1` in
`special/bessel_whole.rs` use the coefficients of its `j0.h`, `j1.h`, `i0.h` and `i1.h`, and `kolmogorov` switches between its two series where Cephes'
`kolmogorov.h` does:

Cephes Math Library Release 2.8: June, 2000. Copyright 1984, 1995, 2000 by Stephen L. Moshier. This software is derived
from the Cephes Math Library and is incorporated herein by permission of the author. All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

* Redistributions of source code must retain the above copyright notice, this list of conditions and the following
  disclaimer.
* Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
  disclaimer in the documentation and/or other materials provided with the distribution.
* Neither the name of the <organization> nor the names of its contributors may be used to endorse or promote products
  derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL <COPYRIGHT HOLDER> BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

The rational functions of `erf`, `erfc` and `erfcx` in `special/erf.rs` are those of FreeBSD's `s_erf.c`:

Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.

Developed at SunPro, a Sun Microsystems, Inc. business. Permission to use, copy, modify, and distribute this software is
freely granted, provided that this notice is preserved.

The Bessel and Airy functions of complex arguments, `special/amos.rs` and `amos_tables.rs`, are a translation of
`xsf/amos/amos.h`, SciPy's C++ translation of D. E. Amos's package for Bessel functions of a complex argument (TOMS
algorithm 644, issued by Sandia Laboratories, a contractor to the United States Department of Energy, which makes no
warranty and assumes no liability for it). It is under xsf's terms, BSD 3-Clause, copyright (c) 2024 SciPy. Where the
C++ is evidently mistaken, such as in writing before the start of an array, the Rust does not follow it. `special/cbessel.rs` follows `xsf/bessel.h`,
`xsf/sph_bessel.h` and `xsf/airy.h`; `special/cgamma.rs` follows `xsf/loggamma.h`, `digamma.h`, `zlog1.h` and
`scipy/special/_spence.pxd`; the complex `sici` and `shichi` follow `xsf/sici.h`; `jvp` and its fellows follow
`scipy/special/_basic.py`. The same terms cover these.

The real Fresnel integrals, `spence` of a real number, `struve`, `modstruve`, `besselpoly`, `ndtri`, `erfinv`, `erfcinv`,
`ellipk` and `ellipe` follow `fresnl.h`, `spence.h`, `struve.h`, `besselpoly.h`, `ndtri.h`, `ellpk.h` and `ellpe.h` of xsf's Cephes, under the Cephes
notice above (copyright 1984, 1987, 1989, 2000 by Stephen L. Moshier).

The integrals, zeros and Kelvin functions, and `exp1` and `expi` of complex numbers, are written from the formulas of
the NIST Digital Library of Mathematical Functions and do not follow `specfun`.

`special/faddeeva.rs` is a translation of the Faddeeva package of Steven G. Johnson (`xsf/faddeeva.h`):

Copyright (c) 2012 Massachusetts Institute of Technology

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

The polynomials as objects, the old names of the `roots_` functions, `assoc_laguerre`, the orders of `pbdv_seq` and
`pbvv_seq`, the number of coefficients of `mathieu_even_coef` and `mathieu_odd_coef`, and the argument checks of these
and of the `_cv_seq` functions follow `_orthogonal.py` and `_basic.py` of `scipy/special` (`_orthogonal.py` by Travis
Oliphant, 2000). `special/legendre.rs` follows `xsf/legendre.h` in the associated and spherical Legendre polynomials and
their values at 1 and -1; `hyp0f1` follows `_hyp0f1.pxd`; the coefficients of the asymptotic series of `wright_bessel`
are those of `xsf/wright_bessel.h` (Christian Lorentzen, under SciPy's licence). All under SciPy's and xsf's terms
above.

The other hypergeometric functions, `wrightomega`, the Legendre functions of the second kind and of fractional degree,
and the parabolic cylinder, Mathieu and spheroidal wave functions are written from the NIST Digital Library of
Mathematical Functions and do not follow `specfun`.

The coefficients of the ellipsoidal harmonics, `special/ellipsoidal.rs`, follow `scipy/special/_ellip_harm.pxd`:

Copyright (c) 2012, Jaydeep P. Bardhan
Copyright (c) 2012, Matthew G. Knepley
Copyright (c) 2014, Janani Padmanabhan
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
   disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## stats: statistics

`stats::statistics` and `python/sciers/stats/_statistics` follow `scipy/stats`: the handling of `axis`, `nan_policy`
and small samples (`_axis_nan_policy.py`), the statistics and their messages (`_stats_py.py`, `_morestats.py`,
`_quantile.py`, `_entropy.py`, `_variation.py`), `_binned_statistic.py`, `_kde.py` (by Robert Kern, copyright 2004-2005
by Enthought, Inc.) and the kernel sums of `_stats.pyx`. All are under SciPy's licence above. `_stats_py.py` also has:

Copyright 2002 Gary Strangman. All rights reserved.
Copyright 2002-2016 The SciPy Developers.

The original code from Gary Strangman was heavily adapted for use in SciPy by Travis Oliphant. The original code came
with the following disclaimer:

This software is provided "as-is". There are no expressed or implied warranties of any kind, including, but not limited
to, the warranties of merchantability and fitness for a given application. In no event shall Gary Strangman be liable
for any direct, indirect, incidental, special, exemplary or consequential damages (including, but not limited to, loss
of use, data or profits, or business interruption) however caused and on any theory of liability, whether in contract,
strict liability or tort (including negligence or otherwise) arising in any way out of the use of this software, even if
advised of the possibility of such damage.

`scipy/stats` is also followed by the engines and discrepancies of quasi-Monte Carlo (`_qmc.py`, `_qmc_cy.pyx`,
`_sobol.pyx`), the resampling methods (`_resampling.py`, `_bws_test.py`), `_fit.py`, `_survival.py`,
`_censored_data.py`, `_sensitivity_analysis.py` and multiscale graph correlation (`_mgc.py`, which SciPy took from
mgcpy, and the local correlations of `_stats.pyx`); `integrate.qmc_quad` follows `scipy/integrate/_quadrature.py`.
`python/sciers/stats/_statistics/_contingency.py` follows `contingency.py`, `_crosstab.py`, `_odds_ratio.py` and
`_relative_risk.py`; `_mstats_basic.py` and `_mstats_extras.py` follow the files of those names (original author
Pierre GF Gerard-Marchant, 2007). All are under SciPy's licence above. In `_qmc.py`, the sieve of primes was taken into SciPy with the written consent of
its author, Bruno Astrolino (P.T. Roy on StackOverflow), and the search of the neighbors of the Poisson disk sampling
with that of its author, Shamis on StackOverflow, both for use under the 3-clause BSD licence.

The direction numbers of the Sobol' sequence, `sobol_joe_kuo.bin`, are those of `new-joe-kuo-6.21201` of Stephen Joe and
Frances Kuo (https://web.maths.unsw.edu.au/~fkuo/sobol/), packed into bits:

Copyright (c) 2008, Frances Y. Kuo and Stephen Joe
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

* Redistributions of source code must retain the above copyright notice, this list of conditions and the following
  disclaimer.
* Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
  disclaimer in the documentation and/or other materials provided with the distribution.
* Neither the names of the copyright holders nor the names of the University of New South Wales and the University of
  Waikato and its contributors may be used to endorse or promote products derived from this software without specific
  prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT
SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

## stats: distributions

The classes of distributions, `python/sciers/stats/_distributions/`, follow `_distn_infrastructure.py` of
`scipy/stats` (the argument checks, broadcasting and generic methods), and `_continuous_distns.py` and
`_discrete_distns.py` (the parameters, the samplers, the ways to fit and `rv_histogram`). `stats/distributions/` follows
the latter two in the closed forms of the densities, distribution functions, moments and entropies. The three files are
by Travis Oliphant, 2002-2011, with contributions from SciPy Developers, under SciPy's licence above.

Further parts of `scipy/stats`, all under SciPy's licence:

- `stats/distributions/kstwo.rs` follows `_ksstats.py`: the methods for Kolmogorov's two-sided statistic and the
  choice among them, after R. Simard and P. L'Ecuyer (2011), with the matrix method of G. Marsaglia, W. W. Tsang and
  J. Wang (2003), Pomeranz's recursion and the series of W. Pelz and I. J. Good.
- `stats/distributions/numeric.rs` follows `_continuous_distns.py` and, for the constants of some, `_stats.pyx`.
- The samplers and the start of a fit of `levy_stable`, with J. H. McCulloch's tables, follow
  `_levy_stable/__init__.py`. Its density and distribution function are written from J. P. Nolan (1997).
  `studentized_range` is written from its definition.

The noncentral hypergeometric distributions are computed from their definitions and do not follow `biasedurn`.

The multivariate distributions and `Covariance` follow `_multivariate.py` and `_covariance.py`, `bayes_mvs` and
`mvsdist` follow `_morestats.py`, and the random tables `_rcont/` (after the algorithms AS 144 of J. M. Boyett and
AS 159 of W. M. Patefield; `_rcont.c` is by Hans Dembinski), all under SciPy's licence.

`stats/distributions/multivariate.rs` follows, for the probabilities of boxes, `_qmvnt.py` and `_qmvnt_cy.pyx` and,
for two variables, `bivariate_normal_cdf` of `xsf/stats.h`, which are adapted from the MATLAB programs of Alan Genz:

    Copyright (C) 2013, Alan Genz,  All rights reserved.
    Python implementation is copyright (C) 2022, Robert Kern,  All rights
    reserved.

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided the following conditions are met:
      1. Redistributions of source code must retain the above copyright
         notice, this list of conditions and the following disclaimer.
      2. Redistributions in binary form must reproduce the above copyright
         notice, this list of conditions and the following disclaimer in
         the documentation and/or other materials provided with the
         distribution.
      3. The contributor name(s) may not be used to endorse or promote
         products derived from this software without specific prior
         written permission.
    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
    "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
    LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
    FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
    COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
    INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
    BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
    OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
    ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR
    TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF USE
    OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

The tests of hypotheses and measures of association follow, under the same licences, `_stats_py.py`, `_morestats.py`,
`_mannwhitneyu.py`, `_wilcoxon.py`, `_stats_mstats_common.py`, `_ksstats.py` (the Kolmogorov-Smirnov distribution of
one sample, after Durbin's matrix, as Marsaglia, Tsang and Wang compute it, Pelz and Good's series and Smirnov's sum),
`_hypotests.py` (Somers' D, the tests of Cramér and von Mises, Boschloo's and Barnard's tests), `_page_trend_test.py`,
`_correlation.py`, `_binomtest.py`, `_multicomp.py`, `contingency.py` and the weighted tau of `_stats.pyx`.

Written from the mathematics, not from another program: Shapiro and Wilk's test (from the formulas and constants of
Royston, Statistics and Computing 2, 1992, and Applied Statistics 44, 1995), the binomial and hypergeometric
probabilities (Loader's saddle point expansion), the distributions of the rank statistics, the Kolmogorov-Smirnov
distribution of two samples of equal size (the reflection principle), the studentized range and Dunnett's multivariate
t, and the fits of `anderson`. The distributions of the Cramér-von Mises statistic, its limit and the term of order
`1 / n`, are written from the formulas of T. W. Anderson and D. A. Darling (Annals of Mathematical Statistics 23, 1952)
and of S. Csörgő and J. J. Faraway (Journal of the Royal Statistical Society B 58, 1996).

`elementwise.rs`, `integrate/tanhsinh.rs`, `optimize/elementwise.rs` and `differentiate.rs`, with their Python modules,
follow `_lib/_elementwise_iterative_method.py`, `integrate/_tanhsinh.py`, `optimize/_chandrupatla.py`,
`optimize/_bracket.py` and `differentiate/_differentiate.py`, under SciPy's licence. The solvers of the last three are,
as SciPy says, after T. R. Chandrupatla (1997 and 1998); tanh-sinh quadrature is after H. Takahasi and M. Mori (1974)
and D. H. Bailey's description of it.

The classes of random variables, `_distributions/_variable.py` and `_families.py`, follow
`stats/_distribution_infrastructure.py` and `stats/_new_distributions.py`, under SciPy's licence.

`stats/distributions/sampling.rs` follows the methods `DAU`, `DGT`, `PINV`, `HINV`, `TDR` and `SROU` of UNU.RAN, as
SciPy carries it in `subprojects/unuran`, under the notice below. `python/sciers/stats/sampling.py` follows
`stats/_unuran/unuran_wrapper.pyx`, and `_distributions/_sampling.py` follows `stats/_sampling.py`, under SciPy's licence.

```
Copyright (c) 2000-2022 Wolfgang Hoermann and Josef Leydold
Department of Statistics and Mathematics, WU Wien, Austria

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
   disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products
   derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## constants, fftpack and datasets

`constants/codata.tsv` has CODATA's recommended values, which the National Institute of Standards and Technology (NIST) of
the USA publishes at <https://physics.nist.gov/cuu/Constants/>. They are data in the public domain. Which constants of older
editions are there, and under which names, follows `scipy/constants/_codata.py`, from which the file was made, and the names
and units of `constants` follow `scipy/constants/_constants.py`. `fftpack` has the operators and the order of real spectra of
`scipy/fftpack` (`_pseudo_diffs.py`, `convolve.pyx`), written from their definitions. `python/sciers/datasets` has the
addresses and hashes of `scipy/datasets/_registry.py`; the data themselves are not part of sciers. All of these are under
SciPy's licence above.

## io

The formats and the options of `python/sciers/io` follow the modules of `scipy/io`, under SciPy's licence above, and none of
their data files are part of sciers:

- `_mat4.py`, `_mat5.py` and `matlab.py` follow `scipy/io/matlab` (`_mio.py`, `_miobase.py`, `_mio4.py`, `_mio5.py`,
  `_mio5_params.py`, `_mio5_utils.pyx`), by Travis Oliphant and Matthew Brett.
- `_netcdf.py` follows `_netcdf.py`, which is derived from pupynere (<https://github.com/stcorp/pupynere>).
- `wavfile.py`, `_fortran.py` and `_harwell_boeing.py` follow `wavfile.py`, `_fortran.py` and `_harwell_boeing/`.
- `arff.py` follows `arff/_arffread.py`.

`io/matrix_market.rs` and `_matrix_market.py` follow the rules and the messages of fast_matrix_market and of its Python module
in `scipy/io/_fast_matrix_market`:

```
Copyright (C) 2020-2023 Adam Lugowski

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
disclaimer in the documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

`_idl.py` follows IDLSave (`scipy/io/_idl.py`), which was written from Craig Markwardt's Unofficial Format Specification for
IDL .sav files:

```
IDLSave - a python module to read IDL 'save' files
Copyright (c) 2010 Thomas P. Robitaille

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```
