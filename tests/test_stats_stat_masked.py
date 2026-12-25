"""The mask of a masked array survives the functions of every element."""

import numers as nm
from sciers import special


def test_mask_is_kept():
    x = nm.ma.array([0.0, 1.0, 2.0], mask=[0, 1, 0])
    for found in (special.erf(x), special.stdtr(nm.asarray([3.0, 4.0, 5.0]), x), special.betainc(2.0, x + 1, 0.5)):
        assert nm.ma.getmaskarray(found).tolist() == [False, True, False]
    assert special.erf(x[1]) is nm.ma.masked
    assert not nm.ma.isMaskedArray(special.erf(nm.asarray([1.0])))
