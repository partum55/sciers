"""``scipy.io``: files of other programs."""

from . import matlab
from ._matrix_market import mminfo, mmread, mmwrite
from .matlab import loadmat, savemat, whosmat

__all__ = ["loadmat", "matlab", "mminfo", "mmread", "mmwrite", "savemat", "whosmat"]
