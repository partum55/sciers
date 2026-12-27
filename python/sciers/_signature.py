"""``inspect.signature`` of functions of the user, whose annotations need not have a value."""

import inspect
import sys

__all__ = ["signature"]

if sys.version_info >= (3, 14):
    import annotationlib

    def signature(f):
        """The signature, with names that are not defined, such as those under ``TYPE_CHECKING``, left as they are."""
        return inspect.signature(f, annotation_format=annotationlib.Format.FORWARDREF)
else:
    signature = inspect.signature
