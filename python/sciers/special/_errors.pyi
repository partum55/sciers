import contextlib
from typing import Literal, TypedDict

__all__ = ["SpecialFunctionError", "SpecialFunctionWarning", "errstate", "geterr", "seterr"]

type _Action = Literal["ignore", "warn", "raise"]

class _Actions(TypedDict):
    singular: _Action
    underflow: _Action
    overflow: _Action
    slow: _Action
    loss: _Action
    no_result: _Action
    domain: _Action
    arg: _Action
    other: _Action
    memory: _Action

class SpecialFunctionWarning(Warning): ...
class SpecialFunctionError(Exception): ...

def geterr() -> _Actions: ...
def seterr(**kwargs: _Action) -> _Actions: ...
def errstate(**kwargs: _Action) -> contextlib._GeneratorContextManager[None]: ...
