from typing import Any

__all__ = [
    "ConstantInputWarning", "DegenerateDataWarning", "NearConstantInputWarning",
]

class DegenerateDataWarning(RuntimeWarning): ...

class ConstantInputWarning(DegenerateDataWarning): ...

class NearConstantInputWarning(DegenerateDataWarning): ...

def code(alternative: str) -> Any: ...

def rebuild(name: Any, values: Any) -> Any: ...

def bunch(name: Any, fields: Any, extra: Any = ...) -> Any: ...

class SignificanceResult(tuple):
    statistic: Any
    pvalue: Any

class ConfidenceInterval(tuple):
    low: Any
    high: Any

def significance(statistic: Any, pvalue: Any) -> Any: ...

def renamed_method(function: Any, method: Any, renamed: Any) -> Any: ...

def samples_of(values: Any) -> Any: ...
