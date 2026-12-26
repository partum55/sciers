from typing import Any

__all__ = [
    "association", "crosstab", "expected_freq", "margins", "odds_ratio", "relative_risk",
]

class CrosstabResult(tuple):
    elements: Any
    count: Any

def margins(a: Any) -> Any: ...

def expected_freq(observed: Any) -> Any: ...

def crosstab(*args: Any, levels: Any = ..., sparse: Any = ...) -> Any: ...

def association(observed: Any, method: Any = ..., correction: Any = ..., lambda_: Any = ...) -> Any: ...

class OddsRatioResult:
    statistic: Any
    def __init__(self, _table: Any, _kind: Any, statistic: Any) -> None: ...
    def confidence_interval(self, confidence_level: Any = ..., alternative: str = ...) -> Any: ...

def odds_ratio(table: Any, *, kind: Any = ...) -> Any: ...

class RelativeRiskResult:
    relative_risk: Any
    exposed_cases: Any
    exposed_total: Any
    control_cases: Any
    control_total: Any
    def __init__(self, relative_risk: Any, exposed_cases: Any, exposed_total: Any, control_cases: Any, control_total:
        Any) -> None: ...
    def confidence_interval(self, confidence_level: Any = ...) -> Any: ...

def relative_risk(exposed_cases: Any, exposed_total: Any, control_cases: Any, control_total: Any) -> Any: ...
