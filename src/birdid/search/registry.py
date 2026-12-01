"""All available indexes by name, with their parameters: defaults, valid values and help texts.

The registry is the single place that says which parameters an index takes. `make_index` rejects
unknown parameter names and invalid values (wrong type, outside the range) with a message that
lists what is allowed, and `describe_indexes()` prints the whole table (the scripts show it in
--help). The ranges are both the validity check and the bounds for GUI sliders and sweeps.

Defaults are provisional (Phase 4, 2026-12-01): the cheapest setting with recall@200 >= 0.95
against exact search on the validation windows (HNSW M=16, ef_search=200: 0.989; IVF nprobe=32
of 94 cells: 0.977). They are frozen in Phase 8.

Adding an index (e.g. a hand-written LAESA in Phase 7) is one entry here; the contract tests,
the evaluation scripts and the GUI selector pick it up from INDEXES.
"""

import dataclasses

from birdid.search.base import Index
from birdid.search.faiss_indexes import FaissFlat, FaissHNSW, FaissIVF
from birdid.search.sequential import SequentialScan


@dataclasses.dataclass(frozen=True)
class ParamSpec:
    """An integer parameter. None is a valid value only if it is the default (meaning "automatic")."""

    default: int | None
    low: int | None = None  # valid range (inclusive), also the slider/sweep range ...
    high: int | None = None
    choices: tuple | None = None  # ... or a fixed set of valid values
    help: str = ""

    def allowed(self) -> str:
        """Human-readable valid values, e.g. 'int in 1..1000 or None'."""
        if self.choices is not None:
            text = "one of " + ", ".join(map(str, self.choices))
        elif self.low is not None or self.high is not None:
            text = f"int in {'' if self.low is None else self.low}..{'' if self.high is None else self.high}"
        else:
            text = "int"
        return text + (" or None" if self.default is None else "")

    def check(self, value) -> str | None:
        """None if the value is valid, otherwise the reason it is not."""
        if value is None:
            return None if self.default is None else "None is not allowed"
        if isinstance(value, bool) or not isinstance(value, int):
            return f"expected an integer, got {type(value).__name__} {value!r}"
        if self.choices is not None and value not in self.choices:
            return f"{value} is not {self.allowed()}"
        if (self.low is not None and value < self.low) or (self.high is not None and value > self.high):
            return f"{value} is outside {self.allowed()}"
        return None


@dataclasses.dataclass(frozen=True)
class IndexSpec:
    cls: type[Index]
    description: str
    params: dict[str, ParamSpec] = dataclasses.field(default_factory=dict)

    def defaults(self) -> dict:
        return {name: p.default for name, p in self.params.items()}


INDEXES: dict[str, IndexSpec] = {
    "sequential": IndexSpec(SequentialScan, "Sequential scan: exact, compares the query with every vector"),
    "faiss_flat": IndexSpec(FaissFlat, "FAISS IndexFlatL2: exact brute force (checks the wrapper)"),
    "faiss_hnsw": IndexSpec(FaissHNSW, "FAISS HNSW graph: approximate, greedy search in a layered neighbour graph", {
        "M": ParamSpec(16, 4, 64, help="neighbours per node (2M on the bottom layer); needs a rebuild"),
        "ef_construction": ParamSpec(200, 10, 1000, help="candidate list size while building; needs a rebuild"),
        "ef_search": ParamSpec(200, 1, 1000, help="candidate list size while searching; cost depends only on it,"
                                                  " keep it >= k for good recall@k"),
    }),
    "faiss_ivf": IndexSpec(FaissIVF, "FAISS IVF: approximate, scans the nprobe k-means cells nearest to the query", {
        "nlist": ParamSpec(None, 1, 1000, help="number of k-means cells; None = round(sqrt(N)); needs a rebuild"),
        "nprobe": ParamSpec(32, 1, 1000, help="cells scanned per query (clamped to nlist)"),
    }),
}


def list_indexes() -> list[str]:
    return list(INDEXES)


def check_params(name: str, params: dict) -> None:
    """Raise ValueError if `name` is not a registered index or `params` are not all valid for it.

    The message lists the valid indexes or parameters, so callers can show it to the user as is.
    """
    if name not in INDEXES:
        raise ValueError(f"unknown index {name!r}; available: {', '.join(list_indexes())}")
    spec = INDEXES[name]
    if unknown := sorted(set(params) - set(spec.params)):
        raise ValueError(f"{name} has no parameter(s) {', '.join(unknown)}; " + _params_text(name))
    problems = [f"{key}: {reason}" for key, value in params.items() if (reason := spec.params[key].check(value))]
    if problems:
        raise ValueError(f"invalid {name} parameter(s): {'; '.join(problems)}. " + _params_text(name))


def make_index(name: str, **overrides) -> Index:
    """A new (unbuilt) index with the registry defaults, overridden by keyword arguments.

    Raises ValueError for an unknown index, an unknown parameter or an invalid value (see check_params).
    """
    check_params(name, overrides)
    spec = INDEXES[name]
    return spec.cls(**{**spec.defaults(), **overrides})


def _params_text(name: str) -> str:
    params = INDEXES[name].params
    if not params:
        return f"{name} takes no parameters"
    return f"{name} takes: " + ", ".join(f"{key} ({p.allowed()}, default {p.default})" for key, p in params.items())


def describe_indexes() -> str:
    """A table of all indexes and their parameters, for --help texts and error messages."""
    lines = []
    for name, spec in INDEXES.items():
        lines.append(f"  {name}: {spec.description}")
        if not spec.params:
            lines.append("      (no parameters)")
        for key, p in spec.params.items():
            lines.append(f"      {key}={p.default}  ({p.allowed()}) {p.help}")
    return "\n".join(lines)
