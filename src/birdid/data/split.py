"""Reference / validation / test split of recordings, grouped by recordist across all species.

Unit: whole recordings, so windows of one recording are never on two sides. Group: every
recording of a recordist goes to the same side (stricter than grouping within a species; it
also keeps the duplicate pair XC721682/XC721683 together). Stratified by species towards
fractions of 30/10/10 out of 50 per species.

Greedy and deterministic: recordists are shuffled with the seed, then placed largest first,
each on the side where it least increases the squared deviation of the per-species counts
from their targets. The split is made once (scripts/make_split.py) and reused.
"""

import dataclasses
import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from birdid import config

SIDES = ("reference", "val", "test")
DEFAULT_FRACTIONS = {"reference": 0.6, "val": 0.2, "test": 0.2}  # 30/10/10 of 50
METHOD = "greedy recordist grouping, largest first, min squared deviation from per-species targets"
DEFAULT_PATH = config.SPLITS_DIR / "split.json"


@dataclasses.dataclass
class Split:
    assignment: dict[int, str]  # xeno-canto id -> side
    seed: int
    fractions: dict[str, float]
    excluded: list[int] = dataclasses.field(default_factory=list)  # recordings that cannot be used (no windows)
    method: str = METHOD
    created: str = ""

    def ids(self, side: str) -> list[int]:
        if side not in SIDES:
            raise ValueError(f"unknown side {side!r}, expected one of {SIDES}")
        return sorted(i for i, s in self.assignment.items() if s == side)

    def side_of(self, xc_id: int) -> str:
        return self.assignment[int(xc_id)]

    def counts(self, metadata: pd.DataFrame) -> pd.DataFrame:
        """Recordings per species (rows) and side (columns)."""
        sides = pd.Series(self.assignment, name="side")
        table = pd.crosstab(metadata.loc[sides.index, "species"], sides)
        return table.reindex(columns=list(SIDES), fill_value=0)

    def targets(self, metadata: pd.DataFrame) -> pd.DataFrame:
        per_species = pd.Series(self.assignment).index.map(metadata["species"]).value_counts().sort_index()
        return pd.DataFrame({side: per_species * f for side, f in self.fractions.items()})

    def save(self, path: Path = DEFAULT_PATH, metadata: pd.DataFrame | None = None, force: bool = False) -> None:
        if path.exists() and not force:
            raise FileExistsError(f"{path} exists; changing the split invalidates earlier results (use force)")
        data = {"seed": self.seed, "method": self.method, "created": self.created, "fractions": self.fractions,
                "excluded": self.excluded,
                "sizes": {side: len(self.ids(side)) for side in SIDES}}
        if metadata is not None:
            data["counts_per_species"] = self.counts(metadata).to_dict(orient="index")
        data["assignment"] = {str(k): v for k, v in sorted(self.assignment.items())}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "Split":
        data = json.loads(path.read_text())
        return cls(assignment={int(k): v for k, v in data["assignment"].items()}, seed=data["seed"],
                   fractions=data["fractions"], excluded=data["excluded"], method=data["method"],
                   created=data["created"])


def make_split(rec_ids, metadata: pd.DataFrame, seed: int = config.SEED,
               fractions: dict[str, float] | None = None, excluded=()) -> Split:
    """Split the recordings `rec_ids` (those with windows) by recordist; see the module docstring."""
    fractions = dict(fractions or DEFAULT_FRACTIONS)
    if set(fractions) != set(SIDES) or not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError(f"fractions must cover {SIDES} and sum to 1")
    md = metadata.loc[sorted(int(i) for i in rec_ids), ["species", "recordist"]]
    species = sorted(md["species"].unique())
    sp_index = {s: i for i, s in enumerate(species)}
    per_species = md["species"].value_counts().reindex(species).to_numpy()
    target = np.stack([per_species * fractions[side] for side in SIDES])  # [sides, species]
    current = np.zeros_like(target)

    recordists = sorted(md["recordist"].unique())
    np.random.default_rng(seed).shuffle(recordists)
    groups = {r: md.index[md["recordist"] == r].tolist() for r in recordists}
    recordists.sort(key=lambda r: -len(groups[r]))  # stable: shuffled order among equal sizes

    assignment = {}
    for r in recordists:
        add = np.zeros(len(species))
        for xc_id in groups[r]:
            add[sp_index[md.at[xc_id, "species"]]] += 1
        # Increase in squared deviation if the group goes to each side: sum c * (2 (n - t) + c).
        cost = (add * (2 * (current - target) + add)).sum(axis=1)
        side = int(np.argmin(cost))
        current[side] += add
        for xc_id in groups[r]:
            assignment[int(xc_id)] = SIDES[side]
    return Split(assignment=assignment, seed=seed, fractions=fractions,
                 excluded=sorted(int(i) for i in excluded),
                 created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
