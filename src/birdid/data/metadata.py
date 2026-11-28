"""The recording table: xeno-canto metadata.csv, indexed by xeno-canto id.

Embedding files store only ids; everything else is joined from here, never stored twice.
"""

import re
from pathlib import Path

import pandas as pd

from birdid import config


def load_metadata(path: Path = config.XC_METADATA) -> pd.DataFrame:
    """Read metadata.csv into a DataFrame indexed by integer xeno-canto id.

    All original columns are kept as strings (empty for missing), plus derived ones:
    ``species`` ("Genus species", the label), ``recordist`` and ``licence``.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["id"] = df["id"].astype(int)
    if not df["id"].is_unique:
        raise ValueError(f"duplicate xeno-canto ids in {path}")
    df = df.set_index("id").sort_index()
    df["species"] = df["gen"] + " " + df["sp"]
    df["recordist"] = df["rec"]
    df["licence"] = df["lic"].map(licence_name)
    return df


def species_list(metadata: pd.DataFrame) -> list[str]:
    """The species labels in a fixed (alphabetical) order."""
    return sorted(metadata["species"].unique())


def licence_name(url: str) -> str:
    """'https://creativecommons.org/licenses/by-nc-sa/4.0/' -> 'CC BY-NC-SA 4.0'."""
    if m := re.search(r"/licenses/([a-z-]+)/([\d.]+)", url):
        return f"CC {m[1].upper()} {m[2]}"
    if m := re.search(r"/publicdomain/zero/([\d.]+)", url):
        return f"CC0 {m[1]}"
    return url


def attribution(metadata: pd.DataFrame, xc_id: int) -> str:
    """One-line credit, e.g. 'XC924149, Grzegorz Lorek, CC BY-NC-SA 4.0, https://xeno-canto.org/924149'."""
    row = metadata.loc[xc_id]
    return f"XC{xc_id}, {row['recordist']}, {row['licence']}, {row['url']}"


def audio_path(metadata: pd.DataFrame, xc_id: int, audio_dir: Path = config.XC_AUDIO_DIR) -> Path:
    return audio_dir / metadata.loc[xc_id, "file_name"]
