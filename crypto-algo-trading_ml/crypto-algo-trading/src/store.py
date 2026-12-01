"""Tiny storage layer: Parquet when pyarrow/fastparquet is installed, pickle otherwise."""
from pathlib import Path

import pandas as pd

try:
    import pyarrow  # noqa: F401
    HAS_PARQUET = True
except ImportError:  # pragma: no cover
    try:
        import fastparquet  # noqa: F401
        HAS_PARQUET = True
    except ImportError:
        HAS_PARQUET = False

EXT = ".parquet" if HAS_PARQUET else ".pkl"


def path(base: Path, name: str) -> Path:
    return Path(base) / f"{name}{EXT}"


def write(df: pd.DataFrame, p: Path) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    if HAS_PARQUET:
        df.to_parquet(tmp, index=False)
    else:
        df.to_pickle(tmp)
    tmp.replace(p)  # atomic: a crashed cron run never leaves a half-written file


def read(p: Path) -> pd.DataFrame | None:
    p = Path(p)
    if not p.exists():
        return None
    return pd.read_parquet(p) if HAS_PARQUET else pd.read_pickle(p)
