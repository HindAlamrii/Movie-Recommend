"""Download and load the public MovieLens 1M benchmark."""
from __future__ import annotations

import io
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

MOVIELENS_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
_REQUIRED_FILES = ("ratings.dat", "movies.dat")


def _find_dataset_dir(data_dir: Path) -> Path | None:
    candidates = [data_dir / "ml-1m", data_dir]
    candidates.extend(path.parent for path in data_dir.rglob("ratings.dat"))
    for candidate in candidates:
        if all((candidate / name).is_file() for name in _REQUIRED_FILES):
            return candidate
    return None


def download_movielens_1m(data_dir: str | Path = "data") -> Path:
    """Download and extract only ratings and movie metadata under ``data_dir``."""
    data_dir = Path(data_dir).expanduser()
    existing = _find_dataset_dir(data_dir)
    if existing is not None:
        return existing

    data_dir.mkdir(parents=True, exist_ok=True)
    with urlopen(MOVIELENS_1M_URL, timeout=60) as response:
        archive_bytes = response.read()

    destination = data_dir / "ml-1m"
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        for filename in _REQUIRED_FILES:
            member = f"ml-1m/{filename}"
            try:
                with archive.open(member) as source, (destination / filename).open("wb") as target:
                    shutil.copyfileobj(source, target)
            except KeyError as exc:
                raise ValueError(f"Expected {member!r} in the MovieLens archive") from exc
    return destination


def load_movielens_1m(data_dir: str | Path = "data", *, download: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ratings and movie catalog tables; demographic user data is not loaded."""
    data_dir = Path(data_dir).expanduser()
    dataset_dir = _find_dataset_dir(data_dir)
    if dataset_dir is None:
        if not download:
            raise FileNotFoundError(
                f"MovieLens 1M files were not found under {data_dir}. "
                "Download and extract ml-1m.zip, or set download=True."
            )
        dataset_dir = download_movielens_1m(data_dir)

    ratings = pd.read_csv(
        dataset_dir / "ratings.dat",
        sep=r"::",
        engine="python",
        names=["userId", "movieId", "rating", "timestamp"],
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"},
    )
    movies = pd.read_csv(
        dataset_dir / "movies.dat",
        sep=r"::",
        engine="python",
        names=["movieId", "title", "genres"],
        encoding="latin-1",
        dtype={"movieId": "int32", "title": "string", "genres": "string"},
    )
    if ratings.empty or movies.empty:
        raise ValueError("MovieLens data files are empty")
    if ratings[["userId", "movieId", "rating", "timestamp"]].isna().any().any():
        raise ValueError("Ratings file contains missing required values")
    if movies["movieId"].duplicated().any():
        raise ValueError("Movie catalog contains duplicate movieId values")
    return ratings, movies
