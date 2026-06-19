"""Catalog registry — loads YAML catalogs and validates unique_id uniqueness."""

import logging
from pathlib import Path

import yaml

from .spec import SeriesSpec

log = logging.getLogger(__name__)


def load_catalog(path: str | Path) -> list[SeriesSpec]:
    """Load a single YAML catalog file and return a list of SeriesSpec objects."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Catalog not found: {path}")

    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict) or "series" not in data:
        raise ValueError(f"Catalog {path} must have a top-level 'series' key")

    specs = []
    for i, entry in enumerate(data["series"]):
        try:
            spec = SeriesSpec(**entry)
            specs.append(spec)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Catalog {path} entry #{i}: {exc}") from exc

    log.debug("Loaded %d series from %s", len(specs), path)
    return specs


def load_catalogs(paths: list[str | Path]) -> list[SeriesSpec]:
    """Load multiple YAML catalogs and validate globally unique unique_id values."""
    all_specs: list[SeriesSpec] = []
    seen: dict[str, str] = {}  # unique_id -> source path

    for path in paths:
        specs = load_catalog(path)
        for spec in specs:
            if spec.unique_id in seen:
                raise ValueError(
                    f"Duplicate unique_id {spec.unique_id!r}: "
                    f"already defined in {seen[spec.unique_id]}, "
                    f"also found in {path}"
                )
            seen[spec.unique_id] = str(path)
        all_specs.extend(specs)

    log.info("Registry loaded: %d series across %d catalogs", len(all_specs), len(paths))
    return all_specs


class Registry:
    """Parsed catalog registry with lookup by unique_id, provider, or lineage."""

    def __init__(self, specs: list[SeriesSpec]):
        self._specs = specs
        self._by_id: dict[str, SeriesSpec] = {s.unique_id: s for s in specs}

    @classmethod
    def from_paths(cls, paths: list[str | Path]) -> "Registry":
        return cls(load_catalogs(paths))

    def __len__(self) -> int:
        return len(self._specs)

    def __iter__(self):
        return iter(self._specs)

    def get(self, unique_id: str) -> SeriesSpec | None:
        return self._by_id.get(unique_id)

    def filter_lineage(self, lineage: str) -> list[SeriesSpec]:
        return [s for s in self._specs if s.lineage == lineage]

    def filter_provider(self, provider: str) -> list[SeriesSpec]:
        return [s for s in self._specs if s.provider == provider]

    def summary(self) -> dict:
        from collections import Counter
        lineage_counts = Counter(s.lineage for s in self._specs)
        provider_counts = Counter(s.provider for s in self._specs)
        return {
            "total": len(self._specs),
            "by_lineage": dict(lineage_counts),
            "by_provider": dict(provider_counts),
        }
