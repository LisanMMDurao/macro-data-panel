from dataclasses import dataclass, field


@dataclass(frozen=True)
class SeriesSpec:
    """Immutable descriptor for a single data series."""

    unique_id: str
    provider: str           # "bcb_sgs" | "yahoo" | "local_file"
    identifier: str         # BCB code / Yahoo ticker / file path
    asset_class: str
    region: str
    frequency: str          # pandas offset string: "B", "W", "ME", "QE", "YE"
    lineage: str = "pipeline"   # "pipeline" | "custom"
    description: str = ""
    transform: str | None = None    # e.g. "log_returns", "yoy", "simple_returns"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.lineage not in ("pipeline", "custom"):
            raise ValueError(f"lineage must be 'pipeline' or 'custom', got: {self.lineage!r}")
        if not self.unique_id:
            raise ValueError("unique_id must not be empty")
        if not self.provider:
            raise ValueError("provider must not be empty")
        if not self.identifier:
            raise ValueError("identifier must not be empty")
