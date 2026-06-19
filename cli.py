"""market_panel CLI — entry point for python -m market_panel."""

import argparse
import logging
import sys
from pathlib import Path


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
        level=level,
    )


# ── build ──────────────────────────────────────────────────────────────────────

def cmd_build(args: argparse.Namespace) -> int:
    from .core.panel import build_panel
    from .utils.io import save_dataset

    catalogs = []
    for pattern in args.catalog:
        p = Path(pattern)
        if p.is_file():
            catalogs.append(str(p))
        else:
            import glob
            found = glob.glob(pattern)
            if not found:
                print(f"Warning: no files matched {pattern!r}", file=sys.stderr)
            catalogs.extend(found)

    if not catalogs:
        print("Error: no catalog files found.", file=sys.stderr)
        return 1

    print(f"Building panel from {len(catalogs)} catalog(s)...")

    panel = build_panel(
        catalog_paths=catalogs,
        start=args.start,
        end=args.end,
        data_dir=args.data_dir,
        no_cache=args.no_cache,
        lineage_filter=None if args.lineage == "all" else args.lineage,
        device=args.device if args.device != "auto" else None,
    )

    if panel.empty:
        print("Warning: resulting panel is empty.", file=sys.stderr)
        return 1

    n_series = panel["unique_id"].nunique()
    n_rows = len(panel)
    print(f"Panel assembled: {n_series} series, {n_rows:,} rows")
    print(f"  Date range: {panel['ds'].min().date()} → {panel['ds'].max().date()}")

    out = Path(args.out)
    fmt = out.suffix.lstrip(".") or "parquet"
    written = save_dataset(panel, out.with_suffix(""), formats=(fmt,))
    for f, path in written.items():
        print(f"Saved {f}: {path}")

    return 0


# ── info ───────────────────────────────────────────────────────────────────────

def cmd_info(args: argparse.Namespace) -> int:
    from .core.device import device_info

    info = device_info()
    print("\n── Device ──────────────────────────────────────────────")
    for k, v in info.items():
        print(f"  {k:20s}: {v}")

    try:
        import torch
        print(f"  {'torch version':20s}: {torch.__version__}")
    except ImportError:
        print("  torch not installed — GPU acceleration unavailable")

    try:
        import yfinance
        print(f"\n── Providers available ─────────────────────────────────")
        print(f"  yfinance {yfinance.__version__}    ✓  YahooProvider")
    except ImportError:
        print("\n  yfinance   ✗  (pip install yfinance)")

    try:
        import bcb
        version = getattr(bcb, "__version__", "?")
        print(f"  python-bcb {version}  ✓  BCBProvider")
    except ImportError:
        print("  python-bcb ✗  (pip install python-bcb)")

    print(f"\n  LocalFileProvider  ✓  (always available)")
    return 0


# ── validate ───────────────────────────────────────────────────────────────────

def cmd_validate(args: argparse.Namespace) -> int:
    import glob
    from .core.registry import load_catalogs

    catalog_files = []
    for pattern in args.catalog:
        p = Path(pattern)
        if p.is_file():
            catalog_files.append(str(p))
        else:
            found = glob.glob(pattern)
            catalog_files.extend(found)

    if not catalog_files:
        print("Error: no catalog files found.", file=sys.stderr)
        return 1

    errors = []
    try:
        specs = load_catalogs(catalog_files)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    # Validate custom series file paths
    data_dir = Path(args.data_dir)
    for spec in specs:
        if spec.lineage == "custom":
            path = Path(spec.identifier)
            if not path.is_absolute():
                path = data_dir.parent / path
            if not path.exists():
                errors.append(f"  MISSING FILE  {spec.unique_id}: {spec.identifier}")

    if errors:
        print(f"\nValidation FAILED — {len(errors)} issue(s):")
        for e in errors:
            print(e)
        return 1

    # Summary
    from collections import Counter
    lineage = Counter(s.lineage for s in specs)
    provider = Counter(s.provider for s in specs)
    freq = Counter(s.frequency for s in specs)

    print(f"\n── Catalog Validation ──────────────────────────────────")
    print(f"  Total series      : {len(specs)}")
    print(f"  Lineage           : {dict(lineage)}")
    print(f"  Provider          : {dict(provider)}")
    print(f"  Frequency         : {dict(freq)}")
    print(f"\nAll {len(catalog_files)} catalog(s) valid. ✓")
    return 0


# ── list-series ────────────────────────────────────────────────────────────────

def cmd_list_series(args: argparse.Namespace) -> int:
    import glob
    from .core.registry import load_catalogs

    catalog_files = []
    for pattern in args.catalog:
        p = Path(pattern)
        if p.is_file():
            catalog_files.append(str(p))
        else:
            found = glob.glob(pattern)
            catalog_files.extend(found)

    specs = load_catalogs(catalog_files)

    if args.lineage and args.lineage != "all":
        specs = [s for s in specs if s.lineage == args.lineage]

    if args.provider:
        specs = [s for s in specs if s.provider == args.provider]

    col_w = [24, 12, 20, 8, 6, 8, 8]
    header = (
        f"{'unique_id':<{col_w[0]}}  "
        f"{'provider':<{col_w[1]}}  "
        f"{'identifier':<{col_w[2]}}  "
        f"{'asset_class':<{col_w[3]}}  "
        f"{'freq':<{col_w[4]}}  "
        f"{'region':<{col_w[5]}}  "
        f"{'lineage':<{col_w[6]}}"
    )
    sep = "─" * len(header)
    print(f"\n{sep}")
    print(header)
    print(sep)
    for s in sorted(specs, key=lambda x: (x.lineage, x.asset_class, x.unique_id)):
        print(
            f"{s.unique_id:<{col_w[0]}}  "
            f"{s.provider:<{col_w[1]}}  "
            f"{s.identifier:<{col_w[2]}}  "
            f"{s.asset_class:<{col_w[3]}}  "
            f"{s.frequency:<{col_w[4]}}  "
            f"{s.region:<{col_w[5]}}  "
            f"{s.lineage:<{col_w[6]}}"
        )
    print(sep)
    print(f"Total: {len(specs)} series")
    return 0


# ── CLI parser ─────────────────────────────────────────────────────────────────

def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m market_panel",
        description="market_panel — unified macroeconomic and financial data panel builder",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")

    sub = parser.add_subparsers(dest="command", required=True)

    # build
    build = sub.add_parser("build", help="Fetch data and build the panel")
    build.add_argument(
        "--catalog", nargs="+", required=True,
        metavar="PATH",
        help="YAML catalog file(s) or glob patterns",
    )
    build.add_argument("--start", required=True, metavar="DATE", help="Start date (ISO 8601)")
    build.add_argument("--end", required=True, metavar="DATE", help="End date (ISO 8601)")
    build.add_argument("--out", default="panel.parquet", metavar="FILE", help="Output file path")
    build.add_argument("--data-dir", default="data", metavar="DIR", help="Data directory (cache/ and custom/)")
    build.add_argument("--device", choices=["cpu", "cuda", "mps", "auto"], default="auto")
    build.add_argument("--no-cache", action="store_true", help="Ignore disk cache and re-fetch")
    build.add_argument(
        "--lineage", choices=["pipeline", "custom", "all"], default="all",
        help="Filter by data lineage",
    )

    # info
    sub.add_parser("info", help="Show device and provider availability")

    # validate
    validate = sub.add_parser("validate", help="Validate catalog files")
    validate.add_argument("--catalog", nargs="+", required=True, metavar="PATH")
    validate.add_argument("--data-dir", default="data", metavar="DIR")

    # list-series
    ls = sub.add_parser("list-series", help="List series from catalog(s)")
    ls.add_argument("--catalog", nargs="+", required=True, metavar="PATH")
    ls.add_argument("--lineage", choices=["pipeline", "custom", "all"], default="all")
    ls.add_argument("--provider", metavar="NAME", help="Filter by provider")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _make_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    commands = {
        "build": cmd_build,
        "info": cmd_info,
        "validate": cmd_validate,
        "list-series": cmd_list_series,
    }
    return commands[args.command](args)
