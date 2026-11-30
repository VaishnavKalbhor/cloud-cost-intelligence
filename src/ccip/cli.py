"""Command line entry point: `ccip generate | pipeline | train | all | focus`."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from ccip import config


def cmd_generate(args: argparse.Namespace) -> None:
    from ccip.data.synthetic import generate

    ds = generate(start=args.start, end=args.end, seed=args.seed, scenario=args.scenario)
    paths = ds.write_csv(Path(args.out), Path(args.labels))
    print(f"Generated scenario {args.scenario}: {len(ds.billing):,} billing rows, {len(ds.resources)} resources, "
          f"{len(ds.events)} ground-truth events (written separately to {args.labels}) -> {args.out}")  # fmt: skip
    for k, p in paths.items():
        print(f"  {k:15s} {p}")


def cmd_pipeline(args: argparse.Namespace) -> None:
    if args.engine == "spark":
        from ccip.pipeline import spark_pipeline as engine
    else:
        from ccip.pipeline import pandas_pipeline as engine
    dq = engine.run(Path(args.raw), Path(args.out))
    meta = Path(args.raw) / config.RAW_METADATA
    source = (
        json.loads(meta.read_text())
        if meta.exists()
        else {"source": "unknown", "description": str(args.raw)}
    )
    (Path(args.out) / "run_metadata.json").write_text(json.dumps({**source, "engine": args.engine, "raw_dir": str(args.raw),
                                                                  "data_quality": dq}, indent=2, default=str))  # fmt: skip
    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "data_quality.json").write_text(json.dumps({"engine": args.engine, **dq}, indent=2))
    print(f"Pipeline ({args.engine}) finished. Data quality report:")
    print(json.dumps(dq, indent=2))


def cmd_train(args: argparse.Namespace) -> None:
    from ccip.train import run_training

    summary = run_training(
        Path(args.processed), Path(args.reports), Path(args.labels), quick=args.quick
    )
    print(
        json.dumps(
            {k: summary[k] for k in ("selected_model_per_horizon", "runtime_seconds")}, indent=2
        )
    )
    print(f"Full results: {Path(args.reports) / 'results.md'}")


def cmd_all(args: argparse.Namespace) -> None:
    cmd_generate(args)
    args.raw = args.out
    args.out = str(config.PROCESSED_DIR)
    cmd_pipeline(args)
    args.processed = args.out
    cmd_train(args)


def cmd_focus(args: argparse.Namespace) -> None:
    from ccip.ingestion.focus import convert_focus_file

    res = convert_focus_file(Path(args.input), Path(args.out), nrows=args.nrows)
    print(json.dumps(res, indent=2, default=str))


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.WARNING)
    p = argparse.ArgumentParser(
        prog="ccip", description="Cloud Cost Intelligence & Forecasting Platform"
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_gen_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--start", default="2024-12-01")
        sp.add_argument("--end", default="2026-11-30")
        sp.add_argument("--seed", type=int, default=config.SETTINGS.random_seed)
        sp.add_argument("--out", default=str(config.RAW_DIR))
        sp.add_argument(
            "--labels",
            default=str(config.LABELS_DIR),
            help="ground-truth events (kept apart from inputs)",
        )
        sp.add_argument("--scenario", default="reference",
                        choices=["reference", "A_stable", "B_variable", "C_structural", "D_anomalies"])  # fmt: skip

    g = sub.add_parser("generate", help="generate synthetic FOCUS-style data")
    add_gen_args(g)
    g.set_defaults(func=cmd_generate)

    pl = sub.add_parser("pipeline", help="run Bronze -> Silver -> Gold")
    pl.add_argument("--engine", choices=["pandas", "spark"], default="pandas")
    pl.add_argument("--raw", default=str(config.RAW_DIR))
    pl.add_argument("--out", default=str(config.PROCESSED_DIR))
    pl.add_argument("--reports", default=str(config.REPORTS_DIR))
    pl.set_defaults(func=cmd_pipeline)

    t = sub.add_parser("train", help="tune, backtest, forecast, detect anomalies, budget outlook")
    t.add_argument("--processed", default=str(config.PROCESSED_DIR))
    t.add_argument("--reports", default=str(config.REPORTS_DIR))
    t.add_argument(
        "--labels", default=str(config.LABELS_DIR), help="ground-truth events.csv (synthetic only)"
    )
    t.add_argument("--quick", action="store_true", help="tiny grids / 2 folds (CI smoke test)")
    t.set_defaults(func=cmd_train)

    a = sub.add_parser("all", help="generate + pipeline + train")
    add_gen_args(a)
    a.add_argument("--engine", choices=["pandas", "spark"], default="pandas")
    a.add_argument("--reports", default=str(config.REPORTS_DIR))
    a.add_argument("--quick", action="store_true")
    a.set_defaults(func=cmd_all)

    f = sub.add_parser("focus", help="convert a real FOCUS CSV export into the raw layout")
    f.add_argument("--input", required=True)
    f.add_argument("--out", default=str(config.REPO_ROOT / "data" / "raw_focus"))
    f.add_argument("--nrows", type=int, default=None, help="only read the first N rows")
    f.set_defaults(func=cmd_focus)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
