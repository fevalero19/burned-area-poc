"""Command-line entry point: ``burnscan benchmark | predict | figure``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from burnscan.benchmark import default_models, run_benchmark, to_markdown
from burnscan.io import read_stack, valid_mask, write_mask
from burnscan.models import DNBRThreshold
from burnscan.split import split_by_scene
from burnscan.synthetic import make_dataset


def _benchmark(args: argparse.Namespace) -> None:
    scenes = make_dataset(args.scenes_per_region, size=args.size, seed=args.seed)
    df = run_benchmark(scenes, test_frac=args.test_frac, seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "results.csv", index=False)
    table = to_markdown(df)
    (out / "results.md").write_text(table + "\n")
    print(table)


def _predict(args: argparse.Namespace) -> None:
    pre, profile = read_stack(args.pre, offset=args.offset)
    post, _ = read_stack(args.post, offset=args.offset)
    if pre.shape != post.shape:
        raise SystemExit(f"pre {pre.shape} and post {post.shape} must have the same shape")
    valid = valid_mask(pre, post)
    mask = DNBRThreshold(args.threshold).predict(pre, post) & valid
    write_mask(args.out, mask, profile, valid)
    print(f"burned pixels: {int(mask.sum())} of {int(valid.sum())} valid -> {args.out}")


def _figure(args: argparse.Namespace) -> None:
    from burnscan.viz import plot_scene

    scenes = make_dataset(args.scenes_per_region, size=args.size, seed=args.seed)
    train, test = split_by_scene(scenes, seed=args.seed)
    models = default_models(args.seed)
    for m in models:
        m.fit(train)
    scene = next(s for s in test if s.region == args.region)
    plot_scene(scene, models, args.out)
    print(f"figure -> {args.out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="burnscan", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("benchmark", help="run the benchmark on synthetic scenes")
    b.add_argument("--scenes-per-region", type=int, default=10)
    b.add_argument("--size", type=int, default=128)
    b.add_argument("--test-frac", type=float, default=0.3)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", default="results")
    b.set_defaults(func=_benchmark)

    pr = sub.add_parser("predict", help="dNBR burned mask from two Sentinel-2 GeoTIFFs")
    pr.add_argument("--pre", required=True, help="pre-fire GeoTIFF with bands B04, B08, B12")
    pr.add_argument("--post", required=True, help="post-fire GeoTIFF, same grid as --pre")
    pr.add_argument("--out", required=True, help="output mask GeoTIFF")
    pr.add_argument("--threshold", type=float, default=0.10)
    pr.add_argument(
        "--offset",
        type=float,
        default=0.0,
        help="add to integer DNs before scaling; -1000 for L2A baseline >= 04.00",
    )
    pr.set_defaults(func=_predict)

    f = sub.add_parser("figure", help="plot one test scene with every model's prediction")
    f.add_argument("--region", default="cropland")
    f.add_argument("--scenes-per-region", type=int, default=10)
    f.add_argument("--size", type=int, default=128)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out", default="docs/example.png")
    f.set_defaults(func=_figure)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
