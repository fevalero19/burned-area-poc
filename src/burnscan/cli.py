"""Command-line entry point: ``burnscan benchmark | predict | figure``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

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


def _pick(items: list[Any], label: str, dates: str) -> Any:
    if not items:
        raise SystemExit(
            f"no {label} scene fully covers the area in {dates}; "
            "widen the dates or raise --max-cloud"
        )
    return items[0]


def _fetch(args: argparse.Namespace) -> None:
    from burnscan import stac
    from burnscan.groundtruth import rasterize_vector, vector_bbox
    from burnscan.real import save_fire

    bbox = tuple(args.bbox) if args.bbox else vector_bbox(args.truth, buffer_m=args.buffer)
    pre_item = _pick(stac.search(bbox, args.pre, args.max_cloud), "pre-fire", args.pre)
    post_item = _pick(stac.search(bbox, args.post, args.max_cloud), "post-fire", args.post)

    grid = stac.grid_for_bbox(bbox, stac.item_crs(post_item), args.resolution)
    print(f"grid: {grid.width} x {grid.height} px at {args.resolution:g} m, {grid.crs}")
    pre, pre_valid, pre_info = stac.read_item(pre_item, grid)
    post, post_valid, post_info = stac.read_item(post_item, grid)

    truth = rasterize_vector(args.truth, grid)
    mapped = rasterize_vector(args.aoi, grid) if args.aoi else np.ones_like(truth)
    meta = {
        "bbox": bbox,
        "resolution_m": args.resolution,
        "crs": grid.crs,
        "pre": pre_info,
        "post": post_info,
        "truth": str(args.truth),
        "aoi": str(args.aoi) if args.aoi else None,
        "burned_fraction": float(truth[mapped].mean()) if mapped.any() else 0.0,
    }
    save_fire(args.out, grid, pre, post, truth, mapped, meta)
    for label, info in (("pre ", pre_info), ("post", post_info)):
        print(
            f"{label}: {info['id']}  cloud {info['cloud_cover']}%  "
            f"clear pixels {info['valid_fraction']:.0%}"
        )
    print(f"burned in reference map: {meta['burned_fraction']:.1%} of mapped pixels -> {args.out}")


def _fetch_gee(args: argparse.Namespace) -> None:
    try:
        import ee
    except ImportError as exc:
        raise SystemExit("needs the Earth Engine API: pip install earthengine-api") from exc
    from burnscan import gee
    from burnscan.real import save_fire

    try:
        ee.Initialize(project=args.project)
    except Exception as exc:
        raise SystemExit(
            f"could not start Earth Engine ({exc}).\n"
            "Run `earthengine authenticate` once, and pass a Google Cloud project that is "
            "registered for Earth Engine with --project."
        ) from exc

    try:
        grid, pre, post, burned, mapped, meta = gee.fetch_fire(
            ee,
            tuple(args.bbox),
            args.pre,
            args.post,
            args.truth_dates,
            max_cloud=args.max_cloud,
            resolution=args.resolution,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    save_fire(args.out, grid, pre, post, burned, mapped, meta)
    print(f"grid: {grid.width} x {grid.height} px at {args.resolution:g} m, {grid.crs}")
    for label in ("pre", "post"):
        info = meta[label]
        print(
            f"{label:4}: {info['scenes_in_composite']} scenes in composite, "
            f"clear pixels {info['valid_fraction']:.0%}"
        )
    share = meta["truth"]["burned_fraction_of_mapped"]
    print(f"MODIS burned: {share:.1%} of mapped pixels -> {args.out}")


def _benchmark_real(args: argparse.Namespace) -> None:
    from burnscan.real import load_fire, tile_scene

    scene = load_fire(args.data, region=args.region)
    tiles = tile_scene(scene, tile=args.tile)
    if len(tiles) < 2:
        raise SystemExit(f"only {len(tiles)} usable tile(s); try a smaller --tile")
    train, test = split_by_scene(tiles, test_frac=args.test_frac, seed=args.seed)
    print(f"{len(tiles)} tiles of {args.tile} px: {len(train)} train, {len(test)} test")

    models = default_models(args.seed)
    df = run_benchmark(
        tiles, models=models, test_frac=args.test_frac, seed=args.seed, block=args.eval_block
    )
    if args.eval_block > 1:
        df = df.rename(columns={"pixels": f"cells_{args.eval_block}px"})
        print(f"scored on {args.eval_block} x {args.eval_block} px cells, not single pixels")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "results.csv", index=False)
    table = to_markdown(df)
    (out / "results.md").write_text(table + "\n")
    print(table)

    if args.figure:
        from burnscan.viz import plot_scene

        plot_scene(scene, models, args.figure)  # models are already fitted on the train tiles
        print(f"figure -> {args.figure}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="burnscan", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("benchmark", help="run the benchmark on synthetic scenes")
    b.add_argument("--scenes-per-region", type=int, default=10)
    b.add_argument("--size", type=int, default=128)
    b.add_argument("--test-frac", type=float, default=0.3)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", default="results/synthetic")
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
    f.add_argument("--out", default="docs/synthetic_cropland.png")
    f.set_defaults(func=_figure)

    fe = sub.add_parser("fetch", help="download a real fire: Sentinel-2 pair + reference map")
    fe.add_argument("--truth", required=True, help="burned-area polygons (shp, gpkg, geojson)")
    fe.add_argument("--aoi", help="polygon of the area the reference map covers (optional)")
    fe.add_argument("--pre", required=True, help="pre-fire date range YYYY-MM-DD/YYYY-MM-DD")
    fe.add_argument("--post", required=True, help="post-fire date range YYYY-MM-DD/YYYY-MM-DD")
    fe.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        metavar=("W", "S", "E", "N"),
        help="lon/lat box; default: around the --truth polygons",
    )
    fe.add_argument("--buffer", type=float, default=2000.0, help="metres around the polygons")
    fe.add_argument("--max-cloud", type=float, default=20.0)
    fe.add_argument("--resolution", type=float, default=20.0)
    fe.add_argument("--out", required=True, help="fire folder to create, e.g. data/valparaiso")
    fe.set_defaults(func=_fetch)

    fg = sub.add_parser(
        "fetch-gee", help="download a real fire from Google Earth Engine (S2 + MODIS burned area)"
    )
    fg.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("W", "S", "E", "N"))
    fg.add_argument("--pre", required=True, help="pre-fire date range YYYY-MM-DD/YYYY-MM-DD")
    fg.add_argument("--post", required=True, help="post-fire date range YYYY-MM-DD/YYYY-MM-DD")
    fg.add_argument(
        "--truth-dates",
        required=True,
        help="months of MODIS burned area to use, e.g. the fire month",
    )
    fg.add_argument(
        "--project", required=True, help="Google Cloud project enabled for Earth Engine"
    )
    fg.add_argument("--max-cloud", type=float, default=30.0, help="max scene cloud %% to include")
    fg.add_argument("--resolution", type=float, default=20.0)
    fg.add_argument("--out", required=True, help="fire folder to create, e.g. data/valparaiso")
    fg.set_defaults(func=_fetch_gee)

    br = sub.add_parser("benchmark-real", help="benchmark every model on a fetched fire")
    br.add_argument("--data", required=True, help="fire folder written by `burnscan fetch`")
    br.add_argument("--region", help="label for the results table (default: folder name)")
    br.add_argument("--tile", type=int, default=128)
    br.add_argument("--test-frac", type=float, default=0.3)
    br.add_argument(
        "--eval-block",
        type=int,
        default=1,
        help="score k x k px cells instead of pixels; 25 matches 500 m MODIS labels at 20 m",
    )
    br.add_argument("--seed", type=int, default=0)
    br.add_argument("--out", required=True)
    br.add_argument("--figure", help="optional PNG with every model's map")
    br.set_defaults(func=_benchmark_real)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
