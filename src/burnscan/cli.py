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


def _write_bootstrap(counts: Any, n: int, baseline: str, path: Path, unit: str) -> None:
    from burnscan.bootstrap import bootstrap
    from burnscan.bootstrap import to_markdown as boot_markdown

    n_tiles = counts["tile"].nunique()
    table = boot_markdown(bootstrap(counts, n=n, baseline=baseline), baseline)
    text = (
        f"Scored on {unit}. Point estimate [95 % interval] from {n} bootstrap resamples of the "
        f"{n_tiles} test tiles; ΔF1 is paired (same resamples for every model).\n\n{table}\n"
    )
    path.write_text(text)
    print(f"\nbootstrap ({n} resamples of {n_tiles} test tiles):\n{table}")


def _bootstrap_cmd(args: argparse.Namespace) -> None:
    import pandas as pd

    counts = pd.read_csv(args.counts)
    unit = args.unit
    _write_bootstrap(counts, args.n, args.baseline, Path(args.out), unit)


def _figure_real(args: argparse.Namespace) -> None:
    """Fit the named models on the train tiles and draw the full scene. Writes only the PNG."""
    from burnscan.models import DNBRThreshold, PixelRandomForest
    from burnscan.real import load_fire, tile_scene
    from burnscan.viz import plot_scene

    scene = load_fire(args.data, region=args.region)
    train, _ = split_by_scene(tile_scene(scene, tile=args.tile), seed=args.split_seed)
    models: list[Any] = []
    for name in args.models:
        if name == "dnbr_tuned":
            models.append(DNBRThreshold(tune=True))
        elif name.startswith("dnbr_"):
            models.append(DNBRThreshold(float(name.removeprefix("dnbr_"))))
        elif name == "random_forest":
            models.append(PixelRandomForest(seed=args.split_seed))
        elif name.startswith("unet_"):
            try:
                from burnscan.nn import TrainConfig, UNetBurnModel, parse_name
            except ImportError as exc:
                raise SystemExit("U-Net models need PyTorch: pip install -e '.[nn]'") from exc
            depth, base, inputs = parse_name(name)
            config = TrainConfig(epochs=args.epochs, device=args.device)
            models.append(UNetBurnModel(depth, base, inputs, seed=args.seed, config=config))
        else:
            raise SystemExit(f"unknown model {name!r}")
    for m in models:
        m.fit(train)
    plot_scene(scene, models, args.out, caption=args.caption)
    print(f"figure -> {args.out}")


def _compare_nn(args: argparse.Namespace) -> None:
    try:
        from burnscan.nn import VARIANTS, TrainConfig, UNetBurnModel, pick_device
    except ImportError as exc:
        raise SystemExit("needs PyTorch: pip install -e '.[nn]'") from exc
    import pandas as pd

    from burnscan.benchmark import aggregate_seeds, seeds_to_markdown
    from burnscan.real import load_fire, tile_scene

    scene = load_fire(args.data, region=args.region)
    tiles = tile_scene(scene, tile=args.tile)
    train, test = split_by_scene(tiles, test_frac=args.test_frac, seed=args.split_seed)
    config = TrainConfig(epochs=args.epochs, patience=args.patience, device=args.device)
    print(
        f"{len(tiles)} tiles: {len(train)} train (incl. validation), {len(test)} test; "
        f"device {pick_device(args.device)}"
    )

    variants = VARIANTS if not args.quick else VARIANTS[:2]
    runs = []
    tile_rows: list[dict[str, Any]] = []
    first_models: list[Any] = []
    for seed in args.seeds:
        models: list[Any] = [
            UNetBurnModel(depth=d, base=b, inputs=i, seed=seed, config=config)
            for d, b, i in variants
        ]
        if seed == args.seeds[0]:
            models = [*default_models(args.split_seed), *models]
        log: list[dict[str, Any]] = []
        df = run_benchmark(
            tiles,
            models=models,
            test_frac=args.test_frac,
            seed=args.split_seed,
            block=args.eval_block,
            tile_log=log,
        )
        df["seed"] = seed
        tile_rows += [{**row, "seed": seed} for row in log]
        runs.append(df)
        for m in models:
            if hasattr(m, "history"):
                print(
                    f"  seed {seed} {m.name}: {len(m.history)} epochs, "
                    f"{m.fit_seconds:.0f}s, threshold {m.threshold:.2f}"
                )
        first_models = first_models or models

    all_runs = pd.concat(runs, ignore_index=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_runs.to_csv(out / "runs.csv", index=False)
    agg = aggregate_seeds(all_runs)
    table = seeds_to_markdown(agg)
    unit = f"{args.eval_block} x {args.eval_block} px cells" if args.eval_block > 1 else "pixels"
    (out / "results.md").write_text(f"Scored on {unit}.\n\n{table}\n")
    print(table)

    counts = pd.DataFrame(tile_rows)
    counts.to_csv(out / "tile_counts.csv", index=False)
    if args.bootstrap:
        _write_bootstrap(counts, args.bootstrap, "random_forest", out / "bootstrap.md", unit)

    if args.figure:
        from burnscan.viz import plot_scene

        # Fixed threshold, random forest and the best U-Net by mean F1, all from the first seed.
        nn_rows = agg[agg["model"].str.startswith("unet")]
        best = nn_rows.loc[nn_rows["f1"].idxmax(), "model"] if len(nn_rows) else None
        shown = [m for m in first_models if m.name in ("dnbr_0.10", "random_forest", best)]
        plot_scene(scene, shown, args.figure)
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

    nn_ = sub.add_parser(
        "compare-nn", help="train U-Net variants over several seeds next to the baselines"
    )
    nn_.add_argument("--data", required=True, help="fire folder written by a fetch command")
    nn_.add_argument("--region", help="label for the results (default: folder name)")
    nn_.add_argument("--tile", type=int, default=125)
    nn_.add_argument("--test-frac", type=float, default=0.3)
    nn_.add_argument("--split-seed", type=int, default=0, help="same as benchmark-real --seed")
    nn_.add_argument("--eval-block", type=int, default=1)
    nn_.add_argument("--seeds", type=int, nargs="+", default=[0], help="training seeds")
    nn_.add_argument("--epochs", type=int, default=60)
    nn_.add_argument("--patience", type=int, default=10)
    nn_.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    nn_.add_argument("--quick", action="store_true", help="only the first two variants")
    nn_.add_argument(
        "--bootstrap", type=int, default=2000, help="bootstrap resamples of test tiles; 0 = skip"
    )
    nn_.add_argument("--out", required=True)
    nn_.add_argument("--figure", help="optional PNG: threshold, random forest and U-Net maps")
    nn_.set_defaults(func=_compare_nn)

    fr = sub.add_parser(
        "figure-real", help="redraw a fire's map figure without rerunning the benchmark"
    )
    fr.add_argument("--data", required=True, help="fire folder written by a fetch command")
    fr.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="e.g. dnbr_0.10 dnbr_tuned random_forest unet_d2_f16_bands",
    )
    fr.add_argument("--region", help="label for the title (default: folder name)")
    fr.add_argument("--tile", type=int, default=125)
    fr.add_argument("--split-seed", type=int, default=0, help="same as the benchmark's split")
    fr.add_argument("--seed", type=int, default=0, help="U-Net training seed")
    fr.add_argument("--epochs", type=int, default=60)
    fr.add_argument("--device", default="auto")
    fr.add_argument("--caption", help="text printed under the figure")
    fr.add_argument("--out", required=True)
    fr.set_defaults(func=_figure_real)

    bs = sub.add_parser("bootstrap", help="confidence intervals from a tile_counts.csv")
    bs.add_argument("--counts", required=True, help="tile_counts.csv written by compare-nn")
    bs.add_argument("--baseline", default="random_forest")
    bs.add_argument("--n", type=int, default=2000)
    bs.add_argument("--unit", default="the counts' scale", help="text for the table header")
    bs.add_argument("--out", required=True, help="markdown file to write")
    bs.set_defaults(func=_bootstrap_cmd)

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
