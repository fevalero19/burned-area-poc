from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from burnscan.evaluate import Counts, confusion, f1  # noqa: E402
from burnscan.nn import (  # noqa: E402
    INPUTS,
    VARIANTS,
    TrainConfig,
    UNet,
    UNetBurnModel,
    parse_name,
    to_channels,
)
from burnscan.real import tile_scene  # noqa: E402
from burnscan.scene import Scene  # noqa: E402
from burnscan.split import split_by_scene  # noqa: E402
from burnscan.synthetic import make_dataset, make_scene  # noqa: E402

FAST = TrainConfig(epochs=12, patience=4, batch_size=8, device="cpu")


@pytest.fixture(scope="module")
def tiles() -> list[Scene]:
    return [t for s in make_dataset(3, size=96, seed=2) for t in tile_scene(s, 48)]


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_unet_keeps_spatial_size(depth: int) -> None:
    net = UNet(in_channels=6, base=4, depth=depth)
    out = net(torch.zeros(2, 6, 64, 32))
    assert out.shape == (2, 1, 64, 32)


def test_unet_rejects_zero_depth() -> None:
    with pytest.raises(ValueError):
        UNet(6, depth=0)


@pytest.mark.parametrize("inputs", sorted(INPUTS))
def test_channel_count_matches_the_network(inputs: str) -> None:
    s = make_scene("forest", seed=0, size=16)
    assert to_channels(s.pre, s.post, inputs).shape == (INPUTS[inputs], 16, 16)


def test_unknown_inputs_are_rejected() -> None:
    with pytest.raises(ValueError):
        UNetBurnModel(inputs="rgb")


def test_variants_differ_in_exactly_one_setting_from_the_reference() -> None:
    ref = VARIANTS[0]
    for v in VARIANTS[1:]:
        assert sum(a != b for a, b in zip(v, ref, strict=True)) == 1


def test_unet_learns_burn_scars(tiles: list[Scene]) -> None:
    train, test = split_by_scene(tiles, test_frac=0.3, seed=0)
    model = UNetBurnModel(depth=2, base=8, seed=0, config=FAST).fit(train)
    total = Counts()
    for s in test:
        pred = model.predict(s.pre, s.post)
        assert pred.shape == s.burned.shape
        total = total + confusion(pred, s.burned, s.valid)
    assert f1(total) > 0.7
    assert 1 <= len(model.history) <= FAST.epochs
    assert 0.1 <= model.threshold <= 0.9
    assert model.n_params > 0 and model.fit_seconds > 0


def test_same_seed_same_model(tiles: list[Scene]) -> None:
    cfg = TrainConfig(epochs=2, patience=2, device="cpu")
    torch.manual_seed(123)  # global state must not matter
    a = UNetBurnModel(depth=1, base=4, seed=3, config=cfg).fit(tiles[:6])
    torch.manual_seed(456)
    b = UNetBurnModel(depth=1, base=4, seed=3, config=cfg).fit(tiles[:6])
    s = tiles[7]
    np.testing.assert_array_equal(a._probabilities(s.pre, s.post), b._probabilities(s.pre, s.post))
    for pa, pb in zip(a.net.parameters(), b.net.parameters(), strict=True):
        assert torch.equal(pa, pb)


def test_different_seeds_give_different_initial_weights() -> None:
    a, b = UNetBurnModel(depth=1, base=4, seed=0), UNetBurnModel(depth=1, base=4, seed=1)
    assert not torch.equal(next(a.net.parameters()), next(b.net.parameters()))


def test_windowed_prediction_matches_whole_image(tiles: list[Scene]) -> None:
    model = UNetBurnModel(depth=2, base=4, seed=0, config=TrainConfig(epochs=2, device="cpu"))
    model.fit(tiles[:8])
    s = make_scene("savanna", seed=9, size=100)  # odd size forces padding too
    whole = model.predict(s.pre, s.post, window=512)
    windowed = model.predict(s.pre, s.post, window=64)
    assert whole.shape == windowed.shape == (100, 100)
    assert (whole == windowed).mean() > 0.99


def test_fit_needs_a_validation_tile(tiles: list[Scene]) -> None:
    with pytest.raises(ValueError, match="validation"):
        UNetBurnModel(depth=1, base=4, config=FAST).fit(tiles[:1])


@pytest.mark.parametrize(
    ("name", "expected"),
    [("unet_d2_f16_bands", (2, 16, "bands")), ("unet_d3_f32_idx", (3, 32, "bands+indices"))],
)
def test_parse_name_round_trips(name: str, expected: tuple[int, int, str]) -> None:
    assert parse_name(name) == expected
    assert UNetBurnModel(*expected).name == name


@pytest.mark.parametrize("bad", ["unet_d2_f16", "rf_d2_f16_bands", "unet_dx_f16_bands"])
def test_parse_name_rejects_other_names(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_name(bad)
