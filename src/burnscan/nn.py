"""U-Net for burned-area segmentation, behind the same interface as the other models.

The per-pixel models (thresholds, random forest) look at one pixel at a time. A U-Net sees a
neighbourhood: the shape of a scar, its edges, what surrounds it. Whether that context helps
with this data is the question :func:`compare` answers.

Configurable parts, compared in ``burnscan compare-nn``:

* ``depth``: number of down/up-sampling levels (receptive field grows with depth);
* ``base``: filters in the first level (doubles at each level);
* ``inputs``: ``"bands"`` (pre and post B04/B08/B12, 6 channels) or ``"bands+indices"``
  (adds NBR, NDVI and their differences, 12 channels, see :mod:`burnscan.features`).

Training details: loss only on valid pixels; flips and 90° rotations as augmentation; early
stopping on F1 of validation tiles held out from the training tiles; decision threshold
chosen on those validation tiles.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from burnscan.evaluate import Counts, confusion, f1
from burnscan.features import FEATURE_NAMES, pixel_features
from burnscan.scene import BANDS, BoolArray, FloatArray, Scene
from burnscan.split import split_by_scene

#: Input channels per option: pre+post bands, or every per-pixel feature.
INPUTS = {"bands": 2 * len(BANDS), "bands+indices": len(FEATURE_NAMES)}


def pick_device(name: str = "auto") -> torch.device:
    """``auto``: CUDA GPU, then Apple Silicon GPU (MPS), then CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_channels(pre: FloatArray, post: FloatArray, inputs: str) -> np.ndarray:
    """(C, H, W) float32 input for the network."""
    if inputs == "bands":
        x = np.concatenate([pre, post]).astype(np.float32)
    elif inputs == "bands+indices":
        h, w = pre.shape[1:]
        x = pixel_features(pre, post).T.reshape(-1, h, w).astype(np.float32)
    else:
        raise ValueError(f"inputs must be one of {sorted(INPUTS)}")
    return np.nan_to_num(x, nan=0.0)


class _DoubleConv(nn.Sequential):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """Classic U-Net (Ronneberger et al., 2015), sized by ``depth`` and ``base``.

    Input height and width must be multiples of ``2 ** depth``; :class:`UNetBurnModel` pads.
    Output: one logit per pixel.
    """

    def __init__(self, in_channels: int, base: int = 16, depth: int = 3) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        widths = [base * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList()
        c = in_channels
        for w in widths[:-1]:
            self.down.append(_DoubleConv(c, w))
            c = w
        self.pool = nn.MaxPool2d(2)
        self.bottom = _DoubleConv(widths[-2], widths[-1])
        self.up = nn.ModuleList()
        self.merge = nn.ModuleList()
        for w_hi, w_lo in zip(widths[:0:-1], widths[-2::-1], strict=True):
            self.up.append(nn.ConvTranspose2d(w_hi, w_lo, 2, stride=2))
            self.merge.append(_DoubleConv(2 * w_lo, w_lo))
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottom(x)
        for up, merge, skip in zip(self.up, self.merge, reversed(skips), strict=True):
            x = merge(torch.cat([up(x), skip], dim=1))
        out: Tensor = self.head(x)
        return out


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass
class TrainConfig:
    epochs: int = 60
    patience: int = 10
    batch_size: int = 8
    lr: float = 1e-3
    val_frac: float = 0.15
    device: str = "auto"


def _pad_to(x: Tensor, multiple: int) -> tuple[Tensor, int, int]:
    h, w = x.shape[-2:]
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph or pw:
        x = nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w


def _augment(x: Tensor, y: Tensor, m: Tensor, gen: torch.Generator) -> tuple[Tensor, ...]:
    """Same random flip / 90° rotation for input, label and mask."""
    k = int(torch.randint(0, 4, (1,), generator=gen))
    flip = bool(torch.randint(0, 2, (1,), generator=gen))
    out = []
    for t in (x, y, m):
        t = torch.rot90(t, k, dims=(-2, -1))
        out.append(torch.flip(t, dims=(-1,)) if flip else t)
    return tuple(out)


class UNetBurnModel:
    """U-Net wrapped in the ``fit(scenes)`` / ``predict(pre, post)`` interface."""

    def __init__(
        self,
        depth: int = 3,
        base: int = 16,
        inputs: str = "bands",
        seed: int = 0,
        config: TrainConfig | None = None,
    ) -> None:
        if inputs not in INPUTS:
            raise ValueError(f"inputs must be one of {sorted(INPUTS)}")
        self.depth, self.base, self.inputs, self.seed = depth, base, inputs, seed
        self.config = config or TrainConfig()
        self.name = f"unet_d{depth}_f{base}_{'idx' if inputs != 'bands' else 'bands'}"
        self.device = pick_device(self.config.device)
        # Seed the weight initialisation too, without disturbing the global random state.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.net = UNet(INPUTS[inputs], base=base, depth=depth)
        self.n_params = n_params(self.net)
        self.threshold = 0.5
        self.mean = np.zeros(INPUTS[inputs], np.float32)
        self.std = np.ones(INPUTS[inputs], np.float32)
        self.history: list[dict[str, float]] = []
        self.fit_seconds = 0.0

    # --- data -----------------------------------------------------------------------------
    def _x(self, pre: FloatArray, post: FloatArray) -> np.ndarray:
        x = to_channels(pre, post, self.inputs)
        return ((x - self.mean[:, None, None]) / self.std[:, None, None]).astype(np.float32)

    def _tensors(self, scenes: Sequence[Scene]) -> tuple[Tensor, Tensor, Tensor]:
        x = torch.from_numpy(np.stack([self._x(s.pre, s.post) for s in scenes]))
        y = torch.from_numpy(np.stack([s.burned for s in scenes]).astype(np.float32))[:, None]
        m = torch.from_numpy(np.stack([s.valid for s in scenes]).astype(np.float32))[:, None]
        return x, y, m

    def _fit_normalisation(self, scenes: Sequence[Scene]) -> None:
        values = [to_channels(s.pre, s.post, self.inputs)[:, s.valid] for s in scenes]
        stacked = np.concatenate(values, axis=1)
        self.mean = stacked.mean(axis=1).astype(np.float32)
        self.std = np.maximum(stacked.std(axis=1), 1e-6).astype(np.float32)

    # --- training ---------------------------------------------------------------------------
    def fit(self, scenes: Sequence[Scene]) -> UNetBurnModel:
        start = time.perf_counter()
        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        train, val = split_by_scene(scenes, test_frac=self.config.val_frac, seed=self.seed)
        if not val:
            raise ValueError("need at least two training tiles to hold out a validation set")
        self._fit_normalisation(train)
        x, y, m = self._tensors(train)
        burned_share = float((y * m).sum() / m.sum().clamp(min=1))
        pos_weight = torch.tensor((1 - burned_share) / max(burned_share, 1e-3))

        net = self.net.to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=self.config.lr)
        loss_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight.to(self.device))
        best_f1, best_state, stale = -1.0, copy.deepcopy(net.state_dict()), 0

        for epoch in range(self.config.epochs):
            net.train()
            order = torch.randperm(len(x), generator=gen)
            total = 0.0
            for i in range(0, len(x), self.config.batch_size):
                idx = order[i : i + self.config.batch_size]
                xb, yb, mb = _augment(x[idx], y[idx], m[idx], gen)
                xb, h, w = _pad_to(xb, 2**self.depth)
                logits = net(xb.to(self.device))[..., :h, :w]
                per_pixel = loss_fn(logits, yb.to(self.device)) * mb.to(self.device)
                loss = per_pixel.sum() / mb.sum().clamp(min=1).to(self.device)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)

            self.threshold = 0.5
            val_f1 = self._f1(val)
            self.history.append({"epoch": epoch, "loss": total / len(x), "val_f1": val_f1})
            if val_f1 > best_f1:
                best_f1, best_state, stale = val_f1, copy.deepcopy(net.state_dict()), 0
            else:
                stale += 1
                if stale >= self.config.patience:
                    break

        net.load_state_dict(best_state)
        self.threshold = self._best_threshold(val)
        self.fit_seconds = time.perf_counter() - start
        return self

    def _probabilities(self, pre: FloatArray, post: FloatArray) -> np.ndarray:
        self.net.eval()
        x = torch.from_numpy(self._x(pre, post))[None]
        x, h, w = _pad_to(x, 2**self.depth)
        with torch.no_grad():
            p = torch.sigmoid(self.net(x.to(self.device)))[0, 0, :h, :w]
        return np.asarray(p.cpu().numpy())

    def _f1(self, scenes: Sequence[Scene]) -> float:
        total = Counts()
        for s in scenes:
            total = total + confusion(self.predict(s.pre, s.post), s.burned, s.valid)
        return f1(total)

    def _best_threshold(self, scenes: Sequence[Scene]) -> float:
        probs = [(self._probabilities(s.pre, s.post), s) for s in scenes]
        best_t, best = 0.5, -1.0
        for t in np.round(np.arange(0.1, 0.91, 0.05), 2):
            total = Counts()
            for p, s in probs:
                total = total + confusion(p > t, s.burned, s.valid)
            if f1(total) > best:
                best_t, best = float(t), f1(total)
        return best_t

    # --- inference --------------------------------------------------------------------------
    def predict(self, pre: FloatArray, post: FloatArray, window: int = 512) -> BoolArray:
        """Burned mask. Large images are processed in overlapping windows to bound memory."""
        h, w = pre.shape[1:]
        if h <= window and w <= window:
            result: BoolArray = self._probabilities(pre, post) > self.threshold
            return result
        margin = min(32, window // 4)  # context around each window; only the centre is kept
        out = np.zeros((h, w), dtype=bool)
        step = window - 2 * margin
        for r in range(0, h, step):
            for c in range(0, w, step):
                r0, c0 = max(r - margin, 0), max(c - margin, 0)
                r1, c1 = min(r + step + margin, h), min(c + step + margin, w)
                p = self._probabilities(pre[:, r0:r1, c0:c1], post[:, r0:r1, c0:c1])
                rr, cc = min(r + step, h), min(c + step, w)
                out[r:rr, c:cc] = p[r - r0 : rr - r0, c - c0 : cc - c0] > self.threshold
        return out


def parse_name(name: str) -> tuple[int, int, str]:
    """(depth, base, inputs) from a model name such as ``unet_d2_f16_bands``."""
    parts = name.split("_")
    if len(parts) != 4 or parts[0] != "unet" or parts[3] not in ("bands", "idx"):
        raise ValueError(f"not a U-Net name: {name!r} (expected e.g. unet_d2_f16_bands)")
    try:
        depth, base = int(parts[1].removeprefix("d")), int(parts[2].removeprefix("f"))
    except ValueError as exc:
        raise ValueError(f"not a U-Net name: {name!r}") from exc
    return depth, base, "bands" if parts[3] == "bands" else "bands+indices"


#: Architectures compared by ``burnscan compare-nn`` as (depth, base filters, inputs): each
#: changes one thing from the reference (depth 3, 16 filters, raw bands).
VARIANTS: tuple[tuple[int, int, str], ...] = (
    (3, 16, "bands"),  # reference
    (2, 16, "bands"),  # shallower: smaller receptive field
    (3, 32, "bands"),  # wider: about 4x the parameters
    (3, 16, "bands+indices"),  # adds hand-made spectral indices as inputs
)
