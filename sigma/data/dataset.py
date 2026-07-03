"""Steganalysis dataset.

Loads matched cover/stego images from disk, records each sample's *base-image
identity* (used by ``splits.py`` to prevent leakage), and applies phase-aware
transforms: random crop + flips for training, deterministic centre crop for
evaluation (the prototype used a random crop at test time, making evaluation
non-reproducible).

Directory convention
--------------------
By default we expect two directories::

    cover_dir/<id>.pgm|png|...
    stego_dir/<id>.pgm|png|...

where a stego file shares the *stem* (``<id>``) with its cover. That stem is the
base-image identity. If your embedding tool encodes the algorithm/payload in the
filename (e.g. ``0001_suniward_0.4.png``), pass a ``id_from_name`` callable that
strips it back to ``0001`` so all variants of an image group together.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMG_EXTS = (".pgm", ".png", ".ppm", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg")


def _list_images(directory: str) -> List[str]:
    files: List[str] = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(directory, f"*{ext}")))
        files.extend(glob.glob(os.path.join(directory, f"*{ext.upper()}")))
    return sorted(set(files))


def default_id_from_name(path: str) -> str:
    """Base-image identity = filename stem (without extension)."""
    return Path(path).stem


class SteganalysisDataset(Dataset):
    def __init__(
        self,
        cover_dir: str,
        stego_dir: str,
        crop_size: int = 256,
        train: bool = True,
        id_from_name: Optional[Callable[[str], str]] = None,
        to_unit_range: bool = False,
    ):
        """
        Parameters
        ----------
        crop_size:
            Spatial size of the (random in train / centre in eval) crop.
        train:
            If ``True`` apply random crop + horizontal/vertical flips + 90-deg
            rotations; else deterministic centre crop, no augmentation.
        to_unit_range:
            If ``True`` scale pixels to [0,1]. Default ``False`` keeps raw [0,255]
            intensities, which is how SRM-based front-ends are usually described;
            this makes the noise-residual magnitudes match the literature rather
            than being implicitly rescaled by a ``ToTensor``. (Flagged in review.)
        """
        self.cover_files = _list_images(cover_dir)
        self.stego_files = _list_images(stego_dir)
        if not self.cover_files:
            raise FileNotFoundError(f"No cover images found in {cover_dir}")
        if not self.stego_files:
            raise FileNotFoundError(f"No stego images found in {stego_dir}")

        self.files = self.cover_files + self.stego_files
        self.labels = [0] * len(self.cover_files) + [1] * len(self.stego_files)

        id_fn = id_from_name or default_id_from_name
        self.identities = [id_fn(f) for f in self.files]

        self.crop_size = crop_size
        self.train = train
        self.to_unit_range = to_unit_range

    # --- introspection used by splitting ---
    def get_identities(self) -> List[str]:
        return self.identities

    def __len__(self) -> int:
        return len(self.files)

    # --- transforms (implemented on numpy/torch to avoid torchvision RNG coupling) ---
    def _load(self, path: str) -> np.ndarray:
        img = Image.open(path).convert("L")
        return np.asarray(img, dtype=np.float32)          # (H, W), [0,255]

    def _crop(self, arr: np.ndarray) -> np.ndarray:
        h, w = arr.shape
        cs = self.crop_size
        if h < cs or w < cs:
            # pad (reflect) up to crop size for small images
            ph, pw = max(0, cs - h), max(0, cs - w)
            arr = np.pad(arr, ((0, ph), (0, pw)), mode="reflect")
            h, w = arr.shape
        if self.train:
            top = np.random.randint(0, h - cs + 1)
            left = np.random.randint(0, w - cs + 1)
        else:
            top = (h - cs) // 2                            # deterministic centre crop
            left = (w - cs) // 2
        return arr[top:top + cs, left:left + cs]

    def _augment(self, arr: np.ndarray) -> np.ndarray:
        if not self.train:
            return arr
        if np.random.rand() < 0.5:
            arr = np.fliplr(arr)
        if np.random.rand() < 0.5:
            arr = np.flipud(arr)
        k = np.random.randint(0, 4)                        # 0/90/180/270 deg
        if k:
            arr = np.rot90(arr, k)
        return np.ascontiguousarray(arr)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        arr = self._load(self.files[idx])
        arr = self._crop(arr)
        arr = self._augment(arr)
        if self.to_unit_range:
            arr = arr / 255.0
        tensor = torch.from_numpy(arr.copy()).unsqueeze(0).float()   # (1, H, W)
        label = torch.tensor([self.labels[idx]], dtype=torch.float32)
        return tensor, label


class PairedSteganalysisDataset(Dataset):
    """Matched (cover, stego) pairs with a *shared* crop and augmentation.

    Used for pair-constraint training (Yedroudj-Net / SRNet-style): each item is
    one base image's cover and stego crop, cropped and flipped/rotated identically
    so they differ *only* by the embedding. Batching P of these gives 2P images
    where the shared content cancels in the pairwise gradient, which — together
    with the BatchNorm residual amplifier — is what lets the model learn subtle
    payloads that unpaired training cannot (see ``losses.pair_loss`` and
    ``preprocessing/amplifier.py``).

    Only base images present as *both* a cover and a stego are paired. The
    ``get_identities`` list (one stem per pair) lets the identity-aware splitter
    keep a pair and its base image within a single split, exactly like the
    unpaired dataset, so train/val/test remain leakage-free and consistent
    between the two views.

    Each item returns ``(images, labels)`` with ``images`` of shape
    ``(2, 1, H, W)`` (index 0 = cover, 1 = stego) and ``labels`` ``(2, 1)``.
    """

    def __init__(
        self,
        cover_dir: str,
        stego_dir: str,
        crop_size: int = 256,
        train: bool = True,
        id_from_name: Optional[Callable[[str], str]] = None,
        to_unit_range: bool = False,
    ):
        id_fn = id_from_name or default_id_from_name
        covers = {id_fn(f): f for f in _list_images(cover_dir)}
        stegos = {id_fn(f): f for f in _list_images(stego_dir)}
        common = sorted(set(covers) & set(stegos))
        if not common:
            raise FileNotFoundError(
                f"No matched cover/stego stems between {cover_dir} and {stego_dir}")
        self.identities = common
        self.cover_files = [covers[i] for i in common]
        self.stego_files = [stegos[i] for i in common]
        self.crop_size = crop_size
        self.train = train
        self.to_unit_range = to_unit_range

    def get_identities(self) -> List[str]:
        return self.identities

    def __len__(self) -> int:
        return len(self.identities)

    def _load(self, path: str) -> np.ndarray:
        return np.asarray(Image.open(path).convert("L"), dtype=np.float32)

    def _shared_params(self, shape) -> tuple:
        """Sample crop offset + flip/rotate params once, to apply to both images."""
        h, w = shape
        cs = self.crop_size
        ph, pw = max(0, cs - h), max(0, cs - w)
        h2, w2 = h + ph, w + pw
        if self.train:
            top = np.random.randint(0, h2 - cs + 1)
            left = np.random.randint(0, w2 - cs + 1)
            fliplr = np.random.rand() < 0.5
            flipud = np.random.rand() < 0.5
            rot = np.random.randint(0, 4)
        else:
            top, left = (h2 - cs) // 2, (w2 - cs) // 2
            fliplr = flipud = False
            rot = 0
        return (ph, pw), (top, left), (fliplr, flipud, rot)

    def _apply(self, arr: np.ndarray, pad, off, aug) -> np.ndarray:
        ph, pw = pad
        if ph or pw:
            arr = np.pad(arr, ((0, ph), (0, pw)), mode="reflect")
        top, left = off
        cs = self.crop_size
        arr = arr[top:top + cs, left:left + cs]
        fliplr, flipud, rot = aug
        if fliplr:
            arr = np.fliplr(arr)
        if flipud:
            arr = np.flipud(arr)
        if rot:
            arr = np.rot90(arr, rot)
        return np.ascontiguousarray(arr)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        cov = self._load(self.cover_files[idx])
        ste = self._load(self.stego_files[idx])
        pad, off, aug = self._shared_params(cov.shape)
        cov = self._apply(cov, pad, off, aug)
        ste = self._apply(ste, pad, off, aug)
        if self.to_unit_range:
            cov, ste = cov / 255.0, ste / 255.0
        images = torch.stack([
            torch.from_numpy(cov.copy()).unsqueeze(0),
            torch.from_numpy(ste.copy()).unsqueeze(0),
        ]).float()                                         # (2, 1, H, W)
        labels = torch.tensor([[0.0], [1.0]], dtype=torch.float32)  # (2, 1)
        return images, labels


class TensorPairDataset(Dataset):
    """In-memory dataset of (image, label) tensors — used for synthetic smoke tests."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, identities: Sequence[str]):
        assert images.size(0) == labels.size(0) == len(identities)
        self.images = images
        self.labels = labels
        self.identities = list(identities)

    def get_identities(self) -> List[str]:
        return self.identities

    def __len__(self) -> int:
        return self.images.size(0)

    def __getitem__(self, idx: int):
        return self.images[idx], self.labels[idx].view(1)
