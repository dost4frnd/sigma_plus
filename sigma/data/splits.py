"""Leakage-safe dataset splitting for steganalysis.

The prototype used ``torch.utils.data.random_split`` over the concatenated
cover+stego list. Because a stego image is near-identical to its cover, that can
place a cover in *train* and its matched stego in *test*, leaking information
across the split — a steganalysis-specific hazard that generic image
classification does not face.

This module splits at the level of the *base image identity*: a cover and all its
stego variants (across algorithms/payloads) are treated as one unit and always
land in the same split. Splits are deterministic given a seed.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass
class SplitIndices:
    train: List[int]
    val: List[int]
    test: List[int]

    def as_dict(self) -> Dict[str, List[int]]:
        return {"train": self.train, "val": self.val, "test": self.test}


def _stable_key(image_id: str) -> str:
    return hashlib.md5(image_id.encode("utf-8")).hexdigest()


def split_by_identity(
    image_ids: Sequence[str],
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> Dict[str, List[int]]:
    """Assign each *sample index* to train/val/test by its base-image identity.

    Parameters
    ----------
    image_ids:
        For every sample ``i``, ``image_ids[i]`` is the identity of the base cover
        image it derives from (the same string for a cover and all its stego
        variants). Indices with the same identity always share a split.
    ratios:
        (train, val, test) fractions over *unique identities*; must sum to ~1.
    seed:
        Deterministic shuffle seed.
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1, got {ratios}")

    unique = sorted(set(image_ids), key=_stable_key)   # stable, seed-independent order
    rng = random.Random(seed)
    rng.shuffle(unique)

    n = len(unique)
    n_train = int(round(ratios[0] * n))
    n_val = int(round(ratios[1] * n))
    train_ids = set(unique[:n_train])
    val_ids = set(unique[n_train:n_train + n_val])
    # remainder -> test (absorbs rounding)

    out: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    for idx, ident in enumerate(image_ids):
        if ident in train_ids:
            out["train"].append(idx)
        elif ident in val_ids:
            out["val"].append(idx)
        else:
            out["test"].append(idx)
    return out


def assert_no_identity_overlap(image_ids: Sequence[str], splits: Dict[str, List[int]]) -> None:
    """Raise if any base-image identity appears in more than one split."""
    id_sets = {
        name: {image_ids[i] for i in idxs} for name, idxs in splits.items()
    }
    names = list(id_sets)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            overlap = id_sets[names[a]] & id_sets[names[b]]
            if overlap:
                raise AssertionError(
                    f"Identity leakage between {names[a]} and {names[b]}: "
                    f"{len(overlap)} shared base image(s), e.g. {next(iter(overlap))}"
                )
