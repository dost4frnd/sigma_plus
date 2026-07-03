#!/usr/bin/env python3
"""Dataset preparation guidance and manifest builder for SIGMA+.

This script does NOT silently download large datasets (they are hundreds of MB
to GB and their hosts change). Instead it (a) prints exactly what to fetch and
how to generate matched stego images, and (b) can build/verify a manifest and
run a leakage-safe split over a directory pair you have already prepared.

Spatial-domain steganalysis (the setting SIGMA+ targets) needs, per cover set,
a matched stego set produced by an embedding algorithm at a chosen payload:

  Covers (grayscale, spatial domain):
    * BOSSBase 1.01     — 10,000 512x512 PGM images (standard benchmark)
    * BOWS2             — 10,000 512x512 PGM images (often used to augment)
    * ALASKA2 (uncompressed source) — for cross-dataset spatial evaluation.
      NOTE: the ALASKA2 Kaggle *competition* images are JPEG (JMiPOD/J-UNIWARD/
      UERD are JPEG-domain). For SPATIAL algorithms (S-UNIWARD/WOW/HILL/MiPOD)
      use uncompressed sources, or restrict spatial evaluation to BOSSBase/BOWS2.

  Spatial embedding algorithms (choose per experiment):
    * S-UNIWARD, WOW, HILL, MiPOD  — content-adaptive spatial stego.
      Reference MATLAB/C implementations are distributed by the DDE lab
      (Binghamton). Typical payloads: 0.1 - 0.5 bits per pixel (bpp).

Workflow
--------
1. Download a cover set (e.g. BOSSBase 1.01) into  <root>/cover/ .
2. For each (algorithm, payload) you want, run that algorithm's reference
   embedder over every cover image, writing outputs into
   <root>/<algo>_<payload>/  with the SAME filename stem as the cover
   (e.g. cover/1013.pgm  ->  suniward_0.4/1013.pgm). Matching stems let the
   pipeline pair covers with stegos and keep them together across splits.
3. Point train.py at the pair:
     --set data.cover_dir=<root>/cover data.stego_dir=<root>/suniward_0.4

This script's --check mode verifies a prepared pair and reports the split.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sigma.data import (SteganalysisDataset, assert_no_identity_overlap,
                        split_by_identity)
from sigma.utils.logging_utils import get_logger

logger = get_logger("sigma.prepare")

GUIDANCE = __doc__


def check_pair(cover: str, stego: str, seed: int = 42) -> int:
    ds = SteganalysisDataset(cover_dir=cover, stego_dir=stego, crop_size=256, train=False)
    n_cover = len(ds.cover_files)
    n_stego = len(ds.stego_files)
    logger.info("cover images: %d   stego images: %d", n_cover, n_stego)

    # Report pairing by stem.
    cover_stems = {Path(f).stem for f in ds.cover_files}
    stego_stems = {Path(f).stem for f in ds.stego_files}
    paired = cover_stems & stego_stems
    logger.info("matched stems (cover<->stego): %d", len(paired))
    if len(paired) < min(n_cover, n_stego):
        logger.warning("some images are unpaired; check that stego filenames share the "
                       "cover stem so pairs stay together across splits")

    ids = ds.get_identities()
    splits = split_by_identity(ids, ratios=(0.8, 0.1, 0.1), seed=seed)
    assert_no_identity_overlap(ids, splits)
    logger.info("leakage-safe split OK -> train=%d val=%d test=%d",
                len(splits["train"]), len(splits["val"]), len(splits["test"]))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Dataset prep guidance + manifest check")
    ap.add_argument("--check", action="store_true", help="verify a prepared cover/stego pair")
    ap.add_argument("--cover", default=None)
    ap.add_argument("--stego", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.check:
        if not (args.cover and args.stego):
            raise SystemExit("--check requires --cover and --stego")
        return check_pair(args.cover, args.stego, seed=args.seed)

    print(GUIDANCE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
