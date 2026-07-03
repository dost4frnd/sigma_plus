"""Tests for identity-aware (leakage-safe) splitting."""

import pytest

from sigma.data import (assert_no_identity_overlap, make_synthetic_dataset,
                        split_by_identity)


def test_no_identity_leaks_across_splits():
    _, ids = make_synthetic_dataset(n_pairs=50, size=16, seed=0)
    splits = split_by_identity(ids, ratios=(0.8, 0.1, 0.1), seed=42)
    # Should not raise.
    assert_no_identity_overlap(ids, splits)


def test_cover_and_stego_share_split():
    _, ids = make_synthetic_dataset(n_pairs=20, size=16, seed=0)
    splits = split_by_identity(ids, ratios=(0.8, 0.1, 0.1), seed=42)
    # img0 has one cover (index 0) and one stego (index 1); both must be together.
    where = {name: set(idxs) for name, idxs in splits.items()}
    for name, idxs in where.items():
        if 0 in idxs:
            assert 1 in idxs, "cover and its stego landed in different splits"
            break
    else:
        pytest.fail("index 0 not found in any split")


def test_split_is_deterministic():
    _, ids = make_synthetic_dataset(n_pairs=30, size=16, seed=0)
    a = split_by_identity(ids, seed=7)
    b = split_by_identity(ids, seed=7)
    assert a == b


def test_all_samples_assigned_once():
    _, ids = make_synthetic_dataset(n_pairs=25, size=16, seed=0)
    splits = split_by_identity(ids, seed=1)
    total = sum(len(v) for v in splits.values())
    assert total == len(ids)
    all_idx = splits["train"] + splits["val"] + splits["test"]
    assert len(set(all_idx)) == len(ids)   # no duplicates, full coverage


def test_leakage_detector_catches_overlap():
    ids = ["a", "a", "b", "b"]
    bad = {"train": [0, 2], "val": [1], "test": [3]}  # 'a' in train+val, 'b' in train+test
    with pytest.raises(AssertionError):
        assert_no_identity_overlap(ids, bad)
