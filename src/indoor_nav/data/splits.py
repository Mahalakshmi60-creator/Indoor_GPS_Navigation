"""Leakage-safe group splitting by participant, session, device, or placement."""

from __future__ import annotations

import numpy as np


def split_sessions_by_group(
    session_meta: list[dict[str, str]],
    group_key: str = "user_split_id",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Split session IDs into train/val/test without leaking groups across splits.

    If fewer than 3 unique groups exist, falls back to splitting by ``session_id`` with
    deterministic ordering while ensuring zero overlap between returned session lists.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-4:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    groups: dict[str, list[str]] = {}
    for entry in session_meta:
        gid = str(entry.get(group_key, entry["session_id"]))
        groups.setdefault(gid, []).append(str(entry["session_id"]))

    group_ids = sorted(groups.keys())
    if len(group_ids) < 3 and group_key != "session_id":
        return split_sessions_by_group(
            session_meta,
            group_key="session_id",
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )

    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(group_ids))
    n = len(perm)
    if n == 0:
        return {"train": [], "val": [], "test": []}
    if n == 1:
        return {"train": sorted(groups[perm[0]]), "val": [], "test": []}
    if n == 2:
        return {"train": sorted(groups[perm[0]]), "val": [], "test": sorted(groups[perm[1]])}

    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_groups = perm[:n_train]
    val_groups = perm[n_train : n_train + n_val]
    test_groups = perm[n_train + n_val :]

    return {
        "train": sorted(sid for g in train_groups for sid in groups[g]),
        "val": sorted(sid for g in val_groups for sid in groups[g]),
        "test": sorted(sid for g in test_groups for sid in groups[g]),
    }


def holdout_by_attribute(
    session_meta: list[dict[str, str]],
    attribute: str,
    holdout_value: str,
) -> tuple[list[str], list[str]]:
    """Return (train_session_ids, test_session_ids) for cross-user/placement/device tests."""
    train_ids: list[str] = []
    test_ids: list[str] = []
    for entry in session_meta:
        if str(entry.get(attribute, "")) == str(holdout_value):
            test_ids.append(str(entry["session_id"]))
        else:
            train_ids.append(str(entry["session_id"]))
    return sorted(train_ids), sorted(test_ids)
