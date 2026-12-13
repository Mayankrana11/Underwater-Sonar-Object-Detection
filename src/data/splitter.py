"""Deterministic stratified train/validation splitting derived exclusively from UATD_Training.

Because sonar images can contain multiple object categories and UATD exhibits
class imbalance (e.g. `metal bucket` and `cylinder` are rarer than `ball` or
`cube`), splitting randomly can starve the validation set of rare classes.

This module uses an iterative rarest-class-first stratification strategy:
each image is grouped by the rarest class appearing in it (and optionally by
sonar frequency `720k` vs `1200k`), then deterministically partitioned so both
`train` and `val` preserve rare-class representation without ever touching
`UATD_Test_1` or `UATD_Test_2`.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ImageSplitItem:
    """Lightweight representation of a UATD_Training image for splitting."""

    image_id: str
    class_ids: Tuple[int, ...]
    frequency: Optional[str] = None


@dataclass
class SplitAssignment:
    """Result of splitting `UATD_Training` into `train` and `val` subsets."""

    train_ids: List[str]
    val_ids: List[str]
    val_ratio_requested: float
    val_ratio_actual: float
    seed: int
    train_class_counts: Dict[int, int]
    val_class_counts: Dict[int, int]


def stratified_train_val_split(
    items: Sequence[ImageSplitItem],
    val_ratio: float = 0.15,
    seed: int = 42,
    stratify_by_frequency: bool = True,
) -> SplitAssignment:
    """Split training items into disjoint `train` and `val` sets with rare-class stratification.

    Args:
        items: Sequence of `ImageSplitItem` derived ONLY from `UATD_Training`.
        val_ratio: Fraction of images assigned to validation (must be in (0, 1)).
        seed: Random seed for reproducible shuffling within strata.
        stratify_by_frequency: Include sonar frequency (`720k`/`1200k`) in the
            stratification key when available.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be strictly between 0 and 1, got {val_ratio}")
    if len(items) < 2:
        raise ValueError(f"Need at least 2 items to split into train and val, got {len(items)}")

    # Check uniqueness of image IDs
    seen_ids = set()
    for item in items:
        if item.image_id in seen_ids:
            raise ValueError(f"Duplicate image_id in split input: {item.image_id}")
        seen_ids.add(item.image_id)

    # Compute global object instance counts per class so we know which classes are rarest
    global_class_counts: Counter[int] = Counter()
    for item in items:
        for cid in item.class_ids:
            global_class_counts[cid] += 1

    # Assign each image a primary stratum based on its rarest present class
    # (or -1 for empty/background images)
    strata: Dict[Tuple[int, str], List[ImageSplitItem]] = defaultdict(list)
    for item in items:
        if item.class_ids:
            rarest_class = min(set(item.class_ids), key=lambda c: (global_class_counts[c], c))
        else:
            rarest_class = -1
        freq_key = (item.frequency or "unknown") if stratify_by_frequency else "all"
        strata[(rarest_class, freq_key)].append(item)

    rng = random.Random(seed)
    train_items: List[ImageSplitItem] = []
    val_items: List[ImageSplitItem] = []

    target_val_total = max(1, int(round(len(items) * val_ratio)))

    # Process rarest strata first so scarce classes get exact proportional allocation
    sorted_keys = sorted(
        strata.keys(),
        key=lambda k: (
            global_class_counts.get(k[0], 10**9) if k[0] >= 0 else 10**9,
            k[0],
            k[1],
        ),
    )

    # Track fractional remainder to hit overall target_val_total closely
    fractional_remainder = 0.0
    for key in sorted_keys:
        bucket = list(strata[key])
        bucket.sort(key=lambda x: x.image_id)
        rng.shuffle(bucket)

        n = len(bucket)
        if n == 1:
            # Always keep singleton stratum in train so the model sees that class
            train_items.extend(bucket)
            continue

        exact_val = n * val_ratio + fractional_remainder
        n_val = int(round(exact_val))
        # Guarantee at least 1 sample in train and at least 1 in val when stratum has >= 2 items
        # and requested val count is non-zero
        n_val = max(1, min(n - 1, n_val))
        fractional_remainder = exact_val - n_val

        val_items.extend(bucket[:n_val])
        train_items.extend(bucket[n_val:])

    # Final guard to make sure neither split is empty
    if not val_items and len(train_items) >= 2:
        val_items.append(train_items.pop())
    if not train_items and len(val_items) >= 2:
        train_items.append(val_items.pop())

    # Sort deterministically for clean manifests
    train_ids = sorted(it.image_id for it in train_items)
    val_ids = sorted(it.image_id for it in val_items)

    # Assert strict disjointness
    overlap = set(train_ids).intersection(val_ids)
    if overlap:  # pragma: no cover - defensive invariant
        raise RuntimeError(f"Train/val split overlap detected: {len(overlap)} images")

    train_class_counts: Counter[int] = Counter()
    for it in train_items:
        train_class_counts.update(it.class_ids)

    val_class_counts: Counter[int] = Counter()
    for it in val_items:
        val_class_counts.update(it.class_ids)

    return SplitAssignment(
        train_ids=train_ids,
        val_ids=val_ids,
        val_ratio_requested=val_ratio,
        val_ratio_actual=len(val_ids) / float(len(items)),
        seed=seed,
        train_class_counts=dict(sorted(train_class_counts.items())),
        val_class_counts=dict(sorted(val_class_counts.items())),
    )
