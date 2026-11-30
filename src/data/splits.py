"""Group-aware stratified splits and nested k-shot subsets.

Both functions are pure: the same input gives the same output, and nothing is read from disk.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence


def stratified_group_split(
    labels: Sequence[int],
    groups: Sequence[str],
    fractions: Mapping[str, float],
    seed: int = 0,
) -> dict[str, list[int]]:
    """Assign whole groups to partitions so that class proportions match ``fractions``.

    A group is one tray picture (or one individual fish) and never appears in two partitions.
    Groups holding rarer classes are placed first. Each group goes to the partition whose
    per-class deficit it reduces most.

    Returns a dict ``partition -> sorted list of item indices``.
    """
    if len(labels) != len(groups):
        raise ValueError("labels and groups must have the same length")
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ValueError(f"fractions must sum to 1, got {sum(fractions.values())}")
    names = list(fractions)
    by_group: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by_group[g].append(i)
    class_total = Counter(labels)
    target = {p: {c: n * fractions[p] for c, n in class_total.items()} for p in names}
    current = {p: Counter() for p in names}

    rng = random.Random(seed)
    order = sorted(by_group)
    rng.shuffle(order)
    # rarest class in the group first, then larger groups first; the shuffle breaks remaining ties
    order.sort(key=lambda g: (min(class_total[labels[i]] for i in by_group[g]), -len(by_group[g])))

    assigned: dict[str, list[int]] = {p: [] for p in names}
    for g in order:
        members = by_group[g]
        count = Counter(labels[i] for i in members)
        best, best_score = None, None
        for p in names:
            gain = sum((target[p][c] - current[p][c]) / max(target[p][c], 1e-9) * n for c, n in count.items())
            score = (gain, rng.random())
            if best_score is None or score > best_score:
                best, best_score = p, score
        assigned[best].extend(members)
        current[best].update(count)
    return {p: sorted(v) for p, v in assigned.items()}


def make_kshot_subsets(
    labels: Sequence[int],
    ks: Sequence[int] = (1, 5, 10, 25),
    seeds: Sequence[int] = (0, 1, 2),
    out_path: str | Path | None = None,
) -> dict:
    """Pick ``k`` labelled items per class for each seed.

    Subsets are nested across ``k`` for a fixed seed (the k=1 set is inside the k=5 set, and so on),
    because each class uses one seeded permutation and takes its first ``k`` entries.
    If a class has fewer than ``k`` items, all of them are used and the class is listed under
    ``short_classes``. Indices refer to positions in ``labels``.
    """
    if len(labels) == 0:
        raise ValueError("labels is empty")
    if any(k < 1 for k in ks):
        raise ValueError("every k must be at least 1")
    members: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(labels):
        members[int(c)].append(i)
    subsets: dict[str, dict[str, list[int]]] = {str(k): {} for k in ks}
    short: dict[str, dict[str, int]] = {str(k): {} for k in ks}
    for seed in seeds:
        perms = {}
        for c in sorted(members):
            idx = list(members[c])
            random.Random(f"{seed}:{c}").shuffle(idx)
            perms[c] = idx
        for k in ks:
            chosen: list[int] = []
            for c, idx in perms.items():
                chosen.extend(idx[:k])
                if len(idx) < k:
                    short[str(k)][str(c)] = len(idx)
            subsets[str(k)][str(seed)] = sorted(chosen)
    result = {"ks": list(ks), "seeds": list(seeds), "n_items": len(labels),
              "n_classes": len(members), "subsets": subsets, "short_classes": short}
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, separators=(",", ":")))
    return result
