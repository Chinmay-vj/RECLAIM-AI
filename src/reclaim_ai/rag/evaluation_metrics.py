"""Provisional ranking metrics and paired query-family inference."""

from collections import defaultdict
import math
import random
from statistics import mean, median


def ranked_unique(items):
    return list(dict.fromkeys(item for item in items if item))


def ranking_metrics(ranking, positives):
    ranking = ranked_unique(ranking)
    positives = set(positives)
    if not positives:
        return {}
    hits = [int(identity in positives) for identity in ranking]
    reciprocal = next((1 / rank for rank, hit in enumerate(hits, 1) if hit), 0)
    result = {"mrr": reciprocal, "hit@5": int(any(hits[:5])),
              "returned_unjudged@5": sum(1 for identity in ranking[:5] if identity not in positives)}
    for cutoff in (1, 3, 5):
        result[f"precision@{cutoff}_known_lower_bound"] = sum(hits[:cutoff]) / cutoff
    for cutoff in (5, 10):
        result[f"recall@{cutoff}_known"] = sum(hits[:cutoff]) / len(positives)
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(cutoff, len(positives)) + 1))
        discounted = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits[:cutoff], 1))
        result[f"ndcg@{cutoff}_known"] = discounted / ideal
    return result


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        for name, value in row.items():
            if value is not None:
                groups[name].append(value)
    return {name: {"mean": mean(values), "n": len(values)} for name, values in groups.items()}


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (position - low) * (ordered[high] - ordered[low])


def timing_summary(values):
    return {"n": len(values), "median_seconds": median(values) if values else None,
            "p95_seconds": percentile(values, .95)}


def paired(left, right, families, *, seed=6301, resamples=2000):
    shared = sorted(left.keys() & right.keys())
    groups = defaultdict(list)
    for identity in shared:
        groups[families[identity]].append(right[identity] - left[identity])
    baseline = mean(left[identity] for identity in shared) if shared else None
    difference = mean(right[identity] - left[identity] for identity in shared) if shared else None
    interval = None
    grouped = list(groups.values())
    if len(grouped) >= 5:
        rng = random.Random(seed)
        draws = [mean(value for group in rng.choices(grouped, k=len(grouped)) for value in group)
                 for _ in range(resamples)]
        interval = [percentile(draws, .025), percentile(draws, .975)]
    return {
        "n": len(shared), "families": len(groups), "difference": difference,
        "relative_difference": difference / baseline if baseline else None,
        "interval_95": interval,
        "includes_zero": interval[0] <= 0 <= interval[1] if interval else None,
    }
