"""Ranking metrics with explicit evaluation universes; no ML dependencies."""
import math
from statistics import mean


def canonical_unit(value):
    kind, ident = value.split(":")
    ident = int(ident)
    if kind not in {"embedding", "block", "block_attn", "block_ffn"}:
        raise ValueError(f"Unknown unit: {value}")
    if kind == "embedding":
        if ident not in {-1, 0}:
            raise ValueError(f"Invalid embedding: {value}")
        ident = 0
    elif ident < 0:
        raise ValueError(f"Invalid unit: {value}")
    return f"{kind}:{ident}"


def average_ranks(values):
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Ranking scores must be finite")
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for i in order[start:end]:
            result[i] = (start + end - 1) / 2 + 1
        start = end
    return result


def spearman(a, b):
    if len(a) != len(b) or len(a) < 2:
        return None
    x, y = average_ranks(a), average_ranks(b)
    xm, ym = mean(x), mean(y)
    denom = math.sqrt(sum((v-xm)**2 for v in x) * sum((v-ym)**2 for v in y))
    return sum((u-xm)*(v-ym) for u, v in zip(x, y)) / denom if denom else None


def evaluate_ranking(scores, truth, ks=(3, 5, 8), allow_partial=False):
    """Higher score = more sensitive. Missing candidates count as recall misses.

    Spearman is conditional on selected units when allow_partial=True. NDCG
    uses linear gain with a single full-universe, tie-aware rank relevance.
    Top-K ties are broken by canonical unit name, and reported as such.
    """
    if not scores or not truth or not set(scores) <= set(truth):
        raise ValueError("Predicted units must be a nonempty subset of truth")
    if not allow_partial and set(scores) != set(truth):
        raise ValueError("Evaluation universes differ; explicitly enable partial evaluation")
    for values in (scores.values(), truth.values()):
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Ranking scores must be finite")
    pred = sorted(scores, key=lambda u: (-scores[u], u))
    ideal = sorted(truth, key=lambda u: (-truth[u], u))
    units = sorted(truth)
    relevance = dict(zip(units, average_ranks([truth[u] for u in units])))
    common = sorted(scores)
    result = {"n_truth": len(truth), "n_predicted": len(scores),
              "coverage": len(scores)/len(truth), "selected_units": common,
              "spearman_selected": spearman([scores[u] for u in common], [truth[u] for u in common]),
              "partial": set(scores) != set(truth), "topk_ties": "canonical unit name",
              "ndcg_definition": "linear gain; full-universe average ranks"}
    def dcg(order, k):
        return sum(relevance[u]/math.log2(i+2) for i, u in enumerate(order[:k]))
    for k in ks:
        if k <= 0:
            raise ValueError("K must be positive")
        effective = min(k, len(truth))
        result[f"recall@{k}"] = len(set(pred[:k]) & set(ideal[:k])) / effective
        result[f"ndcg@{k}"] = dcg(pred, k)/dcg(ideal, k)
        result[f"effective_k@{k}"] = effective
    return result


def fuse_scores(proxy, calibrated, alpha=0.5):
    if not 0 <= alpha <= 1 or not set(calibrated) <= set(proxy):
        raise ValueError("Invalid alpha or calibration units")
    if not calibrated:
        return dict(proxy)
    units = sorted(proxy)
    pr = dict(zip(units, average_ranks([-proxy[u] for u in units])))
    cu = sorted(calibrated)
    cr = dict(zip(cu, average_ranks([-calibrated[u] for u in cu])))
    missing = len(proxy) + len(calibrated) + 10
    return {u: -(alpha*pr[u] + (1-alpha)*cr.get(u, missing)) for u in units}
