"""
Offline evaluation harness + simulated A/B comparison.

Honest framing
--------------
This is **offline evaluation against fixed ground-truth labels**, not a live
A/B test on real traffic. We call ContentRecommender "variant A" and
HybridRecommender "variant B" and compare their ranking quality on the labelled
query set, exactly as one would *pre-screen* two variants before risking real
users. No user behaviour, novelty effects, or business KPIs are measured here.

Metrics (all @k, averaged over queries that have >=1 relevant item)
------------------------------------------------------------------
* precision@k -- fraction of the top-k that are relevant.
* recall@k    -- fraction of all relevant items captured in the top-k.
* NDCG@k      -- rank-aware quality; rewards putting relevant items higher,
                 normalised by the ideal ranking so it lands in [0, 1].

Significance
------------
Per-query metric deltas (B - A) are paired (same queries). We report the mean
delta and a **bootstrap 95% confidence interval** over queries plus a
**two-sided paired sign test** p-value. We declare a winner only when the CI
excludes zero; otherwise we report "no significant difference". This avoids
over-claiming from a single point estimate.

Run:
    python -m src.evaluate
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import CONFIG, PRODUCTS_CSV, RELEVANCE_CSV
from src.features import FeatureBuilder
from src.recommender import ContentRecommender, HybridRecommender, Recommender


# ---------------------------------------------------------------------------
# Metric primitives (pure functions -- unit-tested on tiny fixtures).
# ---------------------------------------------------------------------------
def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if k == 0:
        return 0.0
    topk = recommended[:k]
    hits = sum(1 for r in topk if r in relevant)
    return hits / k


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    topk = recommended[:k]
    hits = sum(1 for r in topk if r in relevant)
    return hits / len(relevant)


def dcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Binary-gain DCG: gain 1 for relevant, discounted by log2(rank+1)."""
    dcg = 0.0
    for i, item in enumerate(recommended[:k]):
        if item in relevant:
            dcg += 1.0 / np.log2(i + 2)  # i=0 -> rank 1 -> log2(2)=1
    return dcg


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    if idcg == 0:
        return 0.0
    return dcg_at_k(recommended, relevant, k) / idcg


# ---------------------------------------------------------------------------
# Evaluation over the labelled query set.
# ---------------------------------------------------------------------------
@dataclass
class PerQueryScores:
    precision: np.ndarray
    recall: np.ndarray
    ndcg: np.ndarray

    def means(self) -> dict[str, float]:
        return {
            "precision": float(self.precision.mean()),
            "recall": float(self.recall.mean()),
            "ndcg": float(self.ndcg.mean()),
        }


def evaluate_model(
    model: Recommender,
    labels: pd.DataFrame,
    k: int,
) -> PerQueryScores:
    """Run a recommender over every labelled query and collect per-query metrics."""
    precisions, recalls, ndcgs = [], [], []
    for row in labels.itertuples():
        relevant = {int(x) for x in str(row.relevant_ids).split("|") if x != ""}
        if not relevant:
            continue  # skip queries with no ground-truth relevant items
        recs = [r.product_id for r in model.recommend(int(row.query_id), k=k)]
        precisions.append(precision_at_k(recs, relevant, k))
        recalls.append(recall_at_k(recs, relevant, k))
        ndcgs.append(ndcg_at_k(recs, relevant, k))
    return PerQueryScores(
        precision=np.array(precisions),
        recall=np.array(recalls),
        ndcg=np.array(ndcgs),
    )


# ---------------------------------------------------------------------------
# Significance testing (paired, over queries).
# ---------------------------------------------------------------------------
def bootstrap_ci(
    deltas: np.ndarray, n_boot: int = 5000, seed: int = 42, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Mean delta + bootstrap (1-alpha) CI by resampling queries with replacement."""
    rng = np.random.default_rng(seed)
    n = len(deltas)
    means = np.array([rng.choice(deltas, size=n, replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(deltas.mean()), float(lo), float(hi)


def paired_sign_test_p(deltas: np.ndarray) -> float:
    """
    Two-sided sign test p-value: under H0 (no difference), the number of
    queries where B beats A is Binomial(n_nonzero, 0.5).
    """
    from math import comb

    nonzero = deltas[np.abs(deltas) > 1e-12]
    n = len(nonzero)
    if n == 0:
        return 1.0
    wins = int((nonzero > 0).sum())
    k = min(wins, n - wins)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return float(min(1.0, 2 * tail))


@dataclass
class ABResult:
    metric: str
    mean_a: float
    mean_b: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float

    @property
    def significant(self) -> bool:
        # CI excludes zero == significant at the bootstrap level.
        return (self.ci_low > 0) or (self.ci_high < 0)

    @property
    def winner(self) -> str:
        if not self.significant:
            return "tie (no sig. diff)"
        return "B (Hybrid)" if self.delta > 0 else "A (Content)"


def compare_ab(a: PerQueryScores, b: PerQueryScores, seed: int = 42) -> list[ABResult]:
    results = []
    for metric in ("precision", "recall", "ndcg"):
        va = getattr(a, metric)
        vb = getattr(b, metric)
        deltas = vb - va
        mean_delta, lo, hi = bootstrap_ci(deltas, seed=seed)
        p = paired_sign_test_p(deltas)
        results.append(
            ABResult(metric, float(va.mean()), float(vb.mean()), mean_delta, lo, hi, p)
        )
    return results


# ---------------------------------------------------------------------------
# Orchestration + reporting.
# ---------------------------------------------------------------------------
def run_evaluation(k: int | None = None, cfg=CONFIG) -> dict:
    """Load data, fit A & B (sharing one fitted feature space), evaluate, compare."""
    k = k or cfg.default_k
    df = pd.read_csv(PRODUCTS_CSV)
    labels = pd.read_csv(RELEVANCE_CSV)
    labels = labels[labels["n_relevant"] > 0].reset_index(drop=True)

    # Build the feature space once; both models reuse identical features so the
    # comparison isolates the *re-ranking logic*, not feature randomness.
    content = ContentRecommender(cfg=cfg).fit(df, FeatureBuilder(cfg=cfg))
    hybrid = HybridRecommender(cfg=cfg).fit(df, FeatureBuilder(cfg=cfg))

    scores_a = evaluate_model(content, labels, k)
    scores_b = evaluate_model(hybrid, labels, k)
    ab = compare_ab(scores_a, scores_b, seed=cfg.random_seed)

    return {
        "k": k,
        "n_queries": len(scores_a.precision),
        "A": scores_a.means(),
        "B": scores_b.means(),
        "ab": ab,
    }


def format_report(result: dict) -> str:
    """Render a quotable plain-text results table."""
    k = result["k"]
    lines = []
    lines.append("=" * 70)
    lines.append("OFFLINE EVALUATION  (simulated A/B -- fixed ground-truth labels)")
    lines.append(f"queries evaluated: {result['n_queries']}   |   k = {k}")
    lines.append("=" * 70)
    lines.append("")
    lines.append(f"{'Metric':<14}{'A: Content':>14}{'B: Hybrid':>14}{'Delta (B-A)':>14}")
    lines.append("-" * 70)
    for metric in ("precision", "recall", "ndcg"):
        a = result["A"][metric]
        b = result["B"][metric]
        lines.append(
            f"{metric + '@' + str(k):<14}{a:>14.4f}{b:>14.4f}{b - a:>+14.4f}"
        )
    lines.append("")
    lines.append("Significance (paired over queries, bootstrap 95% CI + sign test)")
    lines.append("-" * 70)
    lines.append(f"{'Metric':<14}{'mean d':>10}{'95% CI':>22}{'p(sign)':>10}{'winner':>16}")
    for r in result["ab"]:
        ci = f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}]"
        lines.append(
            f"{r.metric:<14}{r.delta:>+10.4f}{ci:>22}{r.p_value:>10.4f}{r.winner:>16}"
        )
    lines.append("=" * 70)

    # Overall verdict (NDCG is the headline rank-aware metric).
    ndcg = next(r for r in result["ab"] if r.metric == "ndcg")
    if ndcg.significant:
        lines.append(f"VERDICT: {ndcg.winner} wins on NDCG@{k} "
                     f"(delta {ndcg.delta:+.4f}, CI excludes 0).")
    else:
        lines.append(f"VERDICT: No significant NDCG@{k} difference between A and B "
                     f"on this label set.")
    lines.append("=" * 70)
    return "\n".join(lines)


def main() -> None:
    result = run_evaluation()
    print(format_report(result))


if __name__ == "__main__":
    main()
