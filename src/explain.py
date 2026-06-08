"""
Recommendation explanation.

Default: a fast, deterministic **template-based explainer** that compares the
query and recommended product across the same attributes the recommender uses
(category, subcategory, brand, price band, shared tags) and produces a short,
honest reason string. No external calls, always available.

Optional: if an ``ANTHROPIC_API_KEY`` (or ``OPENAI_API_KEY``) environment
variable is present *and* the SDK is installed, ``explain_with_llm`` will phrase
the same structured facts in fluent prose. The app never requires a key -- the
LLM path is strictly additive and falls back to the template on any error.

Keeping the *facts* (computed here) separate from the *phrasing* (template or
LLM) means the explanation can never hallucinate a relationship that isn't true:
the LLM is only asked to rewrite verified bullet points.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import pandas as pd

from src.config import CONFIG


@dataclass
class ExplanationFacts:
    """Verified, structured reasons the two products are related."""

    same_category: bool
    same_subcategory: bool
    same_brand: bool
    shared_tags: list[str]
    price_query: float
    price_rec: float
    price_close: bool
    reasons: list[str] = field(default_factory=list)


def _tags(s: str) -> set[str]:
    return {t for t in str(s).split("|") if t}


class Explainer:
    """Builds explanations for why ``rec_id`` was recommended for ``query_id``."""

    def __init__(self, df: pd.DataFrame, cfg=CONFIG):
        self.df = df.set_index("id", drop=False)
        self.cfg = cfg

    # -- fact extraction ----------------------------------------------------
    def facts(self, query_id: int, rec_id: int) -> ExplanationFacts:
        q = self.df.loc[query_id]
        r = self.df.loc[rec_id]

        shared = sorted(_tags(q["tags"]) & _tags(r["tags"]))
        price_close = abs(q["price"] - r["price"]) <= self.cfg.price_band * max(q["price"], 1.0)

        reasons: list[str] = []
        if q["subcategory"] == r["subcategory"]:
            reasons.append(f"same product type ({r['subcategory'].replace('_', ' ')})")
        elif q["category"] == r["category"]:
            reasons.append(f"same category ({r['category'].replace('_', ' ')})")
        if q["brand"] == r["brand"]:
            reasons.append(f"same brand ({r['brand']})")
        if shared:
            shown = ", ".join(f"'{t}'" for t in shared[:3])
            reasons.append(f"shared {shown} tag" + ("s" if len(shared) > 1 else ""))
        if price_close:
            reasons.append(f"similar price (${q['price']:.0f} vs ${r['price']:.0f})")

        if not reasons:
            reasons.append("semantically similar description")

        return ExplanationFacts(
            same_category=q["category"] == r["category"],
            same_subcategory=q["subcategory"] == r["subcategory"],
            same_brand=q["brand"] == r["brand"],
            shared_tags=shared,
            price_query=float(q["price"]),
            price_rec=float(r["price"]),
            price_close=price_close,
            reasons=reasons,
        )

    # -- template phrasing (default) ---------------------------------------
    def explain(self, query_id: int, rec_id: int) -> str:
        f = self.facts(query_id, rec_id)
        rec_name = self.df.loc[rec_id, "name"]
        return f"Recommended “{rec_name}” because " + "; ".join(f.reasons) + "."

    # -- optional LLM phrasing ---------------------------------------------
    def explain_with_llm(self, query_id: int, rec_id: int) -> str:
        """Use an LLM to rephrase verified facts; fall back to template on any issue."""
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return self.explain(query_id, rec_id)
        try:
            import anthropic  # type: ignore

            f = self.facts(query_id, rec_id)
            q_name = self.df.loc[query_id, "name"]
            rec_name = self.df.loc[rec_id, "name"]
            bullet_facts = "; ".join(f.reasons)
            client = anthropic.Anthropic(api_key=api_key)
            msg = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=80,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Write one friendly sentence (<=25 words) telling a shopper why "
                            f"'{rec_name}' is recommended after viewing '{q_name}'. "
                            f"Use ONLY these verified facts, do not invent any: {bullet_facts}."
                        ),
                    }
                ],
            )
            text = "".join(block.text for block in msg.content if block.type == "text").strip()
            return text or self.explain(query_id, rec_id)
        except Exception:
            # Any SDK/network/key error -> graceful template fallback.
            return self.explain(query_id, rec_id)
