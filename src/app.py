"""
Flask REST API + web UI for the recommendation system.

Endpoints
---------
GET /                      -> serves the single-page web UI (templates/index.html)
GET /api/products         -> list/sample of catalog products (for the UI dropdown)
GET /api/recommend        -> item->item recommendations
      ?product_id=<int>&k=<int>&model=content|hybrid
GET /api/semantic         -> free-text semantic search
      ?q=<text>&k=<int>
GET /api/explain          -> natural-language reason for a recommendation
      ?product_id=<int>&rec_id=<int>&llm=0|1
GET /api/evaluate         -> offline metrics table (JSON) ; ?k=<int>

Design
------
Models are built once at startup and held in a small ``Registry`` (singleton-ish)
so requests are cheap. The semantic index (embedding model + FAISS) is the only
expensive part; it is built eagerly so the first query is fast. Everything is
read-only after startup, so no locking is required.
"""

from __future__ import annotations

import os

import pandas as pd
from flask import Flask, jsonify, request, render_template

from src.config import CONFIG, PRODUCTS_CSV
from src.features import FeatureBuilder
from src.recommender import ContentRecommender, HybridRecommender
from src.semantic import SemanticRecommender
from src.explain import Explainer
from src.evaluate import run_evaluation, format_report


class Registry:
    """Holds the catalog and all fitted models for the lifetime of the server."""

    def __init__(self, cfg=CONFIG):
        self.cfg = cfg
        self.df = pd.read_csv(PRODUCTS_CSV)
        # Shared feature space => consistent similarities; build models once.
        self.content = ContentRecommender(cfg=cfg).fit(self.df, FeatureBuilder(cfg=cfg))
        self.hybrid = HybridRecommender(cfg=cfg).fit(self.df, FeatureBuilder(cfg=cfg))
        self.semantic = SemanticRecommender(cfg=cfg).fit(self.df)
        self.explainer = Explainer(self.df, cfg=cfg)
        self._by_id = self.df.set_index("id", drop=False)

    def product(self, pid: int) -> dict:
        row = self._by_id.loc[pid]
        return {
            "id": int(row["id"]),
            "name": row["name"],
            "category": row["category"],
            "subcategory": row["subcategory"],
            "brand": row["brand"],
            "price": float(row["price"]),
            "color": row["color"],
            "material": row["material"],
            "description": row["description"],
            "tags": [t for t in str(row["tags"]).split("|") if t],
        }

    def model(self, name: str):
        return self.hybrid if name == "hybrid" else self.content


def create_app(cfg=CONFIG) -> Flask:
    app = Flask(__name__, template_folder=str(cfg_template_dir()))
    print("Building models (this loads the embedding model once)...")
    registry = Registry(cfg)
    print(f"Ready. Semantic backend: {registry.semantic.backend}")

    # -- UI ----------------------------------------------------------------
    @app.route("/")
    def index():
        return render_template("index.html")

    # -- catalog -----------------------------------------------------------
    @app.route("/api/products")
    def products():
        """Return a sample of products for the UI picker."""
        n = int(request.args.get("n", 200))
        sample = registry.df.sample(min(n, len(registry.df)), random_state=cfg.random_seed)
        sample = sample.sort_values("name")
        return jsonify([registry.product(int(i)) for i in sample["id"]])

    # -- item -> item recommendations --------------------------------------
    @app.route("/api/recommend")
    def recommend():
        try:
            product_id = int(request.args["product_id"])
        except (KeyError, ValueError):
            return jsonify({"error": "product_id (int) is required"}), 400
        k = int(request.args.get("k", cfg.default_k))
        model_name = request.args.get("model", "hybrid")
        try:
            recs = registry.model(model_name).recommend(product_id, k=k)
        except KeyError:
            return jsonify({"error": f"unknown product_id {product_id}"}), 404
        out = []
        for r in recs:
            p = registry.product(r.product_id)
            p["score"] = round(r.score, 4)
            p["reason"] = registry.explainer.explain(product_id, r.product_id)
            out.append(p)
        return jsonify({
            "query": registry.product(product_id),
            "model": model_name,
            "k": k,
            "recommendations": out,
        })

    # -- semantic search ---------------------------------------------------
    @app.route("/api/semantic")
    def semantic():
        q = request.args.get("q", "").strip()
        if not q:
            return jsonify({"error": "q (query text) is required"}), 400
        k = int(request.args.get("k", cfg.default_k))
        hits = registry.semantic.search(q, k=k)
        out = []
        for h in hits:
            p = registry.product(h.product_id)
            p["score"] = round(h.score, 4)
            out.append(p)
        return jsonify({"query": q, "backend": registry.semantic.backend, "k": k, "results": out})

    # -- explanation -------------------------------------------------------
    @app.route("/api/explain")
    def explain():
        try:
            product_id = int(request.args["product_id"])
            rec_id = int(request.args["rec_id"])
        except (KeyError, ValueError):
            return jsonify({"error": "product_id and rec_id (ints) are required"}), 400
        use_llm = request.args.get("llm", "0") == "1"
        if use_llm:
            text = registry.explainer.explain_with_llm(product_id, rec_id)
        else:
            text = registry.explainer.explain(product_id, rec_id)
        facts = registry.explainer.facts(product_id, rec_id)
        return jsonify({
            "product_id": product_id,
            "rec_id": rec_id,
            "explanation": text,
            "facts": facts.reasons,
            "used_llm": use_llm and bool(os.environ.get("ANTHROPIC_API_KEY")),
        })

    # -- evaluation --------------------------------------------------------
    @app.route("/api/evaluate")
    def evaluate():
        k = int(request.args.get("k", cfg.default_k))
        result = run_evaluation(k=k, cfg=cfg)
        # Serialise ABResult dataclasses to plain dicts.
        ab = [
            {
                "metric": r.metric,
                "mean_a": round(r.mean_a, 4),
                "mean_b": round(r.mean_b, 4),
                "delta": round(r.delta, 4),
                "ci_low": round(r.ci_low, 4),
                "ci_high": round(r.ci_high, 4),
                "p_value": round(r.p_value, 4),
                "winner": r.winner,
                "significant": r.significant,
            }
            for r in result["ab"]
        ]
        return jsonify({
            "k": result["k"],
            "n_queries": result["n_queries"],
            "A_content": {m: round(v, 4) for m, v in result["A"].items()},
            "B_hybrid": {m: round(v, 4) for m, v in result["B"].items()},
            "ab": ab,
            "report_text": format_report(result),
        })

    return app


def cfg_template_dir():
    from src.config import PROJECT_ROOT

    return PROJECT_ROOT / "templates"


if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=False)
