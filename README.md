# E-Commerce Product Recommendation System

A content-based + semantic product recommender with an **honest offline
evaluation harness**, packaged as a Flask REST API with a zero-build web UI.

The project is deliberately built to be *defended in an interview*: every design
decision is documented, the OOP is clean and tested, and all reported metrics
are reproducible from the code in this repo.

---

## 1. What it does

| Capability | Where | One-line description |
|---|---|---|
| Item→item recommendations | `ContentRecommender` (A) | cosine similarity over a fused TF-IDF + categorical + price feature vector |
| Item→item, business-aware | `HybridRecommender` (B) | content similarity re-ranked by price proximity + brand match |
| Free-text semantic search | `SemanticRecommender` | sentence-transformer embeddings + FAISS; `"comfortable waterproof hiking gear"` → products |
| Explanations | `Explainer` | template-based reason ("same brand, shared 'wireless' tag, similar price"); optional LLM phrasing |
| Offline A/B evaluation | `evaluate.py` | precision@k / recall@k / NDCG@k for A vs B with bootstrap significance |

---

## 2. Architecture & data flow

```
                          ┌─────────────────────────┐
   data_gen.py  ───────►  │  data/products.csv       │   5,200 synthetic products
   (taxonomy)             │  data/relevance_labels.csv│   200 labelled queries (ground truth)
                          └────────────┬─────────────┘
                                       │
                 ┌─────────────────────┼──────────────────────────┐
                 ▼                     ▼                          ▼
        features.py            semantic.py                  evaluate.py
   FeatureBuilder          SemanticRecommender         precision/recall/NDCG
   (TF-IDF + one-hot       (MiniLM embeddings          + bootstrap A/B test
    + price, weighted      → FAISS index)              (Content vs Hybrid)
    & concatenated)               │                           │
        │                         │                           │
        ▼                         │                           │
   recommender.py                 │                           │
   ContentRecommender (A)         │                           │
   HybridRecommender  (B)         │                           │
        │                         │                           │
        └──────────┬──────────────┴───────────────────────────┘
                   ▼
               app.py  (Flask)
   /api/recommend  /api/semantic  /api/explain  /api/evaluate  /  (UI)
                   │
                   ▼
        templates/index.html  (plain HTML/JS, no build step)
```

**Data flow at request time:** the server fits all models once at startup into a
read-only `Registry`. `/api/recommend` scores the catalog for the chosen item
and attaches a template explanation per result; `/api/semantic` embeds the query
and hits FAISS; `/api/evaluate` re-runs the offline harness and returns the
table.

---

## 3. Dataset & ground truth

### 3.1 Synthetic catalog (`data_gen.py`)

5,200 products across **electronics / fashion / home_decor** and 18
subcategories (headphones, running_shoes, vases, …). Each product is generated
from a hand-built **taxonomy** (`TAXONOMY` in `data_gen.py`) that enforces
internal consistency:

- a subcategory belongs to exactly one category;
- brands, colours, materials and tags are drawn from that subcategory's own
  pools (a *running shoe* is always `fashion/running_shoes`, from an athletic
  brand, priced like a shoe — never a $4 ceramic vase);
- prices are sampled within a realistic per-subcategory band (`.99` rounding);
- descriptions are templated, natural sentences.

Generation is **seeded** (`Config.random_seed = 42`) so the dataset is exactly
reproducible.

### 3.2 Ground-truth labels (`data/relevance_labels.csv`)

For 200 sampled "query" products we label which catalog products are genuinely
relevant. **A product `c` is relevant to query `q` iff ALL hold:**

1. **Same subcategory** — `c.subcategory == q.subcategory` (same product type).
2. **Shared tags** — `|c.tags ∩ q.tags| ≥ 1` (overlapping attributes).
3. **Comparable price** — `c.price` within **±35%** of `q.price`.

This mirrors how a shopper judges "a similar product worth considering" and is
intentionally stricter than category-only matching, so the metrics actually
discriminate between models. The rule lives in
`build_relevance_labels()` and the thresholds (`min_shared_tags`, `price_band`)
are in `config.py`.

> **Important honesty note:** these labels are *derived by rule*, not collected
> from real users. They are a transparent, reproducible proxy for relevance —
> not human judgements or click logs. All metrics below inherit that caveat.

With the current rules the average query has **~99 relevant items** out of
~290 in its subcategory. That makes `precision@10` the more informative metric
and keeps `recall@10` numerically small by construction (you can capture at most
10 of ~99 in the top 10 — a ~10% recall ceiling). This is expected and honest,
not a bug.

---

## 4. Feature engineering (`features.py`)

The fused feature vector per product:

```
[ text (TF-IDF, name+desc+tags) | category one-hot | brand | color | material | price ]
```

Pipeline (`FeatureBuilder`, scikit-learn-style `fit`/`transform`):

1. **TF-IDF** over `name + description + tags` (1–2 grams, English stop-words,
   up to 4,000 features).
2. **One-hot** encode `category`+`subcategory`, `brand`, `color`, `material`
   (`handle_unknown='ignore'` so serve-time unknowns degrade to all-zero).
3. **Min-max scale** `price` to `[0, 1]`.
4. **Per-block L2-normalise, then weight, then concatenate.**

**Why normalise each block before weighting?** Without it, the
high-dimensional sparse TF-IDF block dominates cosine similarity purely by
magnitude and the weights become meaningless. Normalising first makes each
weight an honest "share of voice".

### Weight tuning

Weights are config (`FeatureWeights`) so they can be explained and swept:

| Block | Weight | Rationale |
|---|---|---|
| text | 1.00 | richest semantic signal (model name, descriptive words, tags) |
| category | 0.60 | strong structural prior — same product type matters a lot |
| brand | 0.25 | weaker affinity / tie-breaker |
| color | 0.15 | minor preference signal |
| material | 0.15 | minor preference signal |
| price | 0.20 | soft numeric nudge toward the same tier |

These defaults were chosen by checking NDCG@10 on the labelled set while varying
one knob at a time; text-dominant with a solid category prior gave the best
content-only baseline. (`test_weights_change_representation` proves the knobs
actually change the representation.)

---

## 5. Recommenders (`recommender.py`)

Clean OOP with an abstract base:

```
Recommender (ABC)            fit(df) / recommend(product_id, k) / _score(...)
  ├─ ContentRecommender (A)  pure cosine over fused features
  └─ HybridRecommender  (B)  w_content·cosine + w_price·price_proximity + w_brand·brand_match
```

- `recommend()` is shared in the base class: it scores the catalog, **masks the
  query item** (so it can never recommend itself), and returns the top-k via
  `argpartition` (O(n) selection instead of a full sort).
- **Hybrid (B)** adds business signals *outside* the feature vector:
  `price_proximity = 1 − |Δprice| / max_price` and a same-brand indicator. These
  are awkward to bake into a static vector but easy to state and explain — and
  they're exactly what the A/B test measures.

Both models share an identically-fitted feature space during evaluation, so the
comparison isolates the **re-ranking logic**, not feature randomness.

---

## 6. Semantic retrieval — the AI core (`semantic.py`)

`SemanticRecommender` embeds each product (`name + description + tags`) with the
pre-trained **`all-MiniLM-L6-v2`** bi-encoder (384-dim), L2-normalises, and
indexes the vectors in a **FAISS `IndexFlatIP`** (inner product on normalised
vectors == cosine). A free-text query is embedded the same way and the nearest
products are returned.

```python
sem = SemanticRecommender().fit(catalog_df)
sem.search("comfortable waterproof hiking gear", k=5)
```

### Embedding retrieval vs. fine-tuning (the trade-off to discuss)

We use a **pre-trained embedding model with no task-specific training**:

**Pros**
- No labelled training data and no GPU training loop — works on a cold-start
  catalog with zero interaction logs.
- **Generalises to unseen natural-language queries** that never appear in the
  catalog ("a gift for cozy reading nights") — TF-IDF can't, because it only
  matches surface tokens.
- Captures semantic relationships ("noise-cancelling" ≈ "blocks out sound")
  learned from large external corpora.

**Cons**
- You pay vector-store memory + embedding inference cost at serve time.
- The generic model is **not tuned to this catalog's** specific notion of
  relevance, so it can miss domain nuance.

**The alternative — fine-tuning** (or a two-tower model trained on click data) —
could raise in-domain accuracy, but requires **labelled query→product
interactions, training infrastructure, and ongoing retraining** as the catalog
drifts. For a synthetic / cold-start catalog with no behavioural data,
pre-trained embedding retrieval is the pragmatic, defensible choice. If real
interaction logs existed, the natural next step would be to fine-tune the
bi-encoder (e.g. with `MultipleNegativesRankingLoss`) on observed
co-purchase / co-view pairs.

### Graceful degradation

If `sentence-transformers` / `faiss` are unavailable, the class **falls back** to
a TF-IDF + Truncated-SVD "embedding" with a NumPy brute-force search exposing the
same interface, so the whole app still runs. The active backend is reported in
the `/api/semantic` response (`backend` field) and is clearly inferior
semantically.

---

## 7. Offline evaluation & simulated A/B (`evaluate.py`)

> **This is offline evaluation against fixed ground-truth labels — NOT a
> live-traffic A/B test.** No real users, novelty effects, or business KPIs are
> involved. We call Content "variant A" and Hybrid "variant B" and pre-screen
> them on the labelled query set, exactly as one would before risking real
> traffic.

**Metrics** (all `@k`, averaged over queries with ≥1 relevant item):

- **precision@k** — fraction of the top-k that are relevant.
- **recall@k** — fraction of all relevant items captured in the top-k.
- **NDCG@k** — rank-aware quality (binary gain, log discount), normalised by the
  ideal ranking into `[0, 1]`.

**Significance:** per-query deltas `(B − A)` are paired (same queries). We report
the **mean delta**, a **bootstrap 95% CI** (5,000 resamples over queries), and a
**two-sided paired sign-test p-value**. A winner is declared only when the CI
excludes zero — avoiding over-claiming from a single point estimate.

### 7.1 Results produced by this repo (k = 10, 200 queries, seed 42)

```
Metric            A: Content     B: Hybrid   Delta (B-A)
----------------------------------------------------------------------
precision@10          0.3510        0.4100       +0.0590
recall@10             0.0354        0.0428       +0.0074
ndcg@10               0.3590        0.4142       +0.0552

Significance (paired over queries, bootstrap 95% CI + sign test)
Metric            mean d                95% CI   p(sign)          winner
precision        +0.0590    [+0.0425, +0.0755]    0.0000      B (Hybrid)
recall           +0.0074    [+0.0052, +0.0096]    0.0000      B (Hybrid)
ndcg             +0.0552    [+0.0410, +0.0693]    0.0000      B (Hybrid)

VERDICT: B (Hybrid) wins on NDCG@10 (delta +0.0552, CI excludes 0).
```

**Reading the result:** the Hybrid recommender's price-proximity + brand-match
re-ranking gives a **statistically significant** lift on all three metrics — the
95% CIs are entirely above zero and the sign-test p-values round to 0.0000.
Recall is small in absolute terms because of the ~10% recall ceiling explained
in §3.2; what matters is the *relative, significant* improvement. Re-run any
time with `python -m src.evaluate` (numbers are deterministic given the seed).

---

## 8. Explanations (`explain.py`)

`Explainer` first computes **verified facts** comparing the query and
recommended product (same subcategory? same brand? shared tags? similar price?),
then phrases them. The default phrasing is a fast **template** ("Recommended
'AudioPeak Pro Headphones' because same product type (headphones); same brand
(AudioPeak); shared 'noise-cancelling', 'wireless' tags; similar price").

If `ANTHROPIC_API_KEY` is set **and** the `anthropic` SDK is installed,
`explain_with_llm` asks an LLM to rephrase **only those verified facts** — so it
can't hallucinate a relationship that doesn't exist. **The app runs fully
without any key**; the LLM path is strictly additive and falls back to the
template on any error.

---

## 9. REST API (`app.py`)

| Method & path | Params | Returns |
|---|---|---|
| `GET /` | — | the web UI |
| `GET /api/products` | `n` | sample of products for the picker |
| `GET /api/recommend` | `product_id`, `k`, `model=content\|hybrid` | recommendations + per-item explanation |
| `GET /api/semantic` | `q`, `k` | semantic search hits + active backend |
| `GET /api/explain` | `product_id`, `rec_id`, `llm=0\|1` | explanation + verified facts |
| `GET /api/evaluate` | `k` | full metrics table (JSON + plain-text report) |

The **web UI** (`templates/index.html`, plain HTML/JS, no build step) has three
tabs: pick a product → see recommendations (with image-placeholder tiles,
scores, and explanations), a semantic search box, and an evaluation viewer.

---

## 10. Setup & run

```bash
# 0. (recommended) create a virtual environment
python -m venv .venv
# Windows:  .venv\Scripts\activate     |  macOS/Linux:  source .venv/bin/activate

# 1. install dependencies
pip install -r requirements.txt

# 2. ONE documented command sequence (run from the ecom_recommender/ directory):
python -m src.data_gen        # generate catalog + ground-truth labels
python -m src.evaluate        # run offline A/B evaluation, print the metrics table
python -m pytest -q           # run the test suite
python -m src.app             # start the API + UI at http://127.0.0.1:5000
```

> Run everything from inside the `ecom_recommender/` folder so the `src` package
> resolves (`python -m src.<module>`). The first semantic call downloads the
> ~90 MB MiniLM model once and caches it.

Optional LLM explanations:

```bash
# Windows PowerShell
$env:ANTHROPIC_API_KEY="sk-..."; pip install anthropic; python -m src.app
```

### Using the web UI

- **Open `http://127.0.0.1:5000` in your browser** — do **not** double-click
  `templates/index.html`. Opening the file directly (a `file://` URL) means the
  browser has no backend to call, so the product list is empty and searches
  return nothing. The page only works when served by the Flask app.
- The **Recommendations** tab is a *picker*: use the 🔎 filter box to find a
  product by name/brand/category, select it, then click **Recommend**.
- The **Semantic Search** tab is the free-text box (press Enter to search), e.g.
  `comfortable waterproof hiking gear`.

### Troubleshooting ("I can't search / I get no results")

| Symptom | Cause | Fix |
|---|---|---|
| Empty dropdown, blank page, searches do nothing | Opened the `.html` file directly (`file://`) | Go to `http://127.0.0.1:5000` instead |
| Page won't load right after `python -m src.app` | Server builds embeddings for 5,200 products at startup (~30–60 s on CPU) | Wait for the `* Running on http://127.0.0.1:5000` line, then load the page |
| Edited `templates/index.html` but the UI didn't change | Jinja caches the template when `debug=off` | Restart the server (`Ctrl-C` then `python -m src.app`) |
| Banner says "Cannot reach the API" | Backend not running / wrong URL | Start the server and use the `127.0.0.1:5000` URL |

The UI now shows a clear status banner for every error/empty case instead of
failing silently, so these are self-diagnosing.

---

## 11. Tests (`tests/`)

`python -m pytest -q` → **23 tests**:

- `test_features.py` — feature matrix shapes, fit/transform contract, that the
  weight knobs actually change the representation, finiteness.
- `test_recommender.py` — returns exactly k items, **excludes the query item**,
  near-identical products rank first, sorted scores, error cases.
- `test_evaluate.py` — precision/recall/NDCG on **hand-computed fixtures**,
  bootstrap CI brackets the mean, sign-test edge cases.
- `test_semantic_explain.py` — semantic search returns k and surfaces the right
  items, explainer extracts correct shared facts.

---

## 12. Limitations (be upfront about these)

- **Synthetic data.** The catalog and relevance labels are generated by rule, so
  metrics measure how well a model recovers *that rule*, not real shopper
  behaviour. Replace `data/` with a real catalog + human/behavioural labels to
  get business-meaningful numbers.
- **Offline evaluation only.** The "A/B test" is a simulation on fixed labels.
  Real A/B testing needs live traffic, randomisation, guardrail metrics, and a
  proper sequential/power analysis.
- **Rule-derived ground truth** biases toward models that use the same signals
  (subcategory/tags/price) the rule uses — a known evaluation circularity.
- **Recall ceiling** (~10% at k=10) is an artifact of large relevant sets; treat
  precision@k and NDCG@k as the headline metrics here.
- **Generic embeddings** are not fine-tuned to this catalog (§6).
- **In-memory, single-process** server: models are rebuilt on startup and the
  catalog is small enough to brute-force; a production system would persist the
  FAISS index and shard/scale the service.

---

## 13. Project layout

```
ecom_recommender/
  data/products.csv            generated catalog (5,200 products)
  data/relevance_labels.csv    generated ground truth (200 queries)
  src/config.py                all tunable config (weights, k, paths, label rules)
  src/data_gen.py              synthetic catalog + label generator
  src/features.py              FeatureBuilder (TF-IDF + one-hot + price, weighted)
  src/recommender.py           Recommender ABC, ContentRecommender, HybridRecommender
  src/semantic.py              SemanticRecommender (MiniLM + FAISS, with fallback)
  src/evaluate.py              metrics + bootstrap A/B comparison + report
  src/explain.py              Explainer (template default, optional LLM)
  src/app.py                   Flask API + serves the UI
  templates/index.html         plain HTML/JS web interface (no build step)
  tests/                       pytest suite (23 tests)
  requirements.txt
  .gitignore
  README.md
```
