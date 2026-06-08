"""
Synthetic catalog + ground-truth generator.

Why synthetic data?
-------------------
Real e-commerce catalogs are proprietary and messy. To build a *defensible*
evaluation we need ground-truth relevance labels, which real catalogs rarely
ship with. So we generate an internally-consistent catalog where the "true"
relationships are known by construction, then derive labels from those same
rules. This makes every reported metric traceable to an explicit definition of
relevance (documented in the README).

Internal consistency
--------------------
Products are drawn from a hand-built taxonomy: each subcategory belongs to
exactly one category, ships from a realistic brand pool, uses plausible
materials/colours, sits in a sensible price band, and gets a templated but
varied description. A "running shoe" is therefore always fashion/footwear with
an athletic brand and an athletic price band -- never a $4 ceramic vase.

Run:
    python -m src.data_gen
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import CONFIG, PRODUCTS_CSV, RELEVANCE_CSV, DATA_DIR


# ---------------------------------------------------------------------------
# Taxonomy: the single source of truth for what a "consistent" product is.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SubcatSpec:
    category: str
    brands: tuple
    colors: tuple
    materials: tuple
    tags: tuple
    price_range: tuple          # (low, high) inclusive
    name_templates: tuple       # use {brand} {adj} placeholders
    adjectives: tuple
    desc_templates: tuple       # sentence templates


# Shared brand pools keep things realistic across related subcategories.
_ELEC_AUDIO = ("Sonance", "AudioPeak", "BassForge", "ClearWave", "Nuvio")
_ELEC_COMPUTE = ("Lenith", "Aceron", "Dellix", "MetaByte", "CoreNova")
_ELEC_MOBILE = ("Pixonic", "Galvon", "Aurora", "Nexis", "Voxel")
_FASHION_ATHLETIC = ("Stride", "PaceLab", "Velocita", "RunForm", "AeroFit")
_FASHION_CASUAL = ("Urbanly", "ThreadCo", "NorthLane", "Mavenly", "Loomis")
_HOME_BRANDS = ("Hearthly", "Lumenoir", "CasaVera", "Nestwell", "Terraform")


TAXONOMY: dict[str, SubcatSpec] = {
    # ---------------- electronics ----------------
    "headphones": SubcatSpec(
        category="electronics",
        brands=_ELEC_AUDIO,
        colors=("black", "white", "navy", "silver", "rose gold"),
        materials=("plastic", "aluminium", "leatherette"),
        tags=("wireless", "noise-cancelling", "bluetooth", "over-ear", "hi-fi", "travel"),
        price_range=(40, 420),
        name_templates=("{brand} {adj} Headphones", "{brand} {adj} Wireless Headphones"),
        adjectives=("Studio", "Pro", "Air", "Pulse", "Quiet", "Elite"),
        desc_templates=(
            "Immersive {adj_l} headphones with active noise-cancelling and {hours}-hour battery life.",
            "Over-ear {adj_l} headphones tuned for hi-fi audio and all-day comfort.",
        ),
    ),
    "speakers": SubcatSpec(
        category="electronics",
        brands=_ELEC_AUDIO,
        colors=("black", "charcoal", "white", "teal"),
        materials=("plastic", "fabric", "aluminium"),
        tags=("wireless", "bluetooth", "portable", "waterproof", "stereo", "smart"),
        price_range=(25, 350),
        name_templates=("{brand} {adj} Speaker", "{brand} {adj} Portable Speaker"),
        adjectives=("Boom", "Wave", "Go", "Room", "Mini", "Max"),
        desc_templates=(
            "Portable {adj_l} bluetooth speaker with waterproof housing and rich stereo sound.",
            "Compact {adj_l} smart speaker delivering room-filling audio from a tiny footprint.",
        ),
    ),
    "laptops": SubcatSpec(
        category="electronics",
        brands=_ELEC_COMPUTE,
        colors=("silver", "space grey", "black"),
        materials=("aluminium", "magnesium alloy"),
        tags=("ultrabook", "lightweight", "productivity", "gaming", "long-battery", "touchscreen"),
        price_range=(450, 2400),
        name_templates=("{brand} {adj} Laptop", "{brand} {adj} {num}\" Laptop"),
        adjectives=("Book", "Edge", "Flux", "Studio", "Force", "Slate"),
        desc_templates=(
            "Lightweight {adj_l} ultrabook with a crisp display and all-day battery for productivity.",
            "Powerful {adj_l} laptop built for gaming and creative workloads.",
        ),
    ),
    "smartphones": SubcatSpec(
        category="electronics",
        brands=_ELEC_MOBILE,
        colors=("black", "white", "blue", "green", "purple"),
        materials=("glass", "aluminium", "titanium"),
        tags=("5g", "oled", "dual-camera", "fast-charging", "flagship", "compact"),
        price_range=(180, 1500),
        name_templates=("{brand} {adj} Phone", "{brand} {adj} {num} Smartphone"),
        adjectives=("One", "Ultra", "Lite", "Pro", "Neo", "X"),
        desc_templates=(
            "Flagship {adj_l} smartphone with an OLED display, dual camera and fast charging.",
            "Compact {adj_l} 5G phone balancing performance and battery life.",
        ),
    ),
    "smartwatches": SubcatSpec(
        category="electronics",
        brands=_ELEC_MOBILE,
        colors=("black", "silver", "rose gold", "graphite"),
        materials=("aluminium", "stainless steel", "silicone"),
        tags=("fitness", "heart-rate", "gps", "waterproof", "amoled", "sleep-tracking"),
        price_range=(60, 600),
        name_templates=("{brand} {adj} Watch", "{brand} {adj} Smartwatch"),
        adjectives=("Fit", "Active", "Pulse", "Sport", "Vita", "Trail"),
        desc_templates=(
            "Fitness {adj_l} smartwatch with GPS, heart-rate and waterproof design.",
            "Sleek {adj_l} smartwatch tracking workouts, sleep and notifications on an AMOLED screen.",
        ),
    ),
    "cameras": SubcatSpec(
        category="electronics",
        brands=("Optura", "Lumix", "Vantar", "ClearWave", "Nuvio"),
        colors=("black", "silver"),
        materials=("magnesium alloy", "plastic"),
        tags=("mirrorless", "4k", "stabilised", "compact", "vlogging", "interchangeable-lens"),
        price_range=(220, 2200),
        name_templates=("{brand} {adj} Camera", "{brand} {adj} Mirrorless Camera"),
        adjectives=("Shot", "View", "Capture", "Frame", "Vlog", "Pro"),
        desc_templates=(
            "Compact {adj_l} mirrorless camera with 4K video and in-body stabilisation.",
            "Versatile {adj_l} camera for vlogging with interchangeable lenses.",
        ),
    ),
    # ---------------- fashion ----------------
    "running_shoes": SubcatSpec(
        category="fashion",
        brands=_FASHION_ATHLETIC,
        colors=("black", "white", "red", "blue", "neon green"),
        materials=("mesh", "knit", "synthetic"),
        tags=("running", "lightweight", "cushioned", "breathable", "athletic", "marathon"),
        price_range=(45, 220),
        name_templates=("{brand} {adj} Running Shoe", "{brand} {adj} Runner"),
        adjectives=("Cloud", "Glide", "Sprint", "Tempo", "Bolt", "Trail"),
        desc_templates=(
            "Lightweight {adj_l} running shoe with cushioned, breathable mesh for long miles.",
            "Responsive {adj_l} runner engineered for marathon training and daily jogs.",
        ),
    ),
    "sneakers": SubcatSpec(
        category="fashion",
        brands=_FASHION_CASUAL + ("Stride",),
        colors=("white", "black", "beige", "grey", "olive"),
        materials=("leather", "canvas", "suede"),
        tags=("casual", "streetwear", "everyday", "retro", "lifestyle", "comfortable"),
        price_range=(35, 180),
        name_templates=("{brand} {adj} Sneaker", "{brand} {adj} Low-Top"),
        adjectives=("Court", "Retro", "Classic", "Street", "Loft", "Daily"),
        desc_templates=(
            "Casual {adj_l} sneaker in soft leather for comfortable everyday streetwear.",
            "Retro {adj_l} low-top sneaker pairing canvas uppers with a cushioned sole.",
        ),
    ),
    "jackets": SubcatSpec(
        category="fashion",
        brands=_FASHION_CASUAL + ("AeroFit",),
        colors=("black", "navy", "olive", "tan", "grey"),
        materials=("nylon", "cotton", "wool", "polyester"),
        tags=("waterproof", "insulated", "outdoor", "windproof", "lightweight", "winter"),
        price_range=(50, 380),
        name_templates=("{brand} {adj} Jacket", "{brand} {adj} Parka"),
        adjectives=("Storm", "Summit", "Urban", "Alpine", "Drift", "Field"),
        desc_templates=(
            "Waterproof {adj_l} jacket with insulated lining for cold, wet outdoor days.",
            "Lightweight {adj_l} windproof jacket that packs down for travel.",
        ),
    ),
    "jeans": SubcatSpec(
        category="fashion",
        brands=_FASHION_CASUAL,
        colors=("indigo", "black", "light wash", "grey"),
        materials=("denim", "stretch denim"),
        tags=("slim-fit", "stretch", "casual", "everyday", "tapered", "straight"),
        price_range=(30, 160),
        name_templates=("{brand} {adj} Jeans", "{brand} {adj} Denim"),
        adjectives=("Slim", "Tapered", "Classic", "Flex", "Straight", "Vintage"),
        desc_templates=(
            "Slim-fit {adj_l} jeans in stretch denim for all-day comfort.",
            "Classic {adj_l} straight-leg denim that pairs with everything.",
        ),
    ),
    "handbags": SubcatSpec(
        category="fashion",
        brands=("Mavenly", "Loomis", "Urbanly", "Beleza", "ThreadCo"),
        colors=("black", "tan", "burgundy", "cream", "navy"),
        materials=("leather", "vegan leather", "canvas"),
        tags=("tote", "crossbody", "everyday", "elegant", "spacious", "minimal"),
        price_range=(40, 450),
        name_templates=("{brand} {adj} Handbag", "{brand} {adj} Tote"),
        adjectives=("Luxe", "Daily", "Metro", "Soft", "Capsule", "Heritage"),
        desc_templates=(
            "Elegant {adj_l} leather tote with a spacious interior for everyday use.",
            "Minimal {adj_l} crossbody bag in soft leather with adjustable strap.",
        ),
    ),
    "sunglasses": SubcatSpec(
        category="fashion",
        brands=("Solhaus", "Mavenly", "Urbanly", "Vantar", "Beleza"),
        colors=("black", "tortoise", "gold", "silver", "brown"),
        materials=("acetate", "metal", "polycarbonate"),
        tags=("polarised", "uv-protection", "lightweight", "retro", "aviator", "unisex"),
        price_range=(20, 260),
        name_templates=("{brand} {adj} Sunglasses", "{brand} {adj} Shades"),
        adjectives=("Aviator", "Retro", "Coast", "Vista", "Solo", "Beam"),
        desc_templates=(
            "Polarised {adj_l} sunglasses with full UV protection and a lightweight frame.",
            "Retro {adj_l} aviator shades in durable acetate for everyday wear.",
        ),
    ),
    # ---------------- home_decor ----------------
    "table_lamps": SubcatSpec(
        category="home_decor",
        brands=_HOME_BRANDS,
        colors=("brass", "black", "white", "walnut", "sage"),
        materials=("metal", "ceramic", "wood", "glass"),
        tags=("ambient", "bedside", "dimmable", "modern", "warm-light", "accent"),
        price_range=(20, 220),
        name_templates=("{brand} {adj} Table Lamp", "{brand} {adj} Lamp"),
        adjectives=("Glow", "Aura", "Nordic", "Halo", "Lumen", "Dusk"),
        desc_templates=(
            "Dimmable {adj_l} table lamp casting warm ambient light for bedside or desk.",
            "Modern {adj_l} accent lamp with a ceramic base and linen shade.",
        ),
    ),
    "throw_pillows": SubcatSpec(
        category="home_decor",
        brands=_HOME_BRANDS,
        colors=("ivory", "mustard", "teal", "blush", "charcoal"),
        materials=("cotton", "linen", "velvet", "wool"),
        tags=("decorative", "soft", "cushion", "accent", "cozy", "removable-cover"),
        price_range=(12, 90),
        name_templates=("{brand} {adj} Throw Pillow", "{brand} {adj} Cushion"),
        adjectives=("Cozy", "Boho", "Velvet", "Linen", "Hygge", "Tuft"),
        desc_templates=(
            "Soft {adj_l} velvet throw pillow with a removable cover for cozy accent styling.",
            "Decorative {adj_l} cushion in textured linen to layer on sofas and beds.",
        ),
    ),
    "rugs": SubcatSpec(
        category="home_decor",
        brands=_HOME_BRANDS,
        colors=("grey", "ivory", "rust", "navy", "multicolour"),
        materials=("wool", "jute", "cotton", "polypropylene"),
        tags=("area-rug", "soft", "woven", "geometric", "living-room", "non-slip"),
        price_range=(40, 600),
        name_templates=("{brand} {adj} Area Rug", "{brand} {adj} Rug"),
        adjectives=("Loom", "Mesa", "Atlas", "Saffron", "Dune", "Weave"),
        desc_templates=(
            "Hand-woven {adj_l} wool area rug with a geometric pattern for the living room.",
            "Soft {adj_l} jute rug with a non-slip backing for high-traffic spaces.",
        ),
    ),
    "vases": SubcatSpec(
        category="home_decor",
        brands=_HOME_BRANDS,
        colors=("white", "terracotta", "sage", "matte black", "cream"),
        materials=("ceramic", "glass", "stoneware"),
        tags=("decorative", "minimal", "centerpiece", "handmade", "matte", "tabletop"),
        price_range=(10, 140),
        name_templates=("{brand} {adj} Vase", "{brand} {adj} Ceramic Vase"),
        adjectives=("Bloom", "Terra", "Form", "Pebble", "Clay", "Arc"),
        desc_templates=(
            "Handmade {adj_l} ceramic vase with a matte finish as a minimal centerpiece.",
            "Sculptural {adj_l} stoneware vase to anchor a tabletop arrangement.",
        ),
    ),
    "wall_art": SubcatSpec(
        category="home_decor",
        brands=("Lumenoir", "CasaVera", "Galeria", "Nestwell", "Terraform"),
        colors=("multicolour", "black and white", "earth tones", "pastel"),
        materials=("canvas", "framed print", "paper"),
        tags=("abstract", "framed", "modern", "gallery", "statement", "minimal"),
        price_range=(18, 320),
        name_templates=("{brand} {adj} Wall Art", "{brand} {adj} Framed Print"),
        adjectives=("Abstract", "Coastal", "Mono", "Botanical", "Horizon", "Studio"),
        desc_templates=(
            "Framed {adj_l} abstract print that makes a modern gallery-wall statement.",
            "Minimal {adj_l} canvas wall art in soft earth tones for living spaces.",
        ),
    ),
    "candles": SubcatSpec(
        category="home_decor",
        brands=_HOME_BRANDS + ("Aurelia",),
        colors=("cream", "amber", "sage", "white"),
        materials=("soy wax", "beeswax", "coconut wax"),
        tags=("scented", "aromatherapy", "soy", "long-burning", "relaxing", "gift"),
        price_range=(8, 70),
        name_templates=("{brand} {adj} Candle", "{brand} {adj} Scented Candle"),
        adjectives=("Calm", "Ember", "Grove", "Linen", "Dusk", "Bloom"),
        desc_templates=(
            "Long-burning {adj_l} soy candle with a relaxing aromatherapy scent.",
            "Hand-poured {adj_l} scented candle in a reusable glass vessel, a perfect gift.",
        ),
    ),
}


def _sentence(spec: SubcatSpec, adj: str, rng: random.Random) -> str:
    tmpl = rng.choice(spec.desc_templates)
    return tmpl.format(adj_l=adj.lower(), hours=rng.choice((20, 30, 40, 50)))


def generate_catalog(cfg=CONFIG) -> pd.DataFrame:
    """Build a synthetic but internally-consistent product catalog."""
    rng = random.Random(cfg.random_seed)
    np_rng = np.random.default_rng(cfg.random_seed)

    subcats = list(TAXONOMY.keys())
    rows: list[dict] = []

    # Distribute products roughly evenly across subcategories.
    per_subcat = cfg.n_products // len(subcats) + 1

    pid = 0
    for subcat in subcats:
        spec = TAXONOMY[subcat]
        for _ in range(per_subcat):
            if pid >= cfg.n_products:
                break
            brand = rng.choice(spec.brands)
            adj = rng.choice(spec.adjectives)
            color = rng.choice(spec.colors)
            material = rng.choice(spec.materials)

            # 2-4 tags drawn from the subcategory's tag pool (consistent set).
            n_tags = rng.randint(2, min(4, len(spec.tags)))
            tags = sorted(rng.sample(spec.tags, n_tags))

            low, high = spec.price_range
            # Log-uniform-ish price within the band, rounded to .99 pricing.
            price = float(np_rng.uniform(low, high))
            price = round(price) - 0.01

            name = rng.choice(spec.name_templates).format(
                brand=brand,
                adj=adj,
                num=rng.choice((13, 14, 15, 16)),
            )

            rows.append(
                {
                    "id": pid,
                    "name": name,
                    "category": spec.category,
                    "subcategory": subcat,
                    "brand": brand,
                    "price": price,
                    "color": color,
                    "material": material,
                    "description": _sentence(spec, adj, rng),
                    # Store tags as a pipe-joined string for CSV friendliness.
                    "tags": "|".join(tags),
                }
            )
            pid += 1

    df = pd.DataFrame(rows)
    # Shuffle so ids are not grouped by subcategory (more realistic indexing).
    df = df.sample(frac=1.0, random_state=cfg.random_seed).reset_index(drop=True)
    df["id"] = df.index  # reassign contiguous ids after shuffle
    return df


def _tag_set(tag_str: str) -> set[str]:
    return set(t for t in str(tag_str).split("|") if t)


def build_relevance_labels(df: pd.DataFrame, cfg=CONFIG) -> pd.DataFrame:
    """
    Construct ground-truth relevance labels.

    Labelling rule (documented in README): for each sampled query product q,
    catalog product c (c != q) is RELEVANT iff
        (1) c.subcategory == q.subcategory          (same product type)
        (2) |c.tags ∩ q.tags| >= min_shared_tags    (shared attributes)
        (3) c.price within +/- price_band of q.price (comparable price tier)

    This mirrors how a shopper judges "similar product worth considering" and
    is intentionally stricter than category-only matching, so precision/recall
    actually discriminate between models.
    """
    rng = random.Random(cfg.random_seed)
    query_ids = rng.sample(list(df["id"]), cfg.n_query_labels)

    # Pre-index by subcategory for speed.
    by_subcat: dict[str, pd.DataFrame] = {
        sc: g for sc, g in df.groupby("subcategory")
    }
    tags_lookup = {row.id: _tag_set(row.tags) for row in df.itertuples()}

    records: list[dict] = []
    for qid in query_ids:
        q = df.loc[df["id"] == qid].iloc[0]
        q_tags = tags_lookup[qid]
        lo = q["price"] * (1 - cfg.price_band)
        hi = q["price"] * (1 + cfg.price_band)

        candidates = by_subcat[q["subcategory"]]
        relevant: list[int] = []
        for c in candidates.itertuples():
            if c.id == qid:
                continue
            if not (lo <= c.price <= hi):
                continue
            if len(q_tags & tags_lookup[c.id]) < cfg.min_shared_tags:
                continue
            relevant.append(int(c.id))

        records.append(
            {
                "query_id": int(qid),
                "relevant_ids": "|".join(map(str, sorted(relevant))),
                "n_relevant": len(relevant),
            }
        )

    return pd.DataFrame(records)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cfg = CONFIG

    print(f"Generating {cfg.n_products} products across {len(TAXONOMY)} subcategories...")
    catalog = generate_catalog(cfg)
    catalog.to_csv(PRODUCTS_CSV, index=False)
    print(f"  -> wrote {PRODUCTS_CSV} ({len(catalog)} rows)")

    print(f"Building relevance labels for {cfg.n_query_labels} query products...")
    labels = build_relevance_labels(catalog, cfg)
    labels.to_csv(RELEVANCE_CSV, index=False)
    usable = (labels["n_relevant"] > 0).sum()
    print(f"  -> wrote {RELEVANCE_CSV} ({len(labels)} queries, {usable} with >=1 relevant)")
    print(f"  -> avg relevant per query: {labels['n_relevant'].mean():.1f}")


if __name__ == "__main__":
    main()
