"""Feature functions extracted from original notebook cells 153, 154, 156, 178, 230, 245 and 248."""
import math
import re
import unicodedata
from collections import Counter, defaultdict
import numpy as np

V5_FIELDS = ["title", "store", "features", "description"]
N_TEST = 19858

TOKEN_RE = re.compile(
    r"[a-z0-9]+(?:[.-][a-z0-9]+)*"
)

NUMBER_RE = re.compile(
    r"(?<![a-z0-9])\d+(?:\.\d+)?(?![a-z0-9])"
)

UNIT_ALIASES = {
    "gb": "gb",
    "tb": "tb",
    "mb": "mb",
    "ml": "ml",
    "liter": "l",
    "liters": "l",
    "litre": "l",
    "litres": "l",
    "l": "l",
    "kg": "kg",
    "g": "g",
    "mg": "mg",
    "lb": "lb",
    "lbs": "lb",
    "oz": "oz",
    "mm": "mm",
    "cm": "cm",
    "inch": "in",
    "inches": "in",
    "in": "in",
    "ft": "ft",
    "mah": "mah",
    "ah": "ah",
    "w": "w",
    "kw": "kw",
    "v": "v",
    "hz": "hz",
    "khz": "khz",
    "mhz": "mhz",
    "ghz": "ghz",
    "mp": "mp",
    "count": "count",
    "pack": "pack",
    "pcs": "pcs"
}

unit_pattern = "|".join(
    sorted(
        map(re.escape, UNIT_ALIASES),
        key=len,
        reverse=True
    )
)

UNIT_RE = re.compile(
    rf"(?<![a-z0-9])"
    rf"(\d+(?:\.\d+)?)"
    rf"\s*[-]?\s*"
    rf"({unit_pattern})"
    rf"(?![a-z0-9])"
)

IDENTIFIER_RE = re.compile(
    r"\b[a-z0-9][a-z0-9-]{2,}[a-z0-9]\b"
)

def v5_normalize(text):

    text = unicodedata.normalize(
        "NFKC",
        str(text or "")
    ).lower()

    text = re.sub(
        r"(?<=\d),(?=\d{3}\b)",
        "",
        text
    )

    return text

def v5_number(value):

    value = str(value)

    if "." in value:
        value = value.rstrip("0").rstrip(".")

    return value.lstrip("0") or "0"

def v5_extract(text):

    text = v5_normalize(text)

    tokens = TOKEN_RE.findall(text)

    numbers = {
        v5_number(x)
        for x in NUMBER_RE.findall(text)
    }

    units = {
        (
            v5_number(number),
            UNIT_ALIASES[unit]
        )
        for number, unit in UNIT_RE.findall(text)
    }

    identifiers = {
        x.replace("-", "")
        for x in IDENTIFIER_RE.findall(text)
        if any(c.isalpha() for c in x)
        and any(c.isdigit() for c in x)
        and UNIT_RE.fullmatch(x) is None
    }

    bigrams = set(
        zip(tokens, tokens[1:])
    )

    trigrams = set(
        zip(
            tokens,
            tokens[1:],
            tokens[2:]
        )
    )

    return {
        "tokens": set(tokens),
        "numbers": numbers,
        "units": units,
        "identifiers": identifiers,
        "bigrams": bigrams,
        "trigrams": trigrams
    }

def v5_ratio(a, b):
    return a / b if b else 0.0

def v5_match(q, p):
    n = len(q & p)

    return [
        n,
        v5_ratio(n, len(q)),
        v5_ratio(n, len(p)),
        v5_ratio(n, len(q | p))
    ]

def v5_pair_features(qi, pi):

    q = v5_query_attrs[qi]
    p = v5_product_attrs[pi]

    f = []

    # A. 숫자 일치: 4개
    f.extend(
        v5_match(q["numbers"], p["numbers"])
    )

    # B. 숫자 + 단위: 6개
    f.extend(
        v5_match(q["units"], p["units"])
    )

    qu = defaultdict(set)
    pu = defaultdict(set)

    for number, unit in q["units"]:
        qu[unit].add(number)

    for number, unit in p["units"]:
        pu[unit].add(number)

    shared_units = qu.keys() & pu.keys()

    conflicts = sum(
        qu[u].isdisjoint(pu[u])
        for u in shared_units
    )

    f.extend([
        len(shared_units),
        conflicts
    ])

    # C. 모델 번호: 4개
    f.extend(
        v5_match(
            q["identifiers"],
            p["identifiers"]
        )
    )

    # D. 희귀 단어 및 IDF: 6개
    shared = q["tokens"] & p["tokens"]

    weights = [
        v5_idf.get(t, v5_default_idf)
        for t in shared
    ]

    q_weight = sum(
        v5_idf.get(t, v5_default_idf)
        for t in q["tokens"]
    )

    p_weight = sum(
        v5_idf.get(t, v5_default_idf)
        for t in p["tokens"]
    )

    shared_weight = sum(weights)

    f.extend([
        shared_weight,
        v5_ratio(shared_weight, q_weight),
        v5_ratio(shared_weight, p_weight),
        max(weights, default=0.0),
        v5_ratio(shared_weight, len(shared)),
        sum(w >= 6.0 for w in weights)
    ])

    # E. 구문 일치: 6개
    for key in ["bigrams", "trigrams"]:

        n = len(q[key] & p[key])

        f.extend([
            n,
            v5_ratio(n, len(q[key])),
            v5_ratio(n, len(p[key]))
        ])

    # F. 개별 리뷰 일치: 8개
    review_scores = []
    numeric_hits = 0
    unit_hits = 0
    identifier_hits = 0

    for r in v5_individual_attrs[qi]:

        overlap = len(
            r["tokens"] & p["tokens"]
        )

        review_scores.append(
            v5_ratio(
                overlap,
                len(r["tokens"])
            )
        )

        numeric_hits += bool(
            r["numbers"] & p["numbers"]
        )

        unit_hits += bool(
            r["units"] & p["units"]
        )

        identifier_hits += bool(
            r["identifiers"] & p["identifiers"]
        )

    mean_score = sum(review_scores) / 5

    std_score = (
        sum(
            (s - mean_score)**2
            for s in review_scores
        ) / 5
    )**0.5

    f.extend([
        mean_score,
        max(review_scores),
        min(review_scores),
        std_score,
        sum(s >= 0.2 for s in review_scores),
        numeric_hits,
        unit_hits,
        identifier_hits
    ])

    # G. 필드별 속성 일치: 16개
    for field in V5_FIELDS:

        a = v5_field_attrs[field][pi]

        for key in [
            "tokens",
            "numbers",
            "units",
            "identifiers"
        ]:

            f.append(
                v5_ratio(
                    len(q[key] & a[key]),
                    len(q[key])
                )
            )

    return np.asarray(f, dtype=np.float32)

def make_ce_features_v6(logits):

    logits = np.asarray(
        logits,
        dtype=np.float32
    )

    n = len(logits)

    assert n == 100
    assert np.isfinite(logits).all()

    # CE 순위
    order = np.argsort(
        -logits,
        kind="stable"
    )

    sorted_logits = logits[order]

    ce_rank = np.empty(
        n,
        dtype=np.float32
    )

    ce_rank[order] = np.arange(
        1, n + 1,
        dtype=np.float32
    )

    # 기존 LTR + Hybrid 순위
    base_rank = np.arange(
        1, n + 1,
        dtype=np.float32
    )

    mean = float(logits.mean())
    std = float(logits.std())

    top_score = float(sorted_logits[0])
    top10_score = float(sorted_logits[9])
    min_score = float(sorted_logits[-1])

    zscore = (
        logits - mean
    ) / (std + 1e-8)

    minmax = (
        logits - min_score
    ) / (top_score - min_score + 1e-8)

    gap_1_2 = (
        sorted_logits[0]
        - sorted_logits[1]
    )

    gap_1_10 = (
        sorted_logits[0]
        - sorted_logits[9]
    )

    rank_difference = (
        base_rank - ce_rank
    )

    rank_agreement = (
        1.0
        - np.abs(rank_difference) / (n - 1)
    )

    features = np.column_stack([

        logits,

        zscore,

        minmax,

        ce_rank,

        1.0 / ce_rank,

        1.0 - (ce_rank - 1) / (n - 1),

        top_score - logits,

        logits - top10_score,

        np.full(n, gap_1_2),

        np.full(n, gap_1_10),

        np.full(n, std),

        np.full(n, mean),

        base_rank,

        rank_difference,

        rank_agreement

    ]).astype(np.float32)

    assert features.shape == (100, 15)
    assert np.isfinite(features).all()

    return features

def v7_zscore(a):

    a = np.asarray(a, dtype=np.float64)

    return (
        (a - a.mean(axis=1, keepdims=True))
        / (a.std(axis=1, keepdims=True) + 1e-8)
    )

def v7_minmax(a):

    a = np.asarray(a, dtype=np.float64)

    lo = a.min(axis=1, keepdims=True)
    hi = a.max(axis=1, keepdims=True)

    return (a - lo) / (hi - lo + 1e-8)

def v7_ranks(a):

    order = np.argsort(
        -a, axis=1, kind="stable"
    )

    ranks = np.empty_like(order)

    np.put_along_axis(
        ranks,
        order,
        np.broadcast_to(
            np.arange(1, a.shape[1]+1),
            order.shape
        ),
        axis=1
    )

    return ranks

def make_v7_features(X_base, b, r):

    b = np.asarray(b, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)

    assert b.shape == r.shape
    assert b.shape[1] == 100

    n, k = b.shape

    assert X_base.shape == (n*k, 171)

    bz = v7_zscore(b)
    rz = v7_zscore(r)

    bm = v7_minmax(b)
    rm = v7_minmax(r)

    br = v7_ranks(b)
    rr = v7_ranks(r)

    bs = np.sort(b, axis=1)[:, ::-1]
    rs = np.sort(r, axis=1)[:, ::-1]

    def broadcast(x):
        return np.broadcast_to(
            x.reshape(n, 1),
            (n, k)
        )

    cols = []
    names = []

    def add(name, value):

        value = np.asarray(value)

        assert value.shape == (n, k)

        cols.append(value.reshape(-1))
        names.append(name)

    # --------------------------------------
    # A. RoBERTa features: 12
    # --------------------------------------

    add("rob_logit", r)
    add("rob_zscore", rz)
    add("rob_minmax", rm)
    add("rob_rank", rr)
    add("rob_reciprocal_rank", 1/rr)
    add("rob_rank_percentile", 1-(rr-1)/(k-1))

    add("rob_distance_top1", rs[:, :1]-r)
    add("rob_distance_top10", rs[:, 9:10]-r)

    add("rob_gap_1_2", broadcast(rs[:, 0]-rs[:, 1]))
    add("rob_gap_1_10", broadcast(rs[:, 0]-rs[:, 9]))

    add("rob_mean", broadcast(r.mean(axis=1)))
    add("rob_std", broadcast(r.std(axis=1)))

    # --------------------------------------
    # B. Cross-encoder agreement: 12
    # --------------------------------------

    add("ce_z_mean", (bz+rz)/2)
    add("ce_z_max", np.maximum(bz, rz))
    add("ce_z_min", np.minimum(bz, rz))

    add("ce_z_difference", bz-rz)
    add("ce_z_abs_difference", np.abs(bz-rz))

    add("ce_minmax_mean", (bm+rm)/2)

    add("ce_rank_mean", (br+rr)/2)
    add("ce_rank_best", np.minimum(br, rr))
    add("ce_rank_worst", np.maximum(br, rr))
    add("ce_rank_difference", np.abs(br-rr))

    add("ce_top10_agreement", (br<=10)&(rr<=10))
    add("ce_rrf", 1/(30+br)+1/(30+rr))

    # --------------------------------------
    # C. Query confidence: 8
    # --------------------------------------

    corr = (bz*rz).mean(axis=1)

    overlap10 = (
        (br<=10)&(rr<=10)
    ).sum(axis=1)/10

    overlap20 = (
        (br<=20)&(rr<=20)
    ).sum(axis=1)/20

    add("ce_score_correlation", broadcast(corr))
    add("ce_top10_overlap", broadcast(overlap10))
    add("ce_top20_overlap", broadcast(overlap20))

    add(
        "ce_top1_agreement",
        broadcast(
            b.argmax(axis=1)==r.argmax(axis=1)
        )
    )

    add(
        "ce_gap12_difference",
        broadcast(
            (bs[:,0]-bs[:,1]) -
            (rs[:,0]-rs[:,1])
        )
    )

    add(
        "ce_gap1_10_difference",
        broadcast(
            (bs[:,0]-bs[:,9]) -
            (rs[:,0]-rs[:,9])
        )
    )

    add(
        "ce_std_ratio",
        broadcast(
            b.std(axis=1) /
            (r.std(axis=1)+1e-8)
        )
    )

    add(
        "ce_mean_rank_disagreement",
        broadcast(
            np.abs(br-rr).mean(axis=1)
        )
    )

    extra = np.column_stack(
        cols
    ).astype(np.float32)

    assert extra.shape == (n*k, 32)
    assert len(names) == 32
    assert np.isfinite(extra).all()

    X = np.concatenate(
        [X_base, extra],
        axis=1
    ).astype(np.float32)

    assert X.shape == (n*k, 203)

    return X, names

def prepare_attributes(cat, test_queries, review_mode="text_only"):
    """Original cell 245 (V9) or cell 222 (E05) review preprocessing."""
    from tqdm.auto import tqdm
    global v5_product_attrs, v5_field_attrs, v5_idf, v5_default_idf, v5_query_attrs, v5_individual_attrs
    v5_product_fields = {key: [str(row.get(key) or "") for row in cat] for key in V5_FIELDS}
    v5_product_attrs = []

    # 상품별 필드 속성
    v5_field_attrs = {
        key: []
        for key in V5_FIELDS
    }

    v5_df = Counter()

    for i in tqdm(
        range(len(cat)),
        desc="Product attribute extraction"
    ):

        merged = None

        for key in V5_FIELDS:

            attrs = v5_extract(
                v5_product_fields[key][i]
            )

            # 필드별 특징에 필요한 속성만 보관
            v5_field_attrs[key].append({
                k: attrs[k]
                for k in [
                    "tokens",
                    "numbers",
                    "units",
                    "identifiers"
                ]
            })

            if merged is None:

                merged = {
                    k: set(v)
                    for k, v in attrs.items()
                }

            else:

                for k in merged:
                    merged[k].update(attrs[k])

        v5_product_attrs.append(merged)

        # 상품 하나당 단어 한 번만 집계
        v5_df.update(merged["tokens"])


    # IDF 계산
    v5_idf = {
        token: math.log(
            (len(cat) + 1) / (df + 1)
        ) + 1
        for token, df in v5_df.items()
    }

    v5_default_idf = (
        math.log(len(cat) + 1) + 1
    )

    assert len(v5_product_attrs) == 50000

    assert all(
        len(v) == 50000
        for v in v5_field_attrs.values()
    )

    assert all(
        1 <= x <= v5_default_idf
        for x in v5_idf.values()
    )
    v5_query_attrs = []
    v5_individual_attrs = []

    for row in tqdm(
        test_queries,
        desc="Test review attributes"
    ):

        reviews = row["reviews"]

        if review_mode == "e05_raw_str":
            group = [str(r or "") for r in reviews]
        elif review_mode == "text_only":
            group = [r["text"] if isinstance(r, dict) else r for r in reviews]
        else:
            raise ValueError(review_mode)

        assert len(group) == 5
        assert all(
            isinstance(t, str) for t in group
        )

        individual = [
            v5_extract(t) for t in group
        ]

        merged = {
            key: set().union(
                *(x[key] for x in individual)
            )
            for key in individual[0]
        }

        v5_individual_attrs.append(individual)
        v5_query_attrs.append(merged)

    assert len(v5_query_attrs) == N_TEST


