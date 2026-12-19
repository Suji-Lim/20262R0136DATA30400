"""Original sparse, dense, lexical, category and E5 retrieval functions.

Source: first-model notebook cells 15, 49–51, 61, 63–67; later notebook
cells 19, 191, 201, 203–206, 208, 212–213. Dense embeddings and category
probabilities are saved intermediate inputs. No CE logits or final rankings
are used to construct the V4 retrieval features.
"""
import gc
import re
import numpy as np

N_PRODUCTS = 50000
N_TEST = 19858
RETRIEVAL_KEYS = ["S", "C", "B", "D", "BH", "DH", "L02"]
E05_KEYS = ["E5", "E5M", "EF2", "EH03", "EH05"]
e05_weights = np.array([0., .07, .42, .30, 0.], dtype=np.float32)
fields = ["title", "store", "features", "description"]

def txt(x):
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        return " ".join(map(txt, x))
    if isinstance(x, dict):
        return " ".join(map(txt, x.values()))
    return ""

def sparse_tf(matrix, power):

    matrix = matrix.copy().tocsr()

    matrix.data[:] = (
        1 + np.log(matrix.data)
    )

    matrix.data *= (
        sparse_idf[matrix.indices] ** power
    )

    return matrix

def standard_scores(a):

    return (
        (a - a.mean(axis=1, keepdims=True))
        / np.maximum(
            a.std(axis=1, keepdims=True),
            1e-8
        )
    ).astype(np.float32)

def sparse_retrieve(groups):

    texts = [
        " ".join(g) for g in groups
    ]

    base = sparse_tf(
        sparse_vec.transform(texts),
        1.5
    )

    rr = [
        sparse_vec.transform([
            g[j] for g in groups
        ]).tocsr()
        for j in range(5)
    ]

    for r in rr:
        r.data[:] = 1

    freq = sum(rr).tocsr()

    result = {}

    for key, alpha in [
        ("S", 0.0),
        ("C", 0.5)
    ]:

        factor = freq.copy()

        factor.data[:] = (
            factor.data / 5
        ) ** alpha

        q = normalize(
            base.multiply(factor).tocsr(),
            copy=False
        )

        scores = (
            q @ sparse_mat
        ).toarray()

        result[key] = standard_scores(scores)

    return result

def pipeline_reviews(row):

    return [
        v if isinstance(v, str) else
        " ".join(
            v[k] for k in (
                "title", "text", "review_text",
                "reviewText", "body", "content",
                "review", "summary"
            )
            if isinstance(v.get(k), str)
        )
        for v in row["reviews"]
    ]

def reviews_original(row):

    result = []

    for review in row["reviews"]:

        if isinstance(review, dict):
            text = review.get("text", "")
        elif isinstance(review, str):
            text = review
        else:
            raise TypeError("Unknown review format")

        result.append(str(text or ""))

    return result

def category_path(row):

    x = row["category_path"]

    if isinstance(x, list):
        return tuple(map(str, x))

    return tuple(
        s.strip()
        for s in re.split(
            r"\s*(?:>|/|\|)\s*", x
        )
        if s.strip()
    )

def terms(text):
    return set(
        re.findall(r"\b\w+\b", text.lower())
    )

def make_category_features(
    c, q, q_levels
):

    v = cat_product[c]

    dot = v @ q
    top = v.argmax(1)

    cosine = dot / np.maximum(
        np.linalg.norm(v, axis=1)
        * np.linalg.norm(q),
        1e-9
    )

    cols = [
        dot,
        cosine,
        v[:, q.argmax()],
        q[top],
        top == q.argmax()
    ]

    cols += [
        b[c] @ a
        for a, b in zip(
            q_levels,
            cat_product_levels
        )
    ]

    return np.column_stack(
        cols
    ).astype(np.float32)

def make_retrieval_features(
    a, query, group
):

    # a: (7, 50000)
    assert a.shape == (7, N_PRODUCTS)

    order = np.argsort(
        -a, axis=1, kind="stable"
    )

    # 7개 검색기 Top200 합집합
    c = np.unique(order[:, :200])
    n = len(c)

    ranks = np.empty_like(order)

    np.put_along_axis(
        ranks,
        order,
        np.broadcast_to(
            np.arange(1, N_PRODUCTS+1),
            order.shape
        ),
        axis=1
    )

    r = ranks[:, c]
    s = a[:, c]

    hy = 0.25*s[0] + 0.75*s[6]

    # 1. Retrieval score/rank: 21
    cols = [
        v
        for j in range(7)
        for v in (
            s[j],
            np.log1p(r[j]),
            1/r[j]
        )
    ]

    # 2. Agreement: 8
    cols += [
        (r <= k).sum(0)
        for k in (10, 50, 200)
    ]

    cols += [
        s.mean(0),
        s.max(0),
        s.min(0),
        s.std(0),
        hy
    ]

    # 3. Lexical features: 12
    qt = terms(query)

    for fs in fieldsets:

        overlap = np.array([
            len(qt & fs[j]) for j in c
        ])

        lens = np.array([
            len(fs[j]) for j in c
        ])

        cols += [
            overlap / max(len(qt), 1),

            overlap / np.maximum(
                len(qt)+lens-overlap, 1
            ),

            np.log1p(lens)
        ]

    # 4. Query context: 4
    rt = [terms(t) for t in group]

    jac = np.mean([
        len(rt[j] & rt[k])
        / max(len(rt[j] | rt[k]), 1)
        for j in range(5)
        for k in range(j)
    ])

    ids = [
        vocab[t]
        for t in analyze(query)
        if t in vocab
    ]

    cols += [
        np.full(n, v)
        for v in (
            np.log1p(len(query.split())),
            np.log1p(len(qt)),
            jac,
            float(sparse_idf[ids].mean())
            if ids else 0.0
        )
    ]

    # 5. Retrieval confidence: 28
    for j in range(7):

        top = a[j, order[j, :10]]

        cols += [
            np.full(n, top[0]-top[1]),
            np.full(n, top[0]-top[9]),
            np.full(n, top[0]),
            top[0]-s[j]
        ]

    x = np.column_stack(
        cols
    ).astype(np.float32)

    assert x.shape == (n, 73)
    assert np.isfinite(x).all()

    return c, x

def retrieve_batch(s, e, split):

    if split == "validation":

        groups = validation_groups[s:e]
        embeddings = V_EMB

    elif split == "test":

        groups = test_groups[s:e]
        embeddings = T_EMB

    else:
        raise ValueError(split)

    scores = sparse_retrieve(groups)

    for key in ["B", "D", "BH", "DH", "L02"]:

        scores[key] = standard_scores(
            embeddings[key][s:e]
            @ P_EMB[key].T
        )

    result = np.stack([
        scores[key]
        for key in RETRIEVAL_KEYS
    ], axis=1)

    assert result.shape == (
        e-s, 7, N_PRODUCTS
    )

    assert np.isfinite(result).all()

    return result

def row_zscore(scores):

    return (
        scores - scores.mean(axis=1, keepdims=True)
    ) / (
        scores.std(axis=1, keepdims=True) + 1e-8
    )

def build_e05_features(c, x_base, scores):

    z_list = []
    rank_list = []

    for key in E05_KEYS:

        z = row_zscore(
            scores[key][None, :]
        )[0]

        order = np.argsort(
            -z, kind="stable"
        )

        ranks = np.empty(
            len(z), dtype=np.int32
        )

        ranks[order] = np.arange(
            1, len(z) + 1
        )

        z_list.append(z[c])
        rank_list.append(ranks[c])

    Z = np.stack(z_list, axis=1)
    R = np.stack(rank_list, axis=1)
    RR = 1.0 / R

    stats = np.column_stack([
        (R <= 10).sum(axis=1),
        (R <= 20).sum(axis=1),
        (R <= 50).sum(axis=1),
        (R <= 100).sum(axis=1),
        (R <= 200).sum(axis=1),
        Z.mean(axis=1),
        Z.max(axis=1),
        Z.min(axis=1),
        Z.std(axis=1),
        (
            Z @ e05_weights
            + 0.105 * x_base[:, 0]
            + 0.105 * x_base[:, 18]
        )
    ])

    return np.concatenate(
        [Z, R, RR, stats],
        axis=1
    ).astype(np.float32)

def build_v4_test_features(
    a, e5_scores, i, split
):

    if split == "validation":

        query = validation_texts[i]
        group = validation_groups[i]

        q = cat_validation[i]

        q_levels = [
            v[i] for v in cat_validation_levels
        ]

    else:

        query = test_texts[i]
        group = test_groups[i]

        q = cat_test[i]

        q_levels = [
            v[i] for v in cat_test_levels
        ]

    c, x73 = make_retrieval_features(
        a, query, group
    )

    x8 = make_category_features(
        c, q, q_levels
    )

    x81 = np.column_stack([x73, x8])

    x25 = build_e05_features(
        c, x81, e5_scores
    )

    x106 = np.column_stack(
        [x81, x25]
    ).astype(np.float32)

    assert x106.shape == (len(c), 106)
    assert np.isfinite(x106).all()

    return c, x106

def e05_retrieve_batch(s, e, split="test"):
    import torch
    with torch.inference_mode():

        assert split in ["test", "validation"]

        queries = (
            E05_Q_TEST
            if split == "test"
            else E05_Q_VAL
        )

        n = e - s

        assert n > 0
        assert s >= 0
        assert e <= (
            19858 if split == "test" else 1000
        )

        result = {}

        for key in E05_KEYS:

            if key == "E5M":

                q = torch.tensor(
                    np.asarray(
                        queries[key][s*5:e*5]
                    ),
                    dtype=torch.float32,
                    device="cuda"
                )

                scores = (
                    q @ E05_P_GPU[key].T
                ).reshape(n, 5, 50000)

                scores = (
                    0.5 * scores.mean(dim=1)
                    + 0.5 * scores.max(dim=1).values
                )

            else:

                q = torch.tensor(
                    np.asarray(queries[key][s:e]),
                    dtype=torch.float32,
                    device="cuda"
                )

                scores = q @ E05_P_GPU[key].T

            scores = scores.cpu().numpy()

            assert scores.shape == (n, 50000)
            assert np.isfinite(scores).all()

            result[key] = scores

        return result


def initialize_sparse(cat, groups):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize as sk_normalize
    global sparse_vec, sparse_idf, sparse_mat, normalize, analyze, vocab, fieldsets
    global test_groups, test_texts
    normalize = sk_normalize
    test_groups = groups
    test_texts = [" ".join(g) for g in groups]
    products = [" ".join(txt(r.get(f)) for f in fields) for r in cat]
    pipeline_titles = [txt(r.get("title")) for r in cat]
    sparse_vec = CountVectorizer(dtype=np.float32, min_df=2,
                                 max_features=200000, stop_words="english")
    x = sparse_vec.fit_transform(products).tocsr()
    sparse_df = np.bincount(x.indices, minlength=x.shape[1])
    sparse_idf = (np.log((1+N_PRODUCTS)/(1+sparse_df))+1).astype(np.float32)
    sparse_mat = normalize(sparse_tf(x+3*sparse_vec.transform(pipeline_titles),1.0),copy=False).T.tocsr()
    del x
    gc.collect()
    analyze = sparse_vec.build_analyzer()
    vocab = sparse_vec.vocabulary_
    fieldsets = [[terms(txt(row.get(f))) for row in cat] for f in fields]


def initialize_category(train, tr, product, test):
    global cat_product, cat_test, cat_product_levels, cat_test_levels
    category_classes = sorted({category_path(train[int(i)]) for i in tr})
    assert len(category_classes) == 500 and all(len(p)==4 for p in category_classes)
    category_maps = []
    for depth in range(1,4):
        unique = sorted({p[:depth] for p in category_classes})
        mapping = {p:i for i,p in enumerate(unique)}
        indices = np.array([mapping[p[:depth]] for p in category_classes])
        category_maps.append(np.eye(len(unique), dtype=np.float32)[indices])
    cat_product, cat_test = product, test
    cat_product_levels = [cat_product@m for m in category_maps]
    cat_test_levels = [cat_test@m for m in category_maps]


def initialize_embeddings(root):
    import torch
    global P_EMB,T_EMB,E05_Q_TEST,E05_P_GPU
    assert torch.cuda.is_available(), "Original E5 retrieval uses CUDA"
    dense = root/"DATA304_final_pipeline_private/dense_embeddings"
    P_EMB, T_EMB = {}, {}
    for k in ["B","D","BH","DH"]:
        P_EMB[k] = np.load(dense/k/"products.npy", mmap_mode="r")
        T_EMB[k] = np.load(dense/k/"test.npy", mmap_mode="r")
    P_EMB["L02"] = P_EMB["BH"]
    paths = list(dense.rglob("test_L02.npy"))
    if not paths:
        paths = [p for p in dense.rglob("test.npy") if p.parent.name=="L02"]
    assert len(paths)==1
    T_EMB["L02"] = np.load(paths[0],mmap_mode="r")
    assert all(x.shape==(N_PRODUCTS,768) for x in P_EMB.values())
    assert all(x.shape==(N_TEST,768) for x in T_EMB.values())
    e5 = root/"DATA304_E5_v1_private"
    ep = {
        "E5":e5/"zero_shot/products_all_256.npy",
        "EF2":e5/"contrastive_v1/evaluation/E5_FT_E2/products.npy",
        "EH03":e5/"hard_negative_v1/evaluation/E5_HN03/products.npy",
        "EH05":e5/"hard_negative_v1/evaluation/E5_HN05/products.npy"}
    E05_P_GPU = {k:torch.tensor(np.load(p,mmap_mode="r"),dtype=torch.float32,device="cuda") for k,p in ep.items()}
    E05_P_GPU["E5M"] = E05_P_GPU["E5"]
    query = root/"DATA304_E05_test_private/embeddings"
    E05_Q_TEST = {k:np.load(query/f"{k}_test.npy",mmap_mode="r") for k in E05_KEYS}
    for k,a in E05_Q_TEST.items():
        assert a.shape==(N_TEST*(5 if k=="E5M" else 1),768)
