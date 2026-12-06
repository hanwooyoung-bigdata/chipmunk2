"""
PCA on the shoe catalogue: the Python version of section 1 of app.R.
The PCA, the leave-one-out accuracy and the method comparison are read from the saved
caches (made by R, converted by tools/convert_rds.py), so the numbers are the same as in
the R Shiny app.
"""
import io
from itertools import combinations

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from scipy import stats

from common import CACHE_DIR, DATA_DIR

IMAGE_SIDE = 64
PIXEL_COUNT = IMAGE_SIDE * IMAGE_SIDE
NEIGHBORS = 5

# R: hcl.colors(4, palette = "Dark 3")
DARK3 = ["#E16A86", "#909800", "#00AD9A", "#9183E6"]

METHOD_GROUPS = {
    "Current: 5 nearest shoes": "Current method",
    "3 nearest shoes": "Change the vote",
    "9 nearest shoes": "Change the vote",
    "Closer shoes count more (9 shoes)": "Change the vote",
    "Standardized PCs": "Listen to the small PCs",
    "Standardized + 5-check": "Listen to the small PCs",
    "One-vs-rest (2 PCs per category)": "Use only each category's best PCs",
}
LOST_EXAMPLES = {"Boots": 1142, "Sandals": 116}   # a typical boot, and a sandal that turns into a boot


class PCA:
    """Everything the PCA tab needs, computed once."""

    def __init__(self):
        meta = pd.read_csv(DATA_DIR / "shoes_meta.csv")
        meta["id"] = meta["id"].astype(int)
        meta["category"] = meta["category"].astype(str).str.strip()
        self.meta = meta
        self.ids = meta["id"].to_numpy()
        self.cat = meta["category"].to_numpy()
        self.levels = sorted(meta["category"].unique())
        self.colors = dict(zip(self.levels, DARK3[: len(self.levels)]))
        self.hover = [f"ID: {i}<br>Category: {c}" for i, c in zip(self.ids, self.cat)]

        z = np.load(CACHE_DIR / "pca.npz")
        self.X = z["X"].astype(float)
        self.x_bar = z["x_bar"]
        self.loadings = z["loadings"]
        self.scores = z["scores"]
        self.var_explained = z["var_explained"]
        self.K_MAX = self.loadings.shape[1]
        self.cum_var = np.cumsum(self.var_explained)

        # leave-one-out accuracy (R: loo_result); by_cat columns in category order
        loo_cats = list(z["loo_cats"])
        by = z["loo_by_cat"]
        self.loo_overall = z["loo_overall"]
        self.loo_by_cat = pd.DataFrame(by, columns=loo_cats)[self.levels]   # row k-1 = K
        self.LOO_BEST_K = int(np.argmax(self.loo_overall)) + 1

        # methods comparison (R: methods_result)
        self.methods_K = int(z["methods_K"])
        self.method_acc = pd.DataFrame(z["methods_acc"], index=list(z["methods_rows"]),
                                       columns=list(z["methods_cols"]))

        # each category's average shoe minus the overall average shoe
        self.cat_diff = {c: self.X[self.cat == c].mean(axis=0) - self.x_bar for c in self.levels}
        best = (None, -2)
        for a, b in combinations(self.levels, 2):
            r = np.corrcoef(self.cat_diff[a], self.cat_diff[b])[0, 1]
            if r > best[1]:
                best = ((a, b), r)
        self.MOST_ALIKE = {"pair": best[0], "r": best[1]}

        # which PCs separate each category (Welch |t| on PC1-PC10)
        self.DISC_PCS = min(10, self.K_MAX)
        t = {}
        for c in self.levels:
            is_c = self.cat == c
            t[c] = [abs(stats.ttest_ind(self.scores[is_c, k], self.scores[~is_c, k], equal_var=False).statistic)
                    for k in range(self.DISC_PCS)]
        self.pc_t = pd.DataFrame(t, index=range(1, self.DISC_PCS + 1))       # rows = PC number
        # top 2 PCs per category (1-based PC numbers)
        self.best_t_pcs = {c: list(self.pc_t[c].sort_values(ascending=False, kind="stable").index[:2])
                           for c in self.levels}

        # detail lost when a shoe is rebuilt from K PCs (rows = shoes, columns = K)
        xc_sq = ((self.X - self.x_bar) ** 2).sum(axis=1)
        m = 1 - np.cumsum(self.scores ** 2, axis=1) / xc_sq[:, None]
        self.LOST_SHARE = np.sqrt(np.maximum(0, m))
        self.LOST_BY_CAT = pd.DataFrame({c: self.LOST_SHARE[self.cat == c].mean(axis=0) for c in self.levels})

    # ---- helpers --------------------------------------------------------
    def row_of(self, shoe_id):
        hit = np.where(self.ids == int(shoe_id))[0]
        return int(hit[0]) if len(hit) else None

    def badge(self, c):
        return f'<span class="cat-badge" style="background:{self.colors[c]};">{c}</span>'

    @staticmethod
    def predict_category(categories):
        """Majority vote; a tie goes to the category whose shoe comes first in the ranking."""
        categories = list(categories)
        counts = pd.Series(categories).value_counts()
        tied = set(counts.index[counts == counts.max()])
        return next(c for c in categories if c in tied)

    def find_similar(self, query_vector, K, exclude_id=None):
        V = self.loadings[:, :K]
        q = (np.asarray(query_vector, float) - self.x_bar) @ V
        d2 = ((self.scores[:, :K] - q) ** 2).sum(axis=1)
        if exclude_id is not None:
            r = self.row_of(exclude_id)
            if r is not None:
                d2[r] = np.inf
        nearest = np.argsort(d2, kind="stable")[:NEIGHBORS]
        top5 = pd.DataFrame({
            "Rank": np.arange(1, NEIGHBORS + 1),
            "ID": self.ids[nearest],
            "Category": self.cat[nearest],
            "Distance": np.round(np.sqrt(d2[nearest]), 2),
        })
        return {"best_id": int(top5["ID"].iloc[0]), "top5": top5,
                "prediction": self.predict_category(top5["Category"]), "query_scores": q}

    def reconstruct(self, vector, K):
        V = self.loadings[:, :K]
        q = (np.asarray(vector, float) - self.x_bar) @ V
        return self.x_bar + V @ q

    def detail_lost(self, vector, K):
        xc = np.asarray(vector, float) - self.x_bar
        s = self.loadings[:, :K].T @ xc
        return float(np.sqrt(max(0.0, 1 - (s ** 2).sum() / (xc ** 2).sum())))

    def confusion(self, K):
        """Leave-one-out predictions of every catalogue shoe at K -> counts table (rows real, cols predicted)."""
        S = self.scores[:, :K]
        sq = (S ** 2).sum(axis=1)
        D = sq[:, None] + sq[None, :] - 2 * S @ S.T
        np.fill_diagonal(D, np.inf)
        nb = np.argsort(D, axis=1, kind="stable")[:, :NEIGHBORS]
        pred = [self.predict_category(self.cat[row]) for row in nb]
        idx = {c: i for i, c in enumerate(self.levels)}
        cm = np.zeros((len(self.levels), len(self.levels)), dtype=int)
        for t, p in zip(self.cat, pred):
            cm[idx[t], idx[p]] += 1
        return pd.DataFrame(cm, index=self.levels, columns=self.levels)


@st.cache_resource(show_spinner="Loading the PCA ...")
def get_pca():
    return PCA()


@st.cache_data(show_spinner=False)
def confusion_at(K):
    return get_pca().confusion(K)


# ---- uploaded photo -> 4,096 numbers (same steps as image_to_vector in app.R) ----
def image_to_vector(data: bytes, flip=False):
    img = Image.open(io.BytesIO(data))
    img.load()
    mode = img.mode
    if mode in ("I;16", "I;16B", "I;16L", "I"):
        a = np.asarray(img, dtype=float)
        a = a / (65535.0 if a.max() > 255 else 255.0)
        a = a[:, :, None]
    else:
        if mode == "P":
            img = img.convert("RGBA")
        elif mode in ("1", "CMYK", "YCbCr", "F"):
            img = img.convert("RGB")
        a = np.asarray(img, dtype=float) / 255.0
        if a.ndim == 2:
            a = a[:, :, None]
    ch = a.shape[2]
    gray = 0.2126 * a[:, :, 0] + 0.7152 * a[:, :, 1] + 0.0722 * a[:, :, 2] if ch >= 3 else a[:, :, 0]
    if ch in (2, 4):                       # transparent parts become white, like the catalogue
        alpha = a[:, :, ch - 1]
        gray = gray * alpha + (1 - alpha)

    # pad to a square with white, so the shoe is not stretched
    h, w = gray.shape
    side = max(h, w)
    sq = np.ones((side, side))
    r0, c0 = (side - h) // 2, (side - w) // 2
    sq[r0:r0 + h, c0:c0 + w] = gray

    # shrink to 64 x 64 by averaging blocks of pixels (or enlarge a tiny image)
    if side >= IMAGE_SIDE:
        grp = np.ceil(np.arange(1, side + 1) * IMAGE_SIDE / side).astype(int) - 1
        n = np.bincount(grp, minlength=IMAGE_SIDE)
        rows = np.zeros((IMAGE_SIDE, side))
        np.add.at(rows, grp, sq)
        rows /= n[:, None]
        small = np.zeros((IMAGE_SIDE, IMAGE_SIDE))
        np.add.at(small.T, grp, rows.T)
        small /= n[None, :]
    else:
        idx = np.ceil(np.arange(1, IMAGE_SIDE + 1) * side / IMAGE_SIDE).astype(int) - 1
        small = sq[np.ix_(idx, idx)]
    if flip:
        small = small[:, ::-1]
    # R stores the image column by column (as.numeric of a matrix)
    return np.round(np.clip(small, 0, 1) * 255).flatten(order="F")
