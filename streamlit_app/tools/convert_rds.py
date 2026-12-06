"""
Convert the R caches (.rds) into files Python can read quickly.
Run once from the project folder (the one that holds app.R):

    pip install rdata
    python streamlit_app/tools/convert_rds.py

The Streamlit app itself does not need R or the rdata package: it only reads the
files this script writes into streamlit_app/cache/.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import rdata

ROOT = Path(__file__).resolve().parents[2]       # project folder (with app.R)
OUT = ROOT / "streamlit_app" / "cache"
OUT.mkdir(parents=True, exist_ok=True)


def arr(x):
    """xarray DataArray / numpy array -> plain numpy array."""
    return np.asarray(getattr(x, "values", x))


def pca_caches():
    cache = ROOT / "generated" / "cache"
    p = rdata.read_rds(cache / "pca_cache.rds")
    l = rdata.read_rds(cache / "loo_accuracy.rds")
    m = rdata.read_rds(cache / "methods_cache.rds")
    acc = m["acc"]
    np.savez_compressed(
        OUT / "pca.npz",
        X=arr(p["X"]).astype(np.float32), x_bar=arr(p["x_bar"]),
        loadings=arr(p["loadings"]), scores=arr(p["scores"]),
        var_explained=arr(p["var_explained"]),
        loo_K=arr(l["K"]), loo_overall=arr(l["overall"]), loo_by_cat=arr(l["by_cat"]),
        loo_cats=np.array([str(c) for c in l["by_cat"].coords["dim_1"].values]),
        methods_K=np.array(int(arr(m["K"]).ravel()[0])), methods_acc=arr(acc),
        methods_rows=np.array([str(c) for c in acc.coords["dim_0"].values]),
        methods_cols=np.array([str(c) for c in acc.coords["dim_1"].values]),
    )
    print("wrote", OUT / "pca.npz")


def to_py(x):
    """Turn what rdata returns into plain Python / numpy / pandas objects."""
    import pandas as pd
    if isinstance(x, dict):
        return {str(k): to_py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_py(v) for v in x]
    if isinstance(x, pd.DataFrame):
        x = x.copy()
        x.columns = [str(c) for c in x.columns]
        return x
    if hasattr(x, "coords") and hasattr(x, "values"):     # xarray: keep names
        v = np.asarray(x.values)
        names = [[str(c) for c in x.coords[d].values] if d in x.coords else None for d in x.dims]
        if v.ndim == 1:
            return pd.Series(v, index=names[0]) if names[0] is not None else v
        if v.ndim == 2:
            return pd.DataFrame(v, index=names[0], columns=names[1])
        return v
    if isinstance(x, np.ndarray) and x.dtype.kind in "OU":
        return x.astype(str) if x.dtype.kind == "U" else x
    return x


def results_cache():
    src = ROOT / "pre_final_final" / "cache" / "results.rds"
    r = rdata.read_rds(src)
    with open(OUT / "d1_results.pkl", "wb") as f:
        pickle.dump(to_py(r), f)
    print("wrote", OUT / "d1_results.pkl")


if __name__ == "__main__":
    what = sys.argv[1:] or ["pca", "d1"]
    if "pca" in what:
        pca_caches()
    if "d1" in what:
        results_cache()
