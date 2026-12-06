# Chipmunk – Streamlit version

The Python (Streamlit) version of the R Shiny app `app.R`, with the same four tabs: **PCA**, **Data 1**, **Data 2** and **AI**.
It reads the same data files as the R app (`data/`, `www/`, `pre_final_final/scene_data/`, `pre_final_final/d1_style.css`).

## Run it

From the project folder (the one with `app.R`):

```bash
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py
```

On **Streamlit Community Cloud**: New app → this repository → main file path `streamlit_app/app.py`.
`streamlit_app/requirements.txt` installs the Python packages, `packages.txt` installs a Korean font
(fonts-noto-cjk) for the Data 1 graphs, and `.streamlit/config.toml` (project folder) sets the brown theme.

## Folders

| Path | What it holds |
|---|---|
| `app.py` | Page setup and the top menu (PCA · Data 1 · Data 2 · AI) |
| `common.py` | Paths, the shared CSS and small HTML helpers (cards, value boxes, tables) |
| `views/pca.py`, `views/data1.py`, `views/data2.py`, `views/ai.py` | One file per tab (screen layout and text) |
| `core/pca_core.py` | Shoe search, reconstruction, t-tests, detail lost, upload → 64 × 64 (app.R section 1) |
| `core/shoe_plots.py` | Shoe images (R `plot_shoe`) |
| `core/d1_core.py` | Data 1 results, names, recommendation features (pre_final_final/R) |
| `core/d1_plots.py` | Data 1 graphs in plotnine (the ggplot graphs of the R app) |
| `core/d2_core.py` | Data 2 calculations in pandas (app.R section 2B) |
| `cache/` | Results made once, so the app starts quickly (see below) |
| `tools/` | Scripts that make the files in `cache/` |

## The cache files

The heavy results are the same ones the R app saved, converted so Python can read them:

| File | Made from | Script |
|---|---|---|
| `cache/pca.npz` | `generated/cache/pca_cache.rds`, `loo_accuracy.rds`, `methods_cache.rds` | `python streamlit_app/tools/convert_rds.py pca` (needs `pip install rdata`) |
| `cache/d1_results.pkl` | `pre_final_final/cache/results.rds` | `python streamlit_app/tools/convert_rds.py d1` |
| `cache/d1_html.json` | the fixed text of the Data 1 screens in `pre_final_final/R/*.R` | `LC_ALL=C.UTF-8 Rscript streamlit_app/tools/export_d1_html.R` (needs R) |

If the R analysis or the Data 1 text changes, run the matching script again and commit the new cache file.

## Differences from the R app

- Streamlit cannot switch tabs from code. The "Try a tied vote" buttons load the shoe and K, but stay on the current tab.
- In Data 1, the "Appendix →" style buttons are links: they reopen the page on the right section (choices made before are reset).
- Graphs that were `plotOutput` (ggplot / base R) are images; graphs that were `plotlyOutput` are interactive Plotly graphs.
