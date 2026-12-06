"""Shared paths, styles and small HTML building blocks (same look as the R Shiny app)."""
import html
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent          # streamlit_app/
ROOT = APP_DIR.parent                              # project folder (app.R, data/, www/, ...)
DATA_DIR = ROOT / "data"
CACHE_DIR = APP_DIR / "cache"

BROWN = "#8B5E3C"

CSS = """
<style>
/* page and cards (R: bs_theme flatly + chipmunk brown) */
.stApp { background: #F8F4EF; }
[data-testid="stSidebar"] { background: #FFFFFF; }
.block-container { padding-top: 3.2rem; max-width: 1400px; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div > div > .card-mark),
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: #FFFFFF; border: none !important; border-radius: 14px;
  box-shadow: 0 2px 10px rgba(92, 58, 33, 0.08);
}
.card-header {
  background: #FFFFFF; font-weight: 650; font-size: 1.05rem; color: #2C3E50;
  border-bottom: 1px solid #EADFD3; border-left: 5px solid #8B5E3C;
  border-radius: 8px 0 0 0; padding: 8px 14px; margin: -4px -4px 10px -4px;
}
.shoe-caption { color: #576574; font-size: 0.93rem; }

/* tabs: pill look like bslib navset_pill */
.stTabs [data-baseweb="tab-list"] { gap: 6px; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] { border-radius: 999px; padding: 6px 16px !important; color: #8B5E3C; font-weight: 600; height: auto; }
.stTabs [data-baseweb="tab"]:hover { background: #F3EAE0; }
.stTabs [aria-selected="true"] { background: #8B5E3C; color: #FFFFFF !important; }
.stTabs [role="tablist"] { gap: 6px; flex-wrap: wrap; border-bottom: none; }
.stTabs [role="tab"] { border-radius: 999px; padding: 6px 16px !important; margin: 0 !important; color: #8B5E3C; font-weight: 600; }
.stTabs [role="tab"]:hover { background: #F3EAE0; }
.stTabs [role="tab"][aria-selected="true"] { background: #8B5E3C; }
.stTabs [role="tab"][aria-selected="true"] p { color: #FFFFFF !important; }
.stTabs [role="tab"] p { color: #8B5E3C; font-weight: 600; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* radio buttons drawn as pills (like the pill tabs of the R app) */
div[role="radiogroup"] label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
div[role="radiogroup"][aria-orientation="horizontal"] { gap: 6px; flex-wrap: wrap; }
div[role="radiogroup"][aria-orientation="horizontal"] label[data-testid="stRadioOption"] {
  border: 1px solid #E2D6C9; border-radius: 999px; padding: 4px 14px; margin: 0; background: #FFFFFF; }
div[role="radiogroup"][aria-orientation="vertical"] label[data-testid="stRadioOption"] {
  border-radius: 8px; padding: 6px 10px; margin: 1px 0; width: 100%; }
div[role="radiogroup"] label[data-testid="stRadioOption"]:hover { background: #F3EAE0; }
div[role="radiogroup"] label[data-testid="stRadioOption"][data-selected="true"] { background: #5C3A21; border-color: #5C3A21; }
div[role="radiogroup"] label[data-testid="stRadioOption"][data-selected="true"] p { color: #FFFFFF; font-weight: 600; }
div[role="radiogroup"] label[data-testid="stRadioOption"] p { font-size: 0.92rem; }

[data-testid="stButtonGroup"] [role="toolbar"] { flex-wrap: wrap !important; overflow: visible !important; row-gap: 6px; }

/* value boxes (bslib value_box) */
.vbox-row { display: grid; gap: 14px; margin: 6px 0 10px; }
.vbox { border-radius: 14px; padding: 14px 18px; box-shadow: 0 2px 10px rgba(92, 58, 33, 0.08); border: 1px solid #EFE6DC; }
.vbox .vt { font-size: 0.9rem; opacity: 0.9; }
.vbox .vv { font-size: 1.8rem; font-weight: 600; line-height: 1.25; }
.vbox .vs { font-size: 0.9rem; margin: 2px 0 0; }

/* category badges in the same colors as the score maps */
.cat-badge { display: inline-block; padding: 2px 10px; border-radius: 999px;
             color: #FFFFFF; font-size: 0.85rem; font-weight: 600; }

/* plain tables (R renderTable) */
table.rtable { border-collapse: collapse; width: 100%; font-size: 0.92rem; margin: 4px 0 8px; background: #fff; }
table.rtable th, table.rtable td { border: 1px solid #DEE2E6; padding: 4px 8px; text-align: left; vertical-align: top; }
table.rtable thead th { background: #FBF8F4; font-weight: 650; }
table.rtable.striped tbody tr:nth-child(odd) { background: rgba(0,0,0,0.035); }

/* details boxes */
.d1-method-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 12px; margin-top: 14px; }
.d1-method-grid > div { padding: 12px; background: #FBF8F4; border-radius: 8px; }
div[data-testid="stExpander"] details { border: 1px solid #E5D8CA; border-radius: 10px; background: #FFFFFF; }
div[data-testid="stExpander"] summary p { font-weight: 650; }

/* Explain PCA: question, answer, graph reading and lesson boxes */
.xp-question { color: #576574; font-size: 0.85rem; font-weight: 700; text-transform: uppercase;
               letter-spacing: 0.05em; margin: 4px 0 2px; }
.xp-answer { background: #F3EAE0; border-left: 6px solid #8B5E3C; border-radius: 10px;
             padding: 14px 18px; margin: 6px 0 18px; font-size: 1.15rem; font-weight: 650; color: #4A3222; }
.xp-reading { background: #FBF8F4; border: 1px solid #E5D8CA; border-radius: 10px;
              padding: 12px 16px; margin: 8px 0 22px; }
.xp-learned { background: #FAF1E4; border-left: 6px solid #C9A27E; border-radius: 10px;
              padding: 14px 18px; margin-top: 8px; font-size: 1.05rem; color: #4A3222; }
.xp-label { display: block; font-size: 0.78rem; font-weight: 700; text-transform: uppercase;
            letter-spacing: 0.06em; margin-bottom: 6px; }
.xp-reading .xp-label { color: #7A5C45; }
.xp-learned .xp-label { color: #8B5E3C; }
.xp-reading ul, .xp-learned ul { margin-bottom: 0; padding-left: 1.2rem; }
.xp-reading p:last-child { margin-bottom: 0; }
.xp-findings { font-size: 1.08rem; color: #4A3222; margin: 4px 0 0; padding-left: 1.4rem; }
.xp-findings li { margin-bottom: 6px; }
.xp-legend { font-size: 0.9rem; color: #576574; margin-bottom: 6px; }
.pca-swatch { display: inline-block; width: 14px; height: 14px; margin-right: 6px;
              border: 1px solid #b8c4cc; border-radius: 3px; vertical-align: -2px; }
h5.sec { font-size: 1.15rem; font-weight: 600; margin: 14px 0 6px; color: #2C3E50; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def md(text):
    """Raw HTML block."""
    st.markdown(text, unsafe_allow_html=True)


def esc(x):
    return html.escape(str(x))


def card_header(text):
    md(f'<div class="card-header">{esc(text)}</div>')


def h5(text):
    md(f'<h5 class="sec">{esc(text)}</h5>')


def xp_question(text):
    md(f'<div class="xp-question">{esc(text)}</div>')


def xp_answer(text):
    md(f'<div class="xp-answer">{esc(text)}</div>')


def xp_reading(inner_html):
    md(f'<div class="xp-reading"><span class="xp-label">What this graph shows</span>{inner_html}</div>')


def xp_learned(inner_html):
    md(f'<div class="xp-learned"><span class="xp-label">What we learned</span>{inner_html}</div>')


def ul(items):
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def value_boxes(boxes, cols=None):
    """boxes: list of dict(title, value, sub=None, bg, fg)."""
    cols = cols or len(boxes)
    parts = []
    for b in boxes:
        sub = f'<p class="vs">{esc(b["sub"])}</p>' if b.get("sub") else ""
        parts.append(
            f'<div class="vbox" style="background:{b["bg"]};color:{b["fg"]};">'
            f'<div class="vt">{esc(b["title"])}</div><div class="vv">{esc(b["value"])}</div>{sub}</div>')
    md(f'<div class="vbox-row" style="grid-template-columns:repeat({cols}, minmax(0, 1fr));">{"".join(parts)}</div>')


def html_table(df, striped=True, escape=True, cls="", ret=False):
    """A data frame as a simple bordered table (like R renderTable). Cells may hold HTML if escape=False."""
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = "".join(f"<td>{esc(v) if escape else v}</td>" for v in r.values)
        rows.append(f"<tr>{cells}</tr>")
    klass = "rtable" + (" striped" if striped else "") + (f" {cls}" if cls else "")
    out = f'<table class="{klass}"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'
    if ret:
        return out
    md(out)


PLOTLY_CONFIG = {"displaylogo": False}
