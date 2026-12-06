"""
Data 1 graphs. Python (plotnine) versions of the ggplot graphs in app.R (Data 1 server part),
pre_final_final/R/scene.R and pre_final_final/R/scene_v8_plots.R, with the same data, colors and labels.
Every function returns a plotnine ggplot; png() turns it into an image for st.image.
"""
import io
import warnings

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from plotnine import (aes, annotate, arrow, element_blank, element_line, element_text, facet_wrap, geom_col,
                      geom_hline, geom_line, geom_point, geom_polygon, geom_rect, geom_segment, geom_text,
                      geom_tile, geom_vline, ggplot, guide_legend, guides, labs, position_dodge, position_dodge2,
                      position_stack, scale_colour_identity, scale_colour_manual, scale_fill_identity,
                      scale_fill_manual, scale_x_continuous, scale_x_discrete, scale_y_continuous,
                      scale_y_discrete, coord_cartesian, theme, theme_minimal)

from core.d1_core import COL, SCN_EN, SCOL, SEP3, emo_en, pc, scn_en

warnings.filterwarnings("ignore")


def _korean_font():
    """A font with Korean letters: Noto Sans CJK KR (Linux, Streamlit Cloud via packages.txt), Malgun Gothic (Windows)
    or AppleGothic (Mac). Same idea as KFONT in pre_final_final/R/helpers.R."""
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Noto Sans CJK KR", "Malgun Gothic", "AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Noto Sans KR"]:
        if name in have:
            return name
    return "DejaVu Sans"


KFONT = _korean_font()
PT_MM = 2.845            # ggplot text size (mm) -> points


def T(mm):
    return mm * PT_MM


def png(p, w, h, dpi=110):
    """plotnine plot -> PNG bytes (w, h in inches)."""
    fig = (p + theme(figure_size=(w, h))).draw()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return buf.getvalue()


def theme_app(base=14):
    return (theme_minimal(base_size=base, base_family=KFONT)
            + theme(panel_grid_minor=element_blank(), legend_position="top", legend_title=element_blank(),
                    strip_text=element_text(weight="bold", ha="left"), plot_background=element_blank()))


def sc_theme(base=14):
    return theme_app(base) + theme(panel_grid_major_y=element_blank(), axis_text=element_text(size=12))


def pct_fmt(mult=100, d=None):
    def f(xs):
        out = []
        for x in xs:
            v = x * mult
            out.append(f"{v:.{d}f}%" if d is not None else f"{v:g}%")
        return out
    return f


def lm_line(df, x, y, group=None):
    """Straight trend line (R: geom_smooth(method = "lm", se = FALSE))."""
    parts = []
    groups = [(None, df)] if group is None else list(df.groupby(group, observed=True, sort=False))
    for g, d in groups:
        d = d.dropna(subset=[x, y])
        if len(d) < 2:
            continue
        b, a = np.polyfit(d[x], d[y], 1)
        xs = np.array([d[x].min(), d[x].max()])
        out = pd.DataFrame({x: xs, y: a + b * xs})
        if group is not None:
            out[group] = g
        parts.append(out)
    res = pd.concat(parts, ignore_index=True)
    if group is not None and isinstance(df[group].dtype, pd.CategoricalDtype):
        res[group] = pd.Categorical(res[group], categories=df[group].cat.categories)
    return res


def cat(values, levels):
    return pd.Categorical(values, categories=list(dict.fromkeys(levels)))


# ---- horizontal bars --------------------------------------------------------
# plotnine's geom_col only draws vertical bars, so horizontal bars (ggplot: aes(value, category))
# are drawn as rectangles on a numeric y axis whose ticks carry the category names.
def ycode(c):
    return np.asarray(pd.Categorical(c).codes, float) + 1


def hbars(d, y, x, fill=None, height=.62, stack=False, dodge=None, groups=None, colour=None, size=0, fill_const=None):
    """d[y] categorical. stack: stack in category order of `fill` (first level at the right end, like ggplot);
    dodge: total dodge width, groups = levels in top-to-bottom order."""
    d = d.copy()
    d["_y"] = ycode(d[y])
    d["_x0"], d["_x1"] = 0.0, d[x].astype(float)
    if stack:
        levels = list(d[fill].cat.categories)                  # ggplot stacks the last level first (left)
        d["_o"] = [levels[::-1].index(v) for v in d[fill]]
        d = d.sort_values(["_y", "_o"], kind="stable")
        d["_x1"] = d.groupby("_y")[x].cumsum()
        d["_x0"] = d["_x1"] - d[x]
    if dodge is not None:
        k = len(groups)
        w = dodge / k
        d["_y"] = d["_y"] + [(k - 1) / 2 * w - groups.index(str(g)) * w for g in d[fill]]
        height = height / k
    d["_ymin"], d["_ymax"] = d["_y"] - height / 2, d["_y"] + height / 2
    d["_xc"] = (d["_x0"] + d["_x1"]) / 2
    m = aes(xmin="_x0", xmax="_x1", ymin="_ymin", ymax="_ymax")
    if fill is not None and fill_const is None:
        m = aes(xmin="_x0", xmax="_x1", ymin="_ymin", ymax="_ymax", fill=fill)
    kw = {}
    if fill_const is not None:
        kw["fill"] = fill_const
    if colour is not None:
        kw["colour"] = colour
        kw["size"] = size
    return d, geom_rect(data=d, mapping=m, **kw)


def yaxis(levels, labels=None, add=(.6, .6)):
    levels = list(levels)
    lab = labels(levels) if callable(labels) else levels
    return scale_y_continuous(breaks=list(range(1, len(levels) + 1)), labels=lab,
                              limits=(1 - add[0], len(levels) + add[1]), expand=(0, 0))


# =====================================================================
#  app.R Data 1 graphs
# =====================================================================
def p1eng(d1):
    V, EM0 = d1.V, d1.EM0
    d = pd.concat([pd.DataFrame({"year": d1.years, "v": np.asarray(V["eng"]["ym"], float), "g": "English share of all lyrics"}),
                   pd.DataFrame({"year": d1.years, "v": np.asarray(EM0["yr"], float) * 100, "g": "English share of emotion words"})])
    d["g"] = cat(d["g"], d["g"])
    return (ggplot(d, aes("year", "v", colour="g")) + geom_line(size=1) + geom_point()
            + geom_line(data=lm_line(d, "year", "v", "g"), linetype="dashed", size=0.7)
            + scale_colour_manual(values=[COL["M"], COL["B"]])
            + scale_y_continuous(labels=lambda xs: [f"{x:g}%" for x in xs], limits=(0, None))
            + labs(x="", y="") + theme_app() + guides(colour=guide_legend(nrow=2)))


def a2conv0(d1, mode, e=None):
    if mode == "dist":
        d = d1.cv["tab"]
        return (ggplot(d, aes("year", "full")) + geom_line(colour=COL["M"], size=0.9) + geom_point(colour=COL["M"])
                + geom_line(data=lm_line(d, "year", "full"), linetype="dashed", colour=COL["M"])
                + scale_y_continuous(limits=(0, None)) + labs(x="", y="Distance (1 − cosine similarity)") + theme_app())
    d = pd.concat([pd.DataFrame({"year": d1.years, "v": d1.cv["ymK"][e].to_numpy(), "g": "K-pop"}),
                   pd.DataFrame({"year": d1.years, "v": d1.cv["ymB"][e].to_numpy(), "g": "Billboard"})])
    d["g"] = cat(d["g"], ["Billboard", "K-pop"])
    return (ggplot(d, aes("year", "v", colour="g")) + geom_line(size=0.9) + geom_point()
            + geom_line(data=lm_line(d, "year", "v", "g"), linetype="dashed")
            + scale_colour_manual(values={"K-pop": COL["M"], "Billboard": COL["B"]})
            + scale_y_continuous(labels=lambda xs: [f"{x * 100:g}" for x in xs], limits=(0, None))
            + labs(x="", y=f"{e} average share (%)") + theme_app())


def movplot(d1):
    d = d1.res["moved"]["tab"]
    dl = pd.concat([pd.DataFrame({"year": d["year"], "v": d["K"], "g": "K-pop → Billboard 20-yr average"}),
                    pd.DataFrame({"year": d["year"], "v": d["B"], "g": "Billboard → K-pop 20-yr average"})])
    dl["g"] = cat(dl["g"], ["Billboard → K-pop 20-yr average", "K-pop → Billboard 20-yr average"])
    return (ggplot(dl, aes("year", "v", colour="g")) + geom_line(size=0.9) + geom_point()
            + geom_line(data=lm_line(dl, "year", "v", "g"), linetype="dashed")
            + scale_colour_manual(values={"K-pop → Billboard 20-yr average": COL["M"],
                                          "Billboard → K-pop 20-yr average": COL["B"]})
            + scale_y_continuous(limits=(0, None)) + labs(x="", y="Distance (1 − cosine similarity)")
            + theme_app() + guides(colour=guide_legend(nrow=2)))


def cfplot(d1):
    CF = d1.CF
    g2 = f"If the English share were fixed at {pc(d1.res['cf_s0'], 0)}"
    d = pd.concat([pd.DataFrame({"p": CF["period"], "v": CF["actual"], "g": "Actual"}),
                   pd.DataFrame({"p": CF["period"], "v": CF["frozen"], "g": g2})])
    d["g"] = cat(d["g"], ["Actual", g2])
    d["lab"] = [f"{v:.3f}" for v in d["v"]]
    dodge = position_dodge(width=0.72)
    return (ggplot(d, aes("p", "v", fill="g")) + geom_col(position=dodge, width=0.62)
            + geom_text(aes(label="lab"), position=dodge, va="bottom", family=KFONT, size=T(3.7), nudge_y=0.002)
            + scale_fill_manual(values={"Actual": COL["M"], g2: COL["ghost"]})
            + scale_y_continuous(limits=(0, d["v"].max() * 1.15)) + labs(x="", y="Distance to Billboard")
            + theme_app() + guides(fill=guide_legend(nrow=2)))


def emshare(d1):
    EM = d1.EM0
    share = EM["share"]
    total = float(np.ravel(EM["total"])[0])
    d = pd.DataFrame({"e": d1.E, "v": share[d1.E].to_numpy()})
    d["e"] = cat(d["e"], d.sort_values("v", kind="stable")["e"])
    d["hi"] = d["v"] > total
    d["lab"] = [pc(v) for v in d["v"]]
    d, bars = hbars(d, "e", "v", fill="hi", height=.65)
    return (ggplot(d) + bars
            + geom_vline(xintercept=total, linetype="dashed")
            + geom_text(aes(x="_x1", y="_y", label="lab"), ha="left", nudge_x=0.006, family=KFONT, size=T(4))
            + scale_fill_manual(values={True: COL["M"], False: COL["ghost"]}, guide=None)
            + yaxis(d["e"].cat.categories)
            + scale_x_continuous(labels=lambda xs: [f"{x * 100:g}%" for x in xs], expand=(0, 0, 0.15, 0))
            + labs(x=f"English share among that emotion's words (dashed = all 18 emotions, {pc(total)})", y="")
            + theme_app())


def divplot(d1, picks, drop_rom):
    P = d1.EM0["prof"].copy()
    if drop_rom:
        P = P.drop(columns=["Romantic"])
        P = P.div(P.sum(axis=1), axis=0)
    pick = [e for e in d1.E if e in picks and e in P.columns]
    rest = [c for c in P.columns if c not in pick]
    rows = {"Billboard": "bb", "K-pop English part": "en", "K-pop Korean part": "ko"}
    parts = []
    for nm, r in rows.items():
        v = P.loc[r]
        es = pick + (["Other"] if rest else [])
        vals = [float(v[p]) for p in pick] + ([float(v[rest].sum())] if rest else [])
        parts.append(pd.DataFrame({"who": nm, "e": es, "v": vals}))
    d = pd.concat(parts, ignore_index=True)
    lv = pick + (["Other"] if rest else [])
    d["who"] = cat(d["who"], list(rows)[::-1])
    d["e"] = cat(d["e"], lv[::-1])
    d["lab"] = [f"{e}\n{pc(v, 1)}" if v >= .09 else pc(v, 1) if v >= .055 else "" for e, v in zip(d["e"], d["v"])]
    d["tc"] = np.where(d["e"].astype(str) == "Other", "#55534D", "white")
    cols = {**{e: d1.EPAL[e] for e in pick}, "Other": "#DDDAD2"}
    d, bars = hbars(d, "who", "v", fill="e", height=.6, stack=True, colour="white", size=0.4)
    return (ggplot(d) + bars
            + geom_text(aes(x="_xc", y="_y", label="lab", colour="tc"), family=KFONT, fontweight="bold", size=T(3.8))
            + yaxis(d["who"].cat.categories)
            + scale_colour_identity()
            + scale_fill_manual(values=cols, breaks=lv)
            + scale_x_continuous(labels=lambda xs: [f"{x * 100:g}%" for x in xs], expand=(0, 0))
            + labs(x="", y="", fill="") + theme_app(14)
            + theme(legend_position="bottom", axis_text_y=element_text(weight="bold", size=14, colour="#17181c"),
                    axis_text_x=element_text(size=12, colour="#3b3f47"),
                    legend_text=element_text(size=13, weight="bold", colour="#17181c"))
            + guides(fill=guide_legend(nrow=2)))


def rec1(d1, r):
    o = np.argsort(-r["p"], kind="stable")[:6]
    labs_ = [d1.E[i] for i in o]
    d = pd.DataFrame({"e": cat(labs_, labs_[::-1]), "v": r["p"][o]})
    d["lab"] = [pc(v) for v in d["v"]]
    d, bars = hbars(d, "e", "v", height=.6, fill_const=COL["B"])
    return (ggplot(d) + bars
            + geom_text(aes(x="_x1", y="_y", label="lab"), ha="left", nudge_x=0.005, family=KFONT, size=T(4))
            + yaxis(d["e"].cat.categories)
            + scale_x_continuous(labels=lambda xs: [f"{x * 100:g}%" for x in xs], expand=(0, 0, 0.3, 0))
            + labs(x="", y="") + theme_app(13))


def reclang(d1, L2):
    lab = [f"{k + 1}. {d1.SM['title'][j]}" for k, j in enumerate(L2["j"])]
    d = pd.concat([pd.DataFrame({"s": lab, "v": L2["sim"] * L2["share"], "g": "Part from English lyrics"}),
                   pd.DataFrame({"s": lab, "v": L2["sim"] * (1 - L2["share"]), "g": "Part from Korean lyrics"})])
    d["s"] = cat(d["s"], lab[::-1])
    d["g"] = cat(d["g"], ["Part from English lyrics", "Part from Korean lyrics"])
    d["g"] = cat(d["g"].astype(str), ["Part from Korean lyrics", "Part from English lyrics"])
    d, bars = hbars(d, "s", "v", fill="g", height=.62, stack=True)
    return (ggplot(d) + bars + yaxis(d["s"].cat.categories)
            + scale_fill_manual(values={"Part from English lyrics": COL["M"], "Part from Korean lyrics": "#f0b4b0"},
                                breaks=["Part from English lyrics", "Part from Korean lyrics"])
            + scale_x_continuous(labels=lambda xs: [f"{round(x * 100)}%" for x in xs])
            + labs(x="Similarity", y="") + theme_app(12))


def r2db(d1, efoc="Earnest"):
    cov = d1.res["link"]["cov"]
    d = cov[cov["n"] >= 10].sort_values("ratio", ascending=False, kind="stable").copy()
    d["e"] = cat(d["emotion"], list(d["emotion"])[::-1])
    d["lab"] = [f"{v:.2f}" for v in d["ratio"]]
    hl = d[d["emotion"] == efoc]
    return (ggplot(d, aes(y="e"))
            + geom_tile(data=hl, mapping=aes(x=0.105, y="e"), width=0.17, height=0.9, fill="#e3ecf0")
            + geom_segment(aes(x="bb", xend="melon", yend="e"), colour=COL["ghost"], size=1.2)
            + geom_point(aes(x="bb"), colour=COL["B"], size=3.2) + geom_point(aes(x="melon"), colour=COL["M"], size=3.2)
            + geom_text(aes(x=0.19, label="lab"), ha="right", family=KFONT, size=T(4))
            + coord_cartesian(xlim=(0.03, 0.19))
            + labs(x="Average distance to the 5 nearest songs (blue: among Billboard, red: to Melon)", y="") + theme_app())


def r2yr(d1):
    d = pd.DataFrame({"year": d1.years, "v": np.asarray(d1.res["link"]["rate"], float)})
    return (ggplot(d, aes("year", "v")) + geom_line(colour=COL["M"], size=0.9)
            + geom_line(data=lm_line(d, "year", "v"), linetype="dashed", colour=COL["M"])
            + scale_y_continuous(limits=(0, None)) + labs(x="", y="Avg recommendations per song") + theme_app())


def r2eng(d1):
    d = d1.res["link"]["eng"].copy()
    labs_ = [f"{g} ({int(n)} songs)" for g, n in zip(d["group"], d["n"])]
    d["g"] = cat(labs_, labs_[::-1])
    d["lab"] = [f"{v:.1f}×" for v in d["rate"]]
    d, bars = hbars(d, "g", "rate", height=.6, fill_const=COL["M"])
    return (ggplot(d) + bars
            + geom_text(aes(x="_x1", y="_y", label="lab"), ha="left", nudge_x=0.05, family=KFONT, size=T(4))
            + yaxis(d["g"].cat.categories)
            + scale_x_continuous(expand=(0, 0, 0.15, 0)) + labs(x="", y="") + theme_app())


# =====================================================================
#  scene.R: feature 1 map and appendix feature 1 graphs
# =====================================================================
def f1_map(d1, scene, emo, eng):
    r = d1.sc_recommend(scene, emo, eng)
    s = d1.SC["songs"]
    a = s[s["scene"] == scene].copy()
    a["v"] = a[emo] * 100
    a["inr"] = (a["eng_pct"] >= eng[0]) & (a["eng_pct"] <= eng[1])
    km = s[emo].mean() * 100
    ymin, ymax = min(a["v"].min(), km), max(a["v"].max(), km)
    pad = (ymax - ymin) * 0.06 + 0.5
    p = (ggplot(a, aes("eng_pct", "v"))
         + annotate("rect", xmin=eng[0], xmax=eng[1], ymin=ymin - pad, ymax=ymax + pad, fill="#fbe9df", alpha=.5)
         + geom_hline(yintercept=km, linetype="dashed", colour="#5b606a")
         + annotate("text", x=100, y=km, label=f"K-pop average {km:.1f}%", ha="right", va="bottom", family=KFONT,
                    size=T(3.6), colour="#5b606a")
         + geom_point(aes(colour="inr"), size=2.2, alpha=.75)
         + scale_colour_manual(values={True: "#9aa0aa", False: "#e4e6ea"}, guide=None)
         + scale_x_continuous(limits=(0, 100), labels=lambda xs: [f"{x:g}%" for x in xs])
         + scale_y_continuous(labels=lambda xs: [f"{x:g}%" for x in xs])
         + labs(x="English share of lyrics", y=f"{emo_en(emo)} share") + sc_theme(14)
         + theme(panel_grid_major_y=element_line(colour="#eceef1")))
    t = r["top"].copy()
    if len(t):
        t["v"] = t[emo] * 100
        t["rk"] = range(1, len(t) + 1)
        yr = max(a["v"].max() - a["v"].min(), 1)
        xs = list(t["eng_pct"].astype(float))
        e_, v_ = list(t["eng_pct"].astype(float)), list(t["v"])
        for i in range(1, len(t)):
            near = sum(abs(e_[j] - e_[i]) < 3 and abs(v_[j] - v_[i]) < yr * .05 for j in range(i))
            xs[i] = e_[i] + 3.4 * near
        t["xs"] = xs
        t["rk"] = t["rk"].astype(str)
        p = (p + geom_point(data=t, mapping=aes(x="xs", y="v"), colour=SCOL["ko"], size=6.5)
             + geom_text(data=t, mapping=aes(x="xs", y="v", label="rk"), colour="white", family=KFONT,
                         fontweight="bold", size=T(3.8)))
    return p


def a1_pool(d1):
    s = d1.SC["songs"].copy()
    labels = ["English <10%", "10–30%", "30% or more"]
    s["eb"] = pd.cut(s["eng_pct"], [-1, 10, 30, 101], labels=labels)
    n = s.groupby(["scene", "eb"], observed=False).size().reset_index(name="Freq")
    tot = n.groupby("scene")["Freq"].sum()
    order = list(tot.sort_values(kind="stable").index)
    n["scene"] = cat(n["scene"], order)
    n["eb"] = cat(n["eb"].astype(str), labels[::-1])
    tt = pd.DataFrame({"scene": cat(tot.index, order), "t": tot.values})
    tt["lab"] = [f"{int(v)} songs" for v in tt["t"]]
    n, bars = hbars(n, "scene", "Freq", fill="eb", height=.7, stack=True, colour="white", size=0.5)
    tt["_y"] = ycode(tt["scene"])
    return (ggplot(n) + bars
            + geom_text(data=tt, mapping=aes(x="t + 2", y="_y", label="lab"), ha="left",
                        family=KFONT, size=T(3.8), fontweight="bold")
            + yaxis(order)
            + scale_fill_manual(values={"English <10%": "#f3c6ad", "10–30%": "#9cc1ec", "30% or more": SCOL["en"]},
                                breaks=labels)
            + scale_x_continuous(limits=(0, 215), expand=(0, 0))
            + labs(x=f"Number of candidate songs ({len(s):,} K-pop songs with both a scene and emotions)", y="")
            + sc_theme(14) + theme(legend_position="top", axis_text_y=element_text(size=12.5, colour=SCOL["ink"])))


def a1_fit(d1):
    f = d1.SC_FIT.copy()
    f["k"] = [d1.fit_level(v) for v in f["top5"]]
    m = f.groupby(["scene", "k"]).size().reindex(
        pd.MultiIndex.from_product([d1.SC_SCENES, ["강함", "보통", "약함"]], names=["scene", "k"]), fill_value=0
    ).reset_index(name="Freq")
    ok = f.assign(s=f["top5"] >= 20).groupby("scene")["s"].sum()
    order = list(ok.reindex(sorted(ok.index)).sort_values(kind="stable").index)
    m["scene"] = cat(m["scene"], order)
    m["k"] = cat(m["k"], ["약함", "보통", "강함"])
    m["lab"] = [str(v) if v > 0 else "" for v in m["Freq"]]
    m, bars = hbars(m, "scene", "Freq", fill="k", height=.7, stack=True, colour="white", size=0.5)
    return (ggplot(m) + bars
            + geom_text(aes(x="_xc", y="_y", label="lab"), family=KFONT, size=T(3.7), fontweight="bold", colour="white")
            + yaxis(order)
            + scale_fill_manual(values={"강함": SCOL["ko"], "보통": "#f3c6ad", "약함": "#c9ccd2"},
                                labels={"강함": "Strong (20%+)", "보통": "Moderate (10–20%)", "약함": "Weak (<10%)"},
                                breaks=["강함", "보통", "약함"])
            + scale_x_continuous(breaks=[0, 6, 12, 18], expand=(0, 0))
            + labs(x="Number of the 18 emotions, by how much of that emotion the TOP 5 contain on average", y="")
            + sc_theme(14) + theme(legend_position="top", axis_text_y=element_text(size=12.5, colour=SCOL["ink"])))


# =====================================================================
#  scene_v8_plots.R (V8)
# =====================================================================
GRAY, INK, ORG, BLU, NAT = "#c9ccd2", SCOL["ink"], SCOL["ko"], SCOL["en"], SCOL["nat"]


def thm():
    return sc_theme(14) + theme(plot_title=element_text(weight="bold", size=15),
                                plot_subtitle=element_text(colour="#5b606a", size=12),
                                axis_text_y=element_text(size=13, colour=INK))


def sc2(xs):
    m = {**SCN_EN, "이별 3개 장면": "3 breakup scenes"}
    return [f"{m[x]}\n{x}" if x in m else x for x in map(str, xs)]


def dir_axis(lo, hi, y, left="← moves K-pop away from pop", right="moves K-pop closer to pop →"):
    return [annotate("text", x=lo, y=y, label=left, ha="left", family=KFONT, size=T(3.7), colour="#8a8f99",
                     fontweight="bold"),
            annotate("text", x=hi, y=y, label=right, ha="right", family=KFONT, size=T(3.7), colour=ORG,
                     fontweight="bold")]


class V8:
    def __init__(self, d1):
        self.d1 = d1
        S = d1.SC["scenes"]
        self.S = S[S["scene"] != "기타"].reset_index(drop=True)
        self.PTF = 1 - d1.SC_SUM["dist_2021_25"] / d1.SC_SUM["dist_2006_10"]

    def PT(self, x):
        return np.asarray(x, float) * self.PTF

    def wf(self, lab, d, cols, end_lab, end_col, dig=0,
           ylab="Emotion gap with pop songs\n(2006–10 = 100, 0 = same as pop)", start_lab="2006–10",
           end_note="Total", note_size=4.4):
        d = np.asarray(d, float)
        n = len(d)
        lv = 100 + np.cumsum(np.r_[0, d])
        st_, en = lv[:n], lv[1:]
        endv = en[-1]
        k = [start_lab] + list(lab) + [end_lab]
        hd, aw, hw = 5, .2, .36
        rows = []
        for j in range(n):
            s0, e = st_[j], en[j]
            dd = np.sign(e - s0)
            b = e - dd * min(hd, abs(e - s0) * .6)
            xj = j + 2
            for gx, gy, g in [([xj - aw, xj + aw, xj + aw, xj - aw], [s0, s0, b, b], f"b{j}"),
                              ([xj - hw, xj + hw, xj], [b, b, e], f"h{j}")]:
                rows.append(pd.DataFrame({"g": g, "col": cols[j], "x": gx, "y": gy}))
        ar = pd.concat(rows, ignore_index=True)
        fmt = lambda v: f"{abs(v):.{dig}f}"
        tx = pd.DataFrame({"x": np.arange(2, n + 2), "y": np.where(d <= 0, np.minimum(st_, en) - 3, np.maximum(st_, en) + 3),
                           "v": d})
        tx["lab"] = [f"{fmt(v)} pts narrowed" if v <= 0 else f"{fmt(v)} pts widened" for v in d]
        tx["va"] = np.where(d <= 0, "top", "bottom")
        tx["tc"] = np.where(d <= 0, "#b9471a", "#5b606a")
        bars = pd.DataFrame({"x": [1, n + 2], "y": [100, endv], "col": [GRAY, end_col],
                             "lab": ["100", f"{endv:.{dig}f}"]})
        seg = pd.DataFrame({"x": np.arange(1, n + 2) + .36, "xend": np.arange(1, n + 2) + 1 - .36,
                            "y": np.r_[100, en], "yend": np.r_[100, en]})
        p = (ggplot() + geom_hline(yintercept=0, colour="#8a8f99")
             + geom_col(data=bars, mapping=aes("x", "y", fill="col"), width=.62)
             + geom_text(data=bars, mapping=aes("x", "y + 3", label="lab"), va="bottom", family=KFONT, size=T(5.6),
                         fontweight="bold", colour=INK)
             + annotate("text", x=n + 2, y=endv / 2, label=f"{end_note}\n{100 - endv:.{dig}f} pts\nnarrowed",
                        family=KFONT, size=T(note_size), fontweight="bold", colour="white")
             + geom_polygon(data=ar, mapping=aes("x", "y", group="g", fill="col"))
             + geom_segment(data=seg, mapping=aes(x="x", xend="xend", y="y", yend="yend"), linetype="dotted",
                            colour="#8a8f99")
             + scale_fill_identity())
        for va in ("top", "bottom"):
            sub = tx[tx["va"] == va]
            if len(sub):
                p += geom_text(data=sub, mapping=aes("x", "y", label="lab", colour="tc"), va=va, family=KFONT,
                               size=T(4.3), fontweight="bold")
        return (p + scale_colour_identity()
                + scale_x_continuous(breaks=list(range(1, n + 3)), labels=k)
                + scale_y_continuous(limits=(0, 112), breaks=[0, 50, 100])
                + labs(x="", y=ylab) + thm()
                + theme(panel_grid_major_x=element_blank(), panel_grid_major_y=element_line(colour="#eceef1"),
                        axis_text_x=element_text(size=12, colour=INK), axis_title_y=element_text(size=12, colour="#5b606a")))

    # ---- introduction ----
    def g0_gap(self):
        s = self.d1.SC_SUM
        d0, d1_ = s["dist_2006_10"], s["dist_2021_25"]
        g = pd.DataFrame({"p": cat(["2006–10", "2021–25"], ["2021–25", "2006–10"]), "v": [100, 100 * d1_ / d0],
                          "f": [GRAY, INK]})
        g["lab"] = [f"{v:.0f}" for v in g["v"]]
        end = 100 * d1_ / d0
        g, bars = hbars(g, "p", "v", fill="f", height=.55)
        return (ggplot(g) + bars + scale_fill_identity() + yaxis(["2021–25", "2006–10"])
                + geom_text(aes(x="_x1", y="_y", label="lab"), ha="left", nudge_x=2, family=KFONT, size=T(5.5),
                            fontweight="bold")
                + annotate("segment", x=100, xend=end + 2, y=1.62, yend=1.62, arrow=arrow(length=.07, type="open"),
                           colour=ORG, size=.9)
                + annotate("text", x=75, y=1.62, label=f"{100 * (1 - d1_ / d0):.0f} pts narrower", family=KFONT,
                           size=T(4.6), colour=ORG, fontweight="bold", va="top", nudge_y=-0.08)
                + scale_x_continuous(limits=(0, 118), breaks=[0, 50, 100])
                + labs(x="Emotion gap between K-pop and pop songs (2006–10 = 100)", y="") + thm())

    def g0_parts(self):
        d = -self.PT(self.d1.SC["parts"]["pct"])
        return self.wf(["④ Scene mix\nchanged", "⑤ More English\nwithin scenes", "Emotions of\nKorean lyrics\nchanged",
                        "Emotions of\nEnglish lyrics\nchanged"], d, [ORG, BLU, "#e9b28f", "#9cc1ec"], "2021–25", INK)

    # ---- ④ ----
    def g4_1_share(self):
        s = self.S.copy()
        s["d"] = s["W1"] - s["W0"]
        s = s.sort_values("d", kind="stable")
        levels = list(s["scene"])[::-1]
        s["scene"] = cat(s["scene"], levels)
        s["col"] = np.where(s["d"] < 0, INK, ORG)
        ys = [i + 1 for i, l in enumerate(levels) if l in SEP3]
        s["x0"], s["x1"] = s["W0"] * 100, s["W1"] * 100
        s["lx"] = np.maximum(s["W0"], s["W1"]) * 100 + 1
        s["lab"] = [f"{a:.0f} → {b:.0f}" for a, b in zip(s["x0"], s["x1"])]
        return (ggplot(s, aes(y="scene"))
                + annotate("rect", xmin=0, xmax=41, ymin=min(ys) - .5, ymax=max(ys) + .5, fill="#fbe9df")
                + geom_segment(aes(x="x0", xend="x1", yend="scene", colour="col"), size=1.3,
                               arrow=arrow(length=.07, type="closed"))
                + geom_point(aes(x="x0"), colour="#9aa0aa", size=3)
                + geom_text(aes(x="lx", label="lab"), ha="left", family=KFONT, size=T(3.8))
                + scale_colour_identity() + scale_x_continuous(limits=(0, 41), breaks=[0, 10, 20, 30])
                + annotate("text", x=40.5, y=np.mean(ys), label="3 breakup-related scenes\ntotal 47 → 19", ha="right",
                           family=KFONT, size=T(3.9), fontweight="bold", colour="#c4511a")
                + labs(x="Scene weight: out of 100 K-pop emotion words,\nhow many came from songs of this scene", y="")
                + scale_y_discrete(labels=sc2) + thm())

    def g4_2_dist(self):
        ds = self.d1.sc_read("v8_scene_dist_two_periods.csv")
        d0 = self.d1.SC_SUM["dist_2006_10"]
        ds["idx"] = ds["dist"] / d0 * 100
        ds = ds.sort_values("idx", kind="stable")
        ds["scene"] = cat(ds["scene"], ds["scene"])
        a, b = "Scenes that shrank 2006–10 → 2021–25", "Scenes that grew 2006–10 → 2021–25"
        ds["k"] = np.where(ds["W1"] < ds["W0"], a, b)
        ds["lab"] = [f"{v:.0f}" for v in ds["idx"]]
        ds, bars = hbars(ds, "scene", "idx", fill="k", height=.62)
        return (ggplot(ds) + bars
                + geom_text(aes(x="idx + 5", y="_y", label="lab"), ha="left", family=KFONT, size=T(4.4),
                            fontweight="bold", colour=INK)
                + scale_fill_manual(values={a: INK, b: ORG}, breaks=[a, b])
                + scale_x_continuous(limits=(0, 330), breaks=[0, 100, 200, 300])
                + yaxis(ds["scene"].cat.categories, sc2)
                + labs(x="Emotion gap with pop songs\n(0 = same as pop, 100 = how different all K-pop in 2006–10 was from pop)",
                       y="") + thm() + theme(legend_position="top"))

    def g4_2b_pair(self):
        pe = self.d1.sc_read("v8_scene_pair_emotions.csv")
        pe["group"] = pe["group"].replace({"K-pop 전체": "All K-pop", "팝송": "Pop songs"})
        GR = ["이별 후 회상", "이별의 아픔", "헤어짐", "All K-pop", "Pop songs"]
        PAIR = {"Brooding": "이별 후 회상", "Sad": "이별의 아픔", "Mournful": "헤어짐"}
        pe["k"] = ["팝송" if g == "Pop songs" else "K-pop 전체" if g == "All K-pop" else "짝" if PAIR[e] == g
                   else "다른 이별 장면" for g, e in zip(pe["group"], pe["emotion"])]
        pe["group"] = cat(pe["group"], GR[::-1])
        pe["emotion"] = cat(pe["emotion"], list(PAIR))
        pe["lab"] = [f"{v:.1f}%" for v in pe["pct"]]
        bold, plain = pe[pe["k"] == "짝"], pe[pe["k"] != "짝"]
        pe, bars = hbars(pe, "group", "pct", fill="k", height=.66)
        bold, plain = pe[pe["k"] == "짝"], pe[pe["k"] != "짝"]
        return (ggplot(pe) + bars
                + geom_text(data=bold, mapping=aes(x="pct + 1", y="_y", label="lab"), ha="left", family=KFONT,
                            size=T(3.8), fontweight="bold")
                + geom_text(data=plain, mapping=aes(x="pct + 1", y="_y", label="lab"), ha="left", family=KFONT,
                            size=T(3.8))
                + yaxis(GR[::-1], sc2)
                + facet_wrap("~emotion", nrow=1)
                + scale_fill_manual(values={"짝": ORG, "다른 이별 장면": "#f3c6ad", "K-pop 전체": GRAY, "팝송": BLU},
                                    guide=None)
                + scale_x_continuous(limits=(0, 44), breaks=[0, 10, 20, 30],
                                     labels=lambda xs: [f"{x:g}%" for x in xs], expand=(0, 0))
                + labs(x="Share of this emotion among those songs' emotion words", y="")
                + thm() + theme(strip_text=element_text(size=14, weight="bold", colour=INK, ha="left"),
                                panel_spacing_x=0.03))

    def g4_3_waterfall(self):
        cm = dict(zip(self.S["scene"], self.S["comp"]))
        v = [sum(cm[s] for s in SEP3), cm["자연·풍경"], cm["밤 감성"] + cm["감정 고백"]]
        v.append(self.d1.SC["parts"]["pct"].iloc[0] - sum(v))
        d = -self.PT(v)
        return self.wf(["3 breakup\nscenes shrank", "Nature & Scenery\n(자연·풍경)\ngrew",
                        "Night Mood ·\nConfession grew\n(밤 감성·감정 고백)", "Other scenes"], d,
                       [ORG if x <= 0 else "#8a8f99" for x in d], "Gap with only\nscene mix changes", "#4f6585",
                       dig=1, end_note="Scene mix:", note_size=3.7)

    def _dodge_bars(self, dd, ycol, cats, colors, xlim, xlab, ylabels=None, fmt="{:.1f} pts", text_size=4,
                    width=.66, hl=None, bold=True):
        dd = dd.copy()
        dd["lab"] = [fmt.format(v).replace("-", "−") for v in dd["v"]]
        levels = list(dd[ycol].cat.categories)
        dd, bars = hbars(dd, ycol, "v", fill="k", height=width, dodge=.72, groups=list(cats))
        dd["lx"] = np.where(dd["v"] >= 0, dd["v"] + .5, dd["v"] - .5)
        p = ggplot(dd)
        if hl is not None:
            p += annotate("rect", xmin=xlim[0], xmax=xlim[1], ymin=hl - .5, ymax=hl + .5, fill="#fbe9df")
        p += bars
        for ha, sub in (("left", dd[dd["v"] >= 0]), ("right", dd[dd["v"] < 0])):
            if len(sub):
                p += geom_text(data=sub, mapping=aes(x="lx", y="_y", label="lab"), ha=ha, family=KFONT,
                               size=T(text_size), fontweight="bold" if bold else "normal")
        p += scale_fill_manual(values=dict(zip(cats, colors)), breaks=cats)
        p += scale_x_continuous(limits=xlim)
        p += labs(x=xlab, y="")
        p += yaxis(levels, ylabels)
        return p + thm() + theme(legend_position="top")

    def g4_4_count_vs_within(self):
        sc = self.d1.SC["scenes"]
        e3 = sc[sc["scene"].isin(SEP3)].copy()
        e3["other"] = self.PT(e3["mix"] + e3["ko"] + e3["en"])
        e3["comp"] = self.PT(e3["comp"])
        a, b = "Scene weight shrank", "Emotions·English changed within the scene"
        dd = pd.concat([pd.DataFrame({"scene": e3["scene"], "v": e3["comp"], "k": a}),
                        pd.DataFrame({"scene": e3["scene"], "v": e3["other"], "k": b}),
                        pd.DataFrame({"scene": "3 scenes combined", "v": [e3["comp"].sum(), e3["other"].sum()], "k": [a, b]})])
        dd["scene"] = cat(dd["scene"], (["3 scenes combined"] + SEP3)[::-1])
        dd["k"] = cat(dd["k"], [a, b])
        return self._dodge_bars(dd, "scene", [a, b], [ORG, GRAY], (0, 44),
                                "Points of gap with pop narrowed (2006–10 = 100)", ylabels=sc2)

    def g4_t_sad(self):
        sp = self.d1.sc_read("v8_emo_split_pooled.csv")
        sp = sp[sp["emotion"] == "Sad"].iloc[0]
        ks = ["Scene mix changed", "Less sad\nwithin the same scene", "Total"]
        q = pd.DataFrame({"k": cat(ks, ks), "v": [sp["comp"], sp["within"], sp["comp"] + sp["within"]]})
        q["lab"] = [f"−{abs(v):.1f}%p" for v in q["v"]]
        return (ggplot(q, aes("k", "v", fill="k")) + geom_hline(yintercept=0, colour="#8a8f99") + geom_col(width=.55)
                + geom_text(aes(y="v - 0.25", label="lab"), va="top", family=KFONT, size=T(4.4), fontweight="bold",
                            colour=INK)
                + scale_y_continuous(labels=lambda xs: [f"{x:g}%p" for x in xs], limits=(-6.2, 0))
                + scale_fill_manual(values=[ORG, GRAY, INK], guide=None)
                + labs(x="", y="Change in Sad share",
                       subtitle=f"Sad among K-pop emotion words {sp['p0']:.1f}% → {sp['p1']:.1f}% (emotion-word basis)")
                + thm() + theme(panel_grid_major_x=element_blank()))

    # ---- ⑤ ----
    def g5_1_eng(self):
        s = self.S.copy()
        s["dd"] = s["en1"] - s["en0"]
        s = s.sort_values("dd", kind="stable")
        s["scene"] = cat(s["scene"], s["scene"])
        s["top"] = s["dd"].rank(ascending=False, method="average") <= 3
        s["x0"], s["x1"] = s["en0"] * 100, s["en1"] * 100
        s["lx"] = np.maximum(s["en0"], s["en1"]) * 100 + 1.2
        s["lab"] = [f"{a:.0f}% → {b:.0f}%" for a, b in zip(s["x0"], s["x1"])]
        return (ggplot(s, aes(y="scene"))
                + geom_segment(aes(x="x0", xend="x1", yend="scene", colour="top"), size=1.3,
                               arrow=arrow(length=.07, type="closed"))
                + geom_point(aes(x="x0"), colour="#9aa0aa", size=3)
                + geom_text(data=s[s["top"]], mapping=aes(x="lx", label="lab"), ha="left", family=KFONT,
                            size=T(3.8), fontweight="bold")
                + geom_text(data=s[~s["top"]], mapping=aes(x="lx", label="lab"), ha="left", family=KFONT, size=T(3.8))
                + scale_colour_manual(values={True: BLU, False: "#aab0ba"}, guide=None)
                + scale_x_continuous(limits=(0, 72), labels=lambda xs: [f"{x:g}%" for x in xs])
                + labs(x="English share of the emotion words in that scene's songs", y="")
                + scale_y_discrete(labels=sc2) + thm())

    def _signed_bars(self, m, col, fillcol, xlim, xlab, colors, step=.1):
        m = m.copy()
        m["lab"] = [f"{v:.1f} pts".replace("-", "−") for v in m[col]]
        levels = list(m["lab_y"].cat.categories)
        m, bars = hbars(m, "lab_y", col, fill=fillcol, height=.62)
        m["_x0"], m["_x1"] = np.minimum(0, m[col]), np.maximum(0, m[col])
        m, bars = m, geom_rect(data=m, mapping=aes(xmin="_x0", xmax="_x1", ymin="_ymin", ymax="_ymax", fill=fillcol))
        m["lx"] = np.where(m[col] >= 0, m[col] + step, m[col] - step)
        p = ggplot(m) + geom_vline(xintercept=0, colour="#8a8f99") + bars
        for ha, sub in (("left", m[m[col] >= 0]), ("right", m[m[col] < 0])):
            if len(sub):
                p += geom_text(data=sub, mapping=aes(x="lx", y="_y", label="lab"), ha=ha, family=KFONT, size=T(3.8))
        n = len(m)
        return (p + scale_fill_manual(values=colors, guide=None) + scale_x_continuous(limits=xlim)
                + dir_axis(xlim[0], xlim[1], n + .85) + yaxis(levels, sc2, add=(.6, 1.1))
                + labs(x=xlab, y="") + thm())

    def g5_2_mix(self):
        m = self.d1.SC["scenes"].copy()
        m["mix"] = self.PT(m["mix"])
        m["lab_y"] = np.where(m["scene"] == "기타", "No dominant scene", m["scene"])
        m = m.sort_values("mix", kind="stable")
        m["lab_y"] = cat(m["lab_y"], m["lab_y"])
        m["f"] = np.where(m["scene"].isin(["끌림·설렘의 순간", "자기 주장·당당함"]), "a", np.where(m["mix"] >= 0, "b", "c"))
        return self._signed_bars(m, "mix", "f", (-1.4, 5.6),
                                 f"Points of gap with pop narrowed (sum = {self.PT(self.d1.SC['parts']['pct'].iloc[1]):.1f} pts)",
                                 {"a": BLU, "b": "#9cc1ec", "c": GRAY})

    def g5_3a_trend(self):
        a = self.d1.sc_read("v8_sa_year_word.csv")
        am = self.d1.sc_read("v8_sa_per_word.csv")
        am["x"] = [2008, 2013, 2018, 2023]
        am["lab"] = [f"{v:.1f}%" for v in am["word"]]
        return (ggplot() + geom_col(data=am, mapping=aes("x", "word"), width=4.2, fill="#f6c3a6")
                + geom_text(data=am, mapping=aes("x", "word + 0.4", label="lab"), va="bottom", family=KFONT, size=T(4.6),
                            fontweight="bold", colour="#c4511a")
                + geom_point(data=a, mapping=aes("year", "word"), colour="#8a8f99", size=1.8)
                + scale_x_continuous(breaks=list(am["x"]), labels=list(am["per"]))
                + scale_y_continuous(labels=lambda xs: [f"{x:g}%" for x in xs], limits=(0, 25))
                + labs(x="", y="Self-Assertion (당당함) scene weight\n(emotion-word basis)") + thm()
                + theme(panel_grid_major_x=element_blank()))

    def _t2(self):
        T2 = self.d1.sc_read("v8_sa_two_periods.csv")
        return T2[T2["period"] != "2011–20"].reset_index(drop=True)

    def g5_3b_compare(self):
        T2 = self._t2()
        a, b_ = "Self-Assertion (당당함) songs", "Other K-pop songs"
        xl = [f"{p}\n(Self-Assertion: {int(n)} songs)" for p, n in zip(T2["period"], T2["n"])]
        b = pd.concat([pd.DataFrame({"per": xl, "v": T2["sum_sc"] * 100, "k": a}),
                       pd.DataFrame({"per": xl, "v": T2["other"] * 100, "k": b_})])
        b["k"] = cat(b["k"], [a, b_])
        b["per"] = cat(b["per"], xl)
        b["lab"] = [f"{v:.1f}%" for v in b["v"]]
        dodge = position_dodge(.7)
        return (ggplot(b, aes("per", "v", fill="k")) + geom_col(position=dodge, width=.62)
                + geom_text(aes(y="v + 0.3", label="lab"), position=dodge, va="bottom", family=KFONT, size=T(4))
                + scale_fill_manual(values=[ORG, GRAY])
                + scale_y_continuous(labels=lambda xs: [f"{x:g}%" for x in xs], limits=(0, 21))
                + labs(x="", y="Gleeful·Confident share\nof emotion words") + thm() + theme(panel_grid_major_x=element_blank()))

    def g5_3c_lang(self):
        T2 = self._t2()
        a, b = "In Korean words", "In English words"
        c2 = pd.concat([pd.DataFrame({"x": [1, 2], "v": T2["ko"] * 100, "k": a}),
                        pd.DataFrame({"x": [1, 2], "v": T2["en"] * 100, "k": b})], ignore_index=True)
        c2["k"] = cat(c2["k"], [a, b])
        c2["lab"] = [f" {v:.1f}%" for v in c2["v"]]
        c2["lx"] = np.where(c2["x"] == 1, c2["x"] - 0.06, c2["x"] + 0.06)
        return (ggplot(c2, aes("x", "v", colour="k")) + geom_line(size=1.4) + geom_point(size=3.6)
                + geom_text(data=c2[c2["x"] == 1], mapping=aes(x="lx", label="lab"), ha="right", family=KFONT,
                            size=T(4.2), fontweight="bold", show_legend=False)
                + geom_text(data=c2[c2["x"] == 2], mapping=aes(x="lx", label="lab"), ha="left", family=KFONT,
                            size=T(4.2), fontweight="bold", show_legend=False)
                + scale_colour_manual(values=[ORG, BLU])
                + scale_x_continuous(breaks=[1, 2], labels=list(T2["period"]), expand=(.35, 0))
                + scale_y_continuous(labels=lambda xs: [f"{x:g}%" for x in xs], limits=(0, 14))
                + labs(x="", y="Gleeful·Confident share\nof emotion words") + thm() + theme(panel_grid_major_x=element_blank()))

    # ---- ⑥ ----
    def g6_1_dreamy(self):
        mo = self.d1.SC["emo"]
        mo = mo[mo["emotion"] == "Dreamy"].iloc[0]
        ks = ["K-pop 2006–10", "K-pop 2021–25", "Pop songs (20-yr avg)"]
        g = pd.DataFrame({"g": cat(ks, ks), "v": np.array([mo["k0"], mo["k1"], mo["bb"]]) * 100})
        g["lab"] = [f"{v:.1f}%" for v in g["v"]]
        return (ggplot(g, aes("g", "v", fill="g")) + geom_col(width=.55)
                + geom_text(aes(y="v + 0.15", label="lab"), va="bottom", family=KFONT, size=T(5.4), fontweight="bold")
                + scale_fill_manual(values=[GRAY, NAT, BLU], guide=None)
                + scale_y_continuous(labels=lambda xs: [f"{x:g}%" for x in xs], limits=(0, 8.2))
                + labs(x="", y="Dreamy share of emotion words") + thm()
                + theme(panel_grid_major_x=element_blank(), axis_text_x=element_text(size=13, colour=INK)))

    def g6_2_dreamy_scene(self):
        dr = self.d1.SC["dreamy"]
        dr = dr[dr["pct"].abs() >= .5].copy()
        dr["pct"] = self.PT(dr["pct"])
        dr["lab_y"] = np.where(dr["scene"] == "기타", "No dominant scene", dr["scene"])
        dr = dr.sort_values("pct", ascending=False, kind="stable")
        dr["lab_y"] = cat(dr["lab_y"], dr["lab_y"])
        dr["f"] = dr["scene"] == "자연·풍경"
        tot = self.PT(self.d1.SC["emo"].loc[self.d1.SC["emo"]["emotion"] == "Dreamy", "pct"].iloc[0])
        return self._signed_bars(dr, "pct", "f", (-4.2, 1.2),
                                 f"Points of gap with pop narrowed (negative = widened; Dreamy total {tot:.1f} pts)".replace("-", "−"),
                                 {True: NAT, False: GRAY}, step=.08)

    # ---- appendix ----
    def ga2_chain_dist(self):
        cd = pd.DataFrame({"per": ["2006–10", "2011–15", "2016–20", "2021–25"],
                           "v": np.array([0.0237, 0.0153, 0.0190, 0.0111]) / 0.0237 * 100})
        cd["x"] = [1, 2, 3, 4]
        cd["end"] = cd["x"].isin([1, 4])
        cd["lab"] = [f"{v:.0f}" for v in cd["v"]]
        return (ggplot(cd, aes("x", "v")) + geom_line(colour="#9aa0aa", size=1.1)
                + annotate("segment", x=1, xend=4, y=100, yend=cd["v"].iloc[3], colour=ORG, size=1, linetype="dashed")
                + geom_point(aes(colour="end"), size=4.2)
                + scale_colour_manual(values={True: INK, False: "#9aa0aa"}, guide=None)
                + geom_text(aes(y="v + 4", label="lab"), va="bottom", family=KFONT, size=T(4.8), fontweight="bold")
                + annotate("text", x=2.5, y=58, label="Drifted apart again midway", family=KFONT, size=T(3.9),
                           colour="#5b606a")
                + annotate("text", x=3.45, y=106, label="Orange dashes = main text ④–⑥: first vs last only",
                           family=KFONT, size=T(3.9), colour=ORG, fontweight="bold")
                + scale_x_continuous(breaks=[1, 2, 3, 4], labels=list(cd["per"]), expand=(0, .35))
                + scale_y_continuous(limits=(0, 118), breaks=[0, 50, 100])
                + labs(x="", y="Emotion gap with pop songs\n(2006–10 = 100)") + thm()
                + theme(panel_grid_major_x=element_blank(), axis_text_x=element_text(size=13, colour=INK)))

    def ga2_chain_parts(self):
        cp = self.d1.sc_read("v8_chain_parts.csv")
        parts = ["Scene mix", "English share\nwithin scenes", "Emotions of\nKorean lyrics", "Emotions of\nEnglish lyrics"]
        a, b = "First vs last only (main text)", "Chaining four 5-year periods"
        pp_ = pd.concat([pd.DataFrame({"part": parts, "v": self.PT(cp["두 끝"]), "k": a}),
                         pd.DataFrame({"part": parts, "v": self.PT(cp["네 구간 이어 붙이기"]), "k": b})])
        pp_["part"] = cat(pp_["part"], parts[::-1])
        pp_["k"] = cat(pp_["k"], [a, b])
        return self._dodge_bars(pp_, "part", [a, b], [INK, ORG], (0, 25),
                                "Points of gap with pop narrowed (2006–10 = 100)", fmt="{:.0f} pts", width=.7)

    def ga3_checks(self):
        ck = self.d1.sc_read("v8_apx_checks.csv")
        ck["scene"] = ck["scene"].replace({"자기 주장·당당함": "당당함"})
        ck["scene"] = cat(ck["scene"], ["이별 3개 장면", "이별의 아픔", "헤어짐", "이별 후 회상", "자연·풍경", "당당함"][::-1])
        a, b = "Genre mix held fixed", "English share·lyric length\nmix held fixed"
        ck["check"] = cat(np.where(ck["check"] == "장르", a, b), [a, b])
        return (ggplot(ck, aes(y="scene"))
                + geom_segment(aes(x="p0", xend="p1", yend="scene"), colour=INK, size=1.1,
                               arrow=arrow(length=.065, type="closed"))
                + geom_point(aes(x="p0"), colour="#9aa0aa", size=3)
                + geom_point(aes(x="p1_fixed"), shape="o", colour=ORG, fill="none", stroke=1.8, size=4.6)
                + facet_wrap("~check", nrow=1)
                + scale_x_continuous(limits=(0, 50), breaks=[0, 10, 20, 30, 40], labels=lambda xs: [f"{x:g}%" for x in xs])
                + labs(x="Scene weight (emotion-word basis)", y="") + scale_y_discrete(labels=sc2) + thm()
                + theme(strip_text=element_text(size=13.5, weight="bold", colour=INK, ha="left"), panel_spacing_x=0.04))

    def ga2_chain_scenes(self):
        cs = self.d1.sc_read("v8_chain_scenes.csv")
        cs["lab_y"] = np.where(cs["scene"] == "기타", "No dominant scene",
                               np.where(cs["scene"] == "자기 주장·당당함", "당당함", cs["scene"]))
        e3 = cs["scene"].isin(SEP3)
        A, B = self.PT(cs["두 끝 합계"]), self.PT(cs["이어 붙인 합계"])
        top = pd.DataFrame({"lab_y": ["3 breakup scenes combined"], "a": [A[e3].sum()], "b": [B[e3].sum()]})
        rest = pd.DataFrame({"lab_y": cs["lab_y"], "a": A, "b": B}).sort_values("a", ascending=False, kind="stable")
        cs2 = pd.concat([top, rest], ignore_index=True)
        lv = list(cs2["lab_y"])[::-1]
        a, b = "First vs last only (main text)", "Chaining four 5-year periods"
        cl = pd.concat([pd.DataFrame({"lab_y": cs2["lab_y"], "v": cs2["a"], "k": a}),
                        pd.DataFrame({"lab_y": cs2["lab_y"], "v": cs2["b"], "k": b})])
        cl["lab_y"] = cat(cl["lab_y"], lv)
        cl["k"] = cat(cl["k"], [a, b])
        yb = lv.index("3 breakup scenes combined") + 1
        p = self._dodge_bars(cl, "lab_y", [a, b], [INK, ORG], (-13.5, 54),
                             "Points of gap with pop narrowed\n(sum of four factors per scene; negative = widened)",
                             ylabels=sc2, fmt="{:.0f} pts", text_size=3.5, width=.72, hl=yb, bold=False)
        return p + geom_vline(xintercept=0, colour="#8a8f99")
