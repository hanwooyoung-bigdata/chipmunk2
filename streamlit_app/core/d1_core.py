"""
Data 1 (lyrics emotions and scenes): the Python version of pre_final_final/R
(helpers.R, ui_parts.R, scene.R) and the Data 1 part of app.R section 2.
Results come from cache/d1_results.pkl (made from pre_final_final/cache/results.rds by
tools/convert_rds.py), the scene tables from pre_final_final/scene_data/*.csv, and the fixed
HTML text from cache/d1_html.json (tools/export_d1_html.R).
"""
import json
import pickle
import urllib.parse

import numpy as np
import pandas as pd
import streamlit as st

from common import CACHE_DIR, ROOT

D1_DIR = ROOT / "pre_final_final"
SC_DIR = D1_DIR / "scene_data"

# ---- names shown on screen (helpers.R) --------------------------------------
EMO_EN = {"평온": "Calm", "몽환": "Dreamy", "로맨틱": "Romantic", "진심": "Earnest", "희망": "Hopeful",
          "행복": "Glad", "쾌활": "Cheerful", "신남": "Gleeful", "흥분": "Excited", "자신감": "Confident",
          "분노": "Angry", "공격적": "Aggressive", "불안": "Anxious", "비관": "Cynical", "우울": "Gloomy",
          "슬픔": "Sad", "비탄": "Mournful", "비탄·이별": "Mournful", "생각에 잠김·그리움": "Brooding", "그리움": "Brooding"}
LAB_EN = {"빌보드": "Billboard", "K-pop 영어 0%": "K-pop, 0% English", "K-pop 영어 0–50%": "K-pop, 0–50% English",
          "K-pop 영어 50% 이상": "K-pop, 50%+ English", "영어 0%": "0% English", "영어 0–50%": "0–50% English",
          "영어 50% 이상": "50%+ English", "50% 이상": "50%+", "영어 1% 미만": "<1% English", "영어 1–30%": "1–30% English",
          "영어 30% 이상": "30%+ English"}
RELABEL = {**EMO_EN, **LAB_EN}

SCN_EN = {"썸": "Almost Dating", "끌림·설렘의 순간": "Moment of Attraction", "끌림·설렘": "Attraction",
          "밤 감성": "Night Mood", "감정 고백": "Confession", "이별 후 회상": "Post-Breakup Memories",
          "자기 주장·당당함": "Self-Assertion", "당당함": "Self-Assertion", "존댓말 발라드체": "Honorific Ballad Style",
          "밀당·투정": "Push & Pull", "밀당": "Push & Pull", "헤어짐": "Breaking Up", "자연·풍경": "Nature & Scenery",
          "이별의 아픔": "Heartbreak", "이별": "Breakup", "기타": "No dominant scene"}

COL = {"M": "#e3120b", "B": "#2e6f8e", "ghost": "#b9c3ca", "ink": "#121212", "mute": "#5b6670"}
SCOL = {"ink": "#17181c", "sub": "#8a8f99", "grid": "#eceef1", "en": "#2370cd", "ko": "#e0662a",
        "nat": "#7a4fc4", "hi": "#c0306b", "lo": "#4f6585"}
SEP3 = ["이별의 아픔", "헤어짐", "이별 후 회상"]


def _ren(v, m):
    return m.get(v, v) if isinstance(v, str) else v


def relabel(x, m=RELABEL):
    """Replace names that match the map in values, names, index and columns (R: relabel)."""
    if isinstance(x, dict):
        return {_ren(k, m): relabel(v, m) for k, v in x.items()}
    if isinstance(x, list):
        return [relabel(v, m) for v in x]
    if isinstance(x, pd.DataFrame):
        x = x.copy()
        x.columns = [_ren(c, m) for c in x.columns]
        x.index = [_ren(i, m) for i in x.index]
        for c in x.columns:
            if not pd.api.types.is_numeric_dtype(x[c]) and not pd.api.types.is_bool_dtype(x[c]):
                x[c] = [_ren(v, m) for v in x[c]]
        return x
    if isinstance(x, pd.Series):
        x = x.copy()
        x.index = [_ren(i, m) for i in x.index]
        if not pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
            x = x.map(lambda v: _ren(v, m))
        return x
    if isinstance(x, np.ndarray) and x.dtype.kind in "OU":
        return np.array([_ren(str(v), m) for v in x])
    if isinstance(x, str):
        return _ren(x, m)
    return x


def emo_en(x):
    return relabel(x, EMO_EN)


def scn_en(s):
    s = str(s)
    if s == "기타":
        return "No dominant scene"
    e = SCN_EN.get(s)
    return s if e is None else f"{e} ({s})"


def scn(x):
    return f"<span class='scn'>{scn_en(x)}</span>"


def emo(x):
    return f"<span class='emo'>{emo_en(x)}</span>"


# ---- number formats (helpers.R) ---------------------------------------------
def _f(x):
    return float(np.asarray(x).ravel()[0]) if np.ndim(x) else float(x)


def pc(x, d=1):
    return f"{_f(x) * 100:.{d}f}%"


def pp(x, d=1):
    v = round(_f(x) * 100, d)
    sign = "+" if v > 0 else "−" if v < 0 else ""
    return f"{sign}{abs(v):.{d}f}"


def num(x, d=3):
    return f"{_f(x):.{d}f}"


def pval(p):
    p = _f(p)
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def sgn(v, d=1):
    v = float(v)
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.{d}f}"


def one(x):
    """Length-1 R vector -> Python scalar."""
    a = np.asarray(x).ravel()
    v = a[0]
    return v.item() if hasattr(v, "item") else v


TXT = {
    "cos": "Distance = 1 − cosine similarity. Cosine similarity = Σ(a × b) ÷ (√Σa² × √Σb²), where a and b are the 18 "
           "emotion shares of two songs (or two means).",
}

# emotion colors (app.R EPAL), the 7 shown first, the 6 that changed most
_EPAL_KO = {"로맨틱": "#D4537E", "신남": "#E24B4A", "자신감": "#EF9F27", "희망": "#1D9E75",
            "비탄": "#185FA5", "슬픔": "#7F77DD", "생각에 잠김·그리움": "#639922",
            "평온": "#85B7EB", "몽환": "#AFA9EC", "진심": "#BA7517", "행복": "#F0997B",
            "쾌활": "#97C459", "흥분": "#D85A30", "분노": "#A32D2D", "공격적": "#5F5E5A",
            "불안": "#0F6E56", "비관": "#888780", "우울": "#534AB7"}


class D1:
    def __init__(self):
        with open(CACHE_DIR / "d1_results.pkl", "rb") as f:
            res = relabel(pickle.load(f))
        self.res = res
        self.E = [str(e) for e in res["EMO"]]
        self.years = np.asarray(res["years"]).astype(int)
        self.n = res["n"]
        epal = {EMO_EN.get(k, k): v for k, v in _EPAL_KO.items()}
        self.EPAL = {e: epal.get(e, "#9A9992") for e in self.E}
        self.DEF7 = [e for e in ["Romantic", "Gleeful", "Confident", "Hopeful", "Mournful", "Sad", "Brooding"] if e in self.E]
        self.V = res["conf"]["valid"]
        self.cv = res["conv"]
        self.OV = res["overview"]
        self.K = res["kpop"]
        self.tr = self.K["trend"]
        self.EM0 = res["engemo"]
        self.CF = res["cf"]
        self.CFa = self.CF["actual"].iloc[0] - self.CF["actual"].iloc[-1]
        self.CFf = self.CF["actual"].iloc[0] - self.CF["frozen"].iloc[-1]
        self.SB = res["songs"]["B"].reset_index(drop=True)
        self.SM = res["songs"]["M"].reset_index(drop=True)
        self.QB = self.SB[self.E].to_numpy(float)
        self.CM = self.SM[self.E].to_numpy(float)
        self.ENM = res["songs"]["enM"][self.E].to_numpy(float)
        self.KOM = res["songs"]["koM"][self.E].to_numpy(float)

        # ---- scene analysis tables (scene.R) ----
        def sc_read(f, **kw):
            return emo_en(pd.read_csv(SC_DIR / f, encoding="utf-8", **kw))
        self.sc_read = sc_read
        files = dict(parts="scene_route_parts.csv", scenes="scene_route_scenes.csv", emo="scene_emo_route.csv",
                     split="scene_emo_split.csv", dist="scene_dist.csv", genre="scene_genre.csv",
                     checks="scene_checks.csv", sa_share="scene_selfassert_share.csv", sa_lang="scene_selfassert_lang.csv",
                     sa_words="scene_selfassert_words.csv", dreamy="scene_dreamy_by_scene.csv", lift="scene_emotion_lift.csv",
                     songs="scene_rec_songs.csv", summary="scene_summary.csv", cats="scene_categories.csv")
        self.SC = {k: sc_read(v) for k, v in files.items()}
        self.SC_SUM = dict(zip(self.SC["summary"]["key"], self.SC["summary"]["value"].astype(float)))
        self.SC_EMO = [c for c in self.SC["songs"].columns
                       if c not in ("title", "artist", "year", "eng_pct", "scene", "emo_words")]
        self.SC_SCENES = list(self.SC["lift"]["scene"])
        self.SC_LIFT2 = sc_read("v8_lift_two_periods.csv", index_col=0)

        # TOP 5 of all scene x emotion combinations (no English filter)
        rows = []
        for sc in self.SC_SCENES:
            smean = self.SC["songs"][self.SC["songs"]["scene"] == sc]
            for e in self.SC_EMO:
                t = self.sc_recommend(sc, e)["top"]
                rows.append(dict(scene=sc, emo=e, top5=t[e].mean() * 100, smean=smean[e].mean() * 100))
        self.SC_FIT = pd.DataFrame(rows)

        with open(CACHE_DIR / "d1_html.json", encoding="utf-8") as f:
            self.HTML = json.load(f)

    # feature 1: scene + emotion + English share -> TOP 5 (scene.R sc_recommend)
    def sc_recommend(self, scene, emo, eng=(0, 100)):
        s = self.SC["songs"]
        allv = s[s["scene"] == scene]
        pool = allv[(allv["eng_pct"] >= eng[0]) & (allv["eng_pct"] <= eng[1])]
        top = pool.assign(_a=-pool[emo], _b=-pool["emo_words"]).sort_values(["_a", "_b"], kind="stable").head(5)
        return dict(top=top.drop(columns=["_a", "_b"]), n_all=len(allv), n_pool=len(pool),
                    mean_all=allv[emo].mean(), mean_kpop=s[emo].mean())

    @staticmethod
    def fit_level(v):
        return "강함" if v >= 20 else "보통" if v >= 10 else "약함"

    # feature 2: Billboard song -> 5 K-pop songs (app.R rec())
    def rec(self, i):
        p = self.QB[i]
        t = int(np.argmax(p))
        sim = (self.CM @ p) / (np.sqrt((self.CM ** 2).sum(axis=1)) * np.sqrt((p ** 2).sum()))
        top = np.argmax(self.CM, axis=1)
        cand = np.where(top == t)[0]
        picks = list(cand[np.argsort(-sim[cand], kind="stable")][:min(5, len(cand))])
        fb = [False] * len(picks)
        if len(picks) < 5:
            other = [j for j in np.argsort(-sim, kind="stable") if j not in set(cand)][:5 - len(picks)]
            picks += other
            fb += [True] * len(other)
        return dict(i=i, p=p, t=t, sim=sim, cand=cand, picks=picks, fb=fb)

    def reclang(self, r):
        p, j = r["p"], r["picks"]
        wEn = self.ENM[j] @ p
        wKo = self.KOM[j] @ p
        share = np.where(wEn + wKo > 0, wEn / np.where(wEn + wKo > 0, wEn + wKo, 1), 0)
        top = []
        for k in j:
            ct = p * (self.ENM[k] + self.KOM[k])
            o = np.argsort(-ct, kind="stable")[:2]
            top.append([self.E[o[0]], "English" if self.ENM[k, o[0]] >= self.KOM[k, o[0]] else "Korean",
                        self.E[o[1]], "English" if self.ENM[k, o[1]] >= self.KOM[k, o[1]] else "Korean"])
        return dict(j=j, sim=r["sim"][j], share=share, top=top)


@st.cache_resource(show_spinner="Loading Data 1 ...")
def get_d1():
    return D1()


# ---- recommendation card (scene.R rec_card) ----------------------------------
SC_EMO_GROUP = emo_en({"로맨틱": "hi", "슬픔": "lo", "비탄·이별": "lo", "생각에 잠김·그리움": "lo", "우울": "lo",
                       "비관": "lo", "불안": "lo", "신남": "ko", "흥분": "ko", "자신감": "ko", "쾌활": "ko",
                       "행복": "en", "희망": "en", "진심": "en", "평온": "en", "몽환": "nat", "분노": "ink", "공격적": "ink"})


def youtube_url(artist, title):
    return "https://www.youtube.com/results?search_query=" + urllib.parse.quote(f"{artist} {title}", safe="")


def rec_card(rank, title, artist, tile, tile_emo, chips, why=None, note=None):
    import html
    col = SCOL[SC_EMO_GROUP.get(tile_emo, "ink")]
    chips_html = "".join(f"<span class='mchip'>{c}</span>" for c in chips)
    why_html = f"<div class='mwhy'>{why}</div>" if why else ""
    note_html = f"<div class='mnote'>{html.escape(note)}</div>" if note else ""
    return (f"<div class='mcard'><div class='mrank'>{rank}</div>"
            f"<div class='mtile' style='background:{col}'><span>{html.escape(tile)}</span></div>"
            f"<div class='minfo'><div class='mtitle'>{html.escape(str(title))}</div>"
            f"<div class='martist'>{html.escape(str(artist))}</div><div class='mchips'>{chips_html}</div>{why_html}{note_html}</div>"
            f"<a class='myt' href='{youtube_url(artist, title)}' target='_blank' rel='noopener' "
            f"title='Search YouTube for {html.escape(str(title))}'><span class='play'>&#9654;</span><span>YouTube</span></a></div>")
