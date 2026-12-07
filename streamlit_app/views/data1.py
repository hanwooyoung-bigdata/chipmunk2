"""TAB 2: DATA 1 — How pop-like have Korean songs become? (same content as the R Shiny Data 1 tab)"""
import html as _html
import re

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from common import md
from core import d1_plots as PL
from core.d1_core import (D1_DIR, SC_EMO_GROUP, TXT, emo, emo_en, get_d1, num, one, pc, pp, pval, rec_card, scn,
                          scn_en)

D = get_d1()
R = D.res
E = D.E
ss = st.session_state


# ---- CSS: the Data 1 stylesheet (pre_final_final/d1_style.css) and the scene-page styles -----------
@st.cache_data
def d1_css():
    css = (D1_DIR / "d1_style.css").read_text(encoding="utf-8").replace(".d1-app ", "")
    extra = """
    a.v8-go { display:inline-block; border:1px solid #17181c; border-radius:999px; padding:1px 12px; font-size:13px; font-weight:700; color:#17181c !important; background:#fff; cursor:pointer; text-decoration:none !important; margin:2px 4px 2px 0; }
    a.v8-go:hover { background:#17181c; color:#fff !important; }
    .svc-bar a.v8-go { color:#fff !important; background:transparent; border-color:#d9dbe0; margin-right:8px; }
    .f1-warn { background:#fff7e0; border:1px solid #f0c060; border-radius:10px; padding:8px 12px; font-size:14.5px; margin:8px 0; }
    .st-key-d1gohidden { display:none !important; }
    .st-key-to_f1, .st-key-to_f2 { align-self: flex-end; }
    div[data-testid="stLayoutWrapper"]:has(> .st-key-svccard1), div[data-testid="stLayoutWrapper"]:has(> .st-key-svccard2) { flex: 1 1 auto; }
    .st-key-svccard1, .st-key-svccard2 { height: 100%; }
    .st-key-svccard1 > div:last-child, .st-key-svccard2 > div:last-child { margin-top: auto; }
    @media (min-width: 640px) { div[data-testid="stColumn"]:has(.st-key-d1procnav) { position:sticky; top:4.5rem; align-self:flex-start; z-index:2; } }
    .f1-look { font-size:14px; color:#3b3f47; background:#f5f6f8; border-radius:10px; padding:8px 12px; margin:6px 0; }
    .v8 .aflow { display:flex; align-items:stretch; gap:6px; flex-wrap:wrap; margin:10px 0; }
    .v8 .aflow > div { flex:1; min-width:140px; border:1px solid #e2e4e8; border-radius:12px; padding:10px 12px; font-size:14px; }
    .v8 .aflow b { display:block; font-size:19px; } .v8 .aflow .arr { align-self:center; color:#9aa0aa; font-size:20px; }
    .well { background:#f5f6f8; border-radius:12px; padding:14px 18px; margin:10px 0 14px; }
    .d2-title { font-size: 2rem; font-weight: 800; color: #4A3222; line-height: 1.25; margin: 4px 0 8px; }
    .d2-subtitle { font-size: 1.05rem; color: #576574; margin-bottom: 4px; }
    .vb-grid { display:grid; gap:12px; margin:8px 0; }
    .vb-grid .well h3 { margin:0 0 4px; font-size:1.5rem; }
    .vb-grid .well p { margin:0; }
    .help { color:#737373; font-size:0.9rem; margin:4px 0 10px; }
    details.how { margin:8px 0 12px; } details.how summary { cursor:pointer; }
    h3.secd { margin-top: 8px; } hr.secd { margin: 22px 0 6px; border-color:#e2e4e8; }
    .mlist { display:grid; gap:10px; margin:8px 0 16px; }
    """
    return f"<style>{css}\n{D.HTML['v8_css']}\n{extra}</style>"


md(d1_css())


def H(s):
    """Raw HTML block (on one line, so markdown does not touch it)."""
    md(re.sub(r"\s*\n\s*", " ", s))


def well(s, cls=""):
    H(f"<div class='well {cls}'>{s}</div>")


def sec(text):
    H(f"<hr class='secd'><h3 class='secd'>{_html.escape(text)}</h3>")


def ins(items, title="What we learned"):
    return f"<h4>{title}</h4><ol>" + "".join(f"<li>{i}</li>" for i in items) + "</ol>"


def how(steps=None, files=None, note=None):
    title = "Files used · How it was calculated (click to expand)" if files else "How it was calculated (click to expand)"
    out = f"<details class='how'><summary><b>{title}</b></summary>"
    if files:
        out += "<p><b>Files used: </b>" + ", ".join(f"<code>{f}</code>" for f in files) + "</p>"
    for n in note or []:
        out += f"<p>{n}</p>"
    if steps:
        out += "<ol>" + "".join(f"<li>{s}</li>" for s in steps) + "</ol>"
    return out + "</details>"


def help_text(s):
    H(f"<p class='help'>{s}</p>")


def vbox(items):
    cells = "".join(f"<div class='well'><h3>{a}</h3><p>{b}</p></div>" for a, b in items)
    H(f"<div class='vb-grid' style='grid-template-columns:repeat({len(items)},1fr)'>{cells}</div>")


def table(df, escape=True, cls="table table-sm"):
    head = "".join(f"<th>{_html.escape(str(c))}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{_html.escape(str(v)) if escape else v}</td>" for v in r) + "</tr>"
                   for r in df.itertuples(index=False))
    H(f"<table class='rtable striped {cls}'><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>")


def go_links(s):
    """R used JavaScript for the 'v8-go' buttons. Here they are links that reopen the page on that section."""
    return re.sub(r"<a class='v8-go' data-go='(\w+)'>", r"<a class='v8-go' href='?go=\1' target='_self'>", s)


@st.cache_data(show_spinner=False, max_entries=200)
def plot_png(name, *args, w=9.5, h=4.0):
    d1 = get_d1()
    if hasattr(PL.V8, name):
        p = getattr(PL.V8(d1), name)()
    else:
        p = getattr(PL, name)(d1, *args)
    return PL.png(p, w, h, dpi=110)


def plot(name, *args, w=9.5, h=4.0, width=None):
    st.image(plot_png(name, *args, w=w, h=h), width="stretch" if width is None else width)


def v8_plot(name):
    plot(name, w=9.5, h=D.HTML["v8_h"][name])


def balance(s, tags=("div", "details", "ul", "ol", "table")):
    """A piece cut out of a longer page: drop closing tags that close something outside it, close what it leaves open."""
    out, stack, pos = [], [], 0
    for m in re.finditer(r"<(/?)(%s)\b[^>]*>" % "|".join(tags), s):
        out.append(s[pos:m.start()])
        pos = m.end()
        if m.group(1):
            if stack and stack[-1] == m.group(2):
                stack.pop()
                out.append(m.group(0))
        else:
            stack.append(m.group(2))
            out.append(m.group(0))
    out.append(s[pos:])
    return "".join(out) + "".join(f"</{t}>" for t in reversed(stack))


def render_v8(key, html=None):
    """A scene page from scene_v8_ui.R: HTML text with graphs in between (two graphs sit inside fold-outs)."""
    raw = go_links(html if html is not None else D.HTML[key]).strip()
    m = re.match(r'<div class="([^"]+)">', raw)
    cls = m.group(1)
    body = raw[m.end():]
    body = body[:body.rstrip().rfind("</div>")]
    parts = re.split(r"<!--PLOT:(\w+)-->", body)
    texts, plots = parts[0::2], parts[1::2]
    wrap = lambda s: H(f"<div class='{cls}'>{balance(s)}</div>") if s.strip() else None
    carry = None                    # text that continues inside a fold-out after its graph
    for i, name in enumerate(plots):
        t = texts[i]
        if carry is not None:       # the text after a graph inside a fold-out: up to the fold-out's end
            end = t.find("</div></details>")
            with carry:
                wrap(t[:end])
            t = t[end + len("</div></details>"):]
            carry = None
        k = t.rfind("<details class='more'>")
        if k > t.rfind("</details>"):
            wrap(t[:k])
            summary = re.search(r"<summary>(.*?)</summary>", t[k:], re.S)
            inner = t[k + summary.end():]
            inner = inner[inner.find("<div>") + 5:] if inner.lstrip().startswith("<div>") else inner
            exp = st.expander(re.sub("<[^>]+>", "", summary.group(1)))
            with exp:
                wrap(inner)
                v8_plot(name)
            carry = exp
        else:
            wrap(t)
            v8_plot(name)
    t = texts[-1]
    if carry is not None:
        end = t.find("</div></details>")
        with carry:
            wrap(t[:end])
        t = t[end + len("</div></details>"):]
    wrap(t)


# ---- navigation state (R: tabsetPanel ids d1tabs, proc, recview, apx, apx_rec_tabs) ----------------
TABS = ["1. Direction & Topic", "2. Insights", "3. Analysis Process", "Recommendations", "Appendix"]
TAB_IDS = dict(zip(["t1", "t2", "t3", "rec", "apx"], TABS))
PROC = ["① Korean songs' emotions are coming to resemble pop songs' emotions",
        "② The English share is a major pathway linked to emotional change",
        "③ English lyrics carry different emotions from Korean lyrics",
        "Scene analysis, introduction: splitting the narrowed gap into four parts",
        "④ Songs of the ‘Breakup (이별)’ scenes shrank",
        "⑤ English grew within the same scene: the ‘Self-Assertion (당당함)’ scene",
        "⑥ The opposite direction: Dreamy and the ‘Nature & Scenery (자연·풍경)’ scene"]
ss.setdefault("d1tab", TABS[0])
ss.setdefault("proc", PROC[0])
ss.setdefault("recview", "home")
ss.setdefault("apx", "Scenes")
ss.setdefault("apx_rec", "Feature 1 · Find by scene and emotion")
GO_TARGETS = ["t1", "t2", "t3", "rec", "apx", "apx1", "apx2", "apx3", "apx4", "body", "ar1", "ar1_3", "a2", "back"]
APX_GO = ("apx1", "apx2", "apx3", "apx4", "ar1", "ar1_3", "a2")          # targets inside the Appendix
KEEP = ("proc", "f1_scene", "f1_emo", "f1_eng", "bmode", "letter")        # screen state restored by "back"


def apply_go(g):
    """Switch section for a 'v8-go' target. Returns the element id to scroll to ('__top__' = top of the page)."""
    target = "__top__"
    if g in TAB_IDS:
        ss["d1tab"] = TAB_IDS[g]
    if g in ("apx1", "apx2", "apx3", "apx4"):
        ss["d1tab"], ss["apx"], target = "Appendix", "Scenes", g
    elif g == "body":   # back to the scene sub-topic the reader came from (default: scene introduction)
        ss["d1tab"] = "3. Analysis Process"
        last = ss.get("_last_proc")
        ss["proc"] = last if last in PROC[3:] else PROC[3]
    elif g in ("ar1", "ar1_3", "a2"):
        ss["d1tab"], ss["apx"] = "Appendix", "Recommendations"
        ss["apx_rec"] = ("Feature 2 · Find by pop song (B. Recommendation methods and validation)" if g == "a2"
                         else "Feature 1 · Find by scene and emotion")
        if g == "ar1_3":
            target = "ar1_3"
    return target


def ret_label():
    """Short name of the place the reader left for the Appendix (shown on the back buttons)."""
    tab = ss.get("d1tab")
    if tab == "3. Analysis Process":
        pr = ss.get("proc", "")
        return pr[0] if pr[:1] in "①②③④⑤⑥" else "Scene analysis, introduction"
    if tab == "Recommendations":
        return {"f1": "Feature 1", "f2": "Feature 2"}.get(ss.get("recview"), "Recommendations")
    return tab


def go_click(g):
    """Callback of the hidden buttons the 'v8-go' links press (moves without reloading the page)."""
    if g == "back":                                   # return to the exact place the reader left
        ret = ss.pop("_ret", None)
        if ret:
            for k, v in ret["state"].items():
                ss[k] = v
            ss["_scroll_to"] = "__restore__"
        else:
            ss["_scroll_to"] = apply_go("rec" if ss.get("apx") == "Recommendations" else "body")
    else:
        if g in APX_GO and ss.get("d1tab") != "Appendix":   # remember where the reader was
            state = {"d1tab": ss.get("d1tab"), "recview": ss.get("recview")}
            state.update({k: ss[k] for k in KEEP if k in ss})
            ss["_ret"] = {"state": state, "label": ret_label()}
        ss["_scroll_to"] = apply_go(g)
    ss["_scroll_n"] = ss.get("_scroll_n", 0) + 1


def back_row(default, top=False):
    """'Back' button for the Appendix: to the place the reader came from, or to the default page."""
    ret = ss.get("_ret")
    lab = f"← Back to where you were reading ({ret['label']})" if ret else default
    style = "" if top else " style='margin:22px 0 4px'"
    return f"<div class='gorow'{style}><a class='v8-go' data-go='back'>{_html.escape(lab)}</a></div>"


scroll_to = ss.pop("_scroll_to", None)

qp = st.query_params
if "go" in qp or "tab" in qp:   # fallback: a link opened as a URL still works
    scroll_to = apply_go(qp.get("go") or qp.get("tab"))
    ss["_scroll_n"] = ss.get("_scroll_n", 0) + 1
    st.query_params.clear()

# hidden buttons: a click on a 'v8-go' link presses the matching one (script at the end of this file)
with st.container(key="d1gohidden"):
    for _g in GO_TARGETS:
        st.button(_g, key=f"d1go_{_g}", on_click=go_click, args=(_g,))

# ---- header -----------------------------------------------------------------------------------------
with st.container(border=True):
    H("<h2 class='d2-title'>How pop-like have Korean songs become?</h2>"
      "<p class='d2-subtitle'>We counted the lyrics of the Melon year-end charts and the Billboard Year-End Hot 100 "
      "from 2006–2025 in 18 emotions and compared them.</p>")

tab = st.radio("Data 1 section", TABS, horizontal=True, key="d1tab", label_visibility="collapsed")

V, cv, OV, K, EM0, CF = D.V, D.cv, D.OV, D.K, D.EM0, D.CF
EN_YM = np.asarray(V["eng"]["ym"], float)
EM_YR = np.asarray(EM0["yr"], float)
TOTAL = one(EM0["total"])
CF_S0 = one(R["cf_s0"])
CFa, CFf = D.CFa, D.CFf
MV = R["moved"]

# =====================================================================================================
#  1. Direction & Topic
# =====================================================================================================
if tab == TABS[0]:
    with st.container(border=True):
        H("<h2>1. Are K-pop and Billboard songs growing closer emotionally? </h2>")
        sec("The question carried over from Project 2")
        a, b = st.columns(2)
        with a:
            H("<p>In Project 2, we looked at how the share of English lyrics in songs released in Korea has grown, and "
              "analyzed how pop-like Korean songs are becoming.</p><p>This project keeps the same question, but also "
              "considers the emotions the lyrics express, to look more deeply at the relationship between English lyrics "
              "and emotion.</p>")
            vbox([(f"{EN_YM[0]:.0f}% → {EN_YM[19]:.0f}%", "English share of lyrics (2006 → 2025)"),
                  (f"{pc(EM_YR[0], 0)} → {pc(EM_YR[19], 0)}", "English share of emotion words")])
        with b:
            H("<h4>English in K-pop lyrics (yearly average)</h4>")
            plot("p1eng", w=6.5, h=3.3)
            help_text("Red: English share of all lyrics. Blue: English share of emotion words.")
        well("<b>Stage 1 conclusion</b> Both English lyrics and English emotion words grew in Korean songs. → Then did the "
             "<b>emotions</b> songs express also come to resemble pop songs?")

        sec("Two analyses")
        a, b = st.columns(2)
        with a:
            well("<h4 style='margin-top:0'>Emotion analysis</h4><p>We counted the emotion words in lyrics into 18 emotions "
                 "(Hu &amp; Downie classification) and built emotion shares for each song. We look at how different the "
                 "emotion mix of K-pop and pop songs is (the emotion distribution gap) and at the role of English lyrics.</p>"
                 "<p class='note'>Steps ①–③</p>")
        with b:
            well(f"<h4 style='margin-top:0'>Scene analysis</h4><p>From the Korean words in the lyrics, we found the scenes "
                 f"songs depict (11 scenes, such as {scn_en('이별의 아픔')} and {scn_en('자기 주장·당당함')}) with TF-IDF + NMF. "
                 "We look at which scenes' songs grew or shrank and how that changed the emotion distribution gap.</p>"
                 "<p class='note'>Steps ④–⑥</p>")

        sec("Data")
        table(pd.DataFrame({
            "Source": ["Melon year-end chart", "Billboard Year-End Hot 100"],
            "Total songs": [one(OV["melon"]), one(OV["billboard"])],
            "Foreign pop removed": [one(OV["melon_pop"]), 0],
            "Songs without emotion words removed": [one(OV["zero_M"]), one(OV["zero_B"])],
            "Songs analyzed": [int(D.n["M"]), int(D.n["B"])],
            "Emotion-word forms found in lyrics": [f"Korean {one(OV['ko_forms'])}", f"English {one(OV['en_forms'])}"]}))
        H(f"<p>The analysis covers <b>{int(D.n['M']):,}</b> Melon K-pop songs and <b>{int(D.n['B']):,}</b> Billboard songs. "
          "We removed foreign pop songs that charted on Melon and songs with no emotion words at all.</p>")

        sec("Data resources: preprocessing and dictionaries by analysis")
        H("<p class='note'>Choose an analysis to see its preprocessing steps together with its data resources (the emotion "
          "dictionary or the scene categories).</p>")
        view = st.radio("dictview", ["Emotion analysis · 18 emotions and the emotion dictionary",
                                     "Scene analysis · Scene categories"], horizontal=True, label_visibility="collapsed",
                        key="dictview")
        if view.startswith("Emotion"):
            H("<div class='prep emo-prep'><h4 class='prep-h'><span class='n'>1</span>Preprocessing</h4>"
              + D.HTML["emo_steps"]
              + "<h4 class='prep-h'><span class='n'>2</span>Two corrections</h4><p>Simply counting emotion words causes two "
                "problems, so the same corrections were applied to every result of the emotion analysis.</p>"
              + D.HTML["fix_cards"]
              + "<p class='note'>The ‘How it was calculated’ notes in each section do not repeat these corrections.</p>"
                "<h4 class='prep-h'><span class='n'>3</span>Data resource: 18 emotions and the emotion dictionary</h4>"
                "<p class='note'>We followed the music emotion classification of Hu &amp; Downie (2010). Korean and English "
                "words were collected separately for each emotion, so Korean and English lyrics are counted in the same 18 "
                "emotions. The Korean lyric words are shown as they are, in Korean.</p>"
              + D.HTML["dict_cards"] + "</div>")
        else:
            H("<div class='prep scene-prep'><h4 class='prep-h'><span class='n'>1</span>Preprocessing</h4><p class='note'>We "
              "used the same Melon K-pop songs as the emotion analysis, but found the scenes songs depict from all Korean "
              "words in the lyrics rather than emotion words.</p>"
              + D.HTML["sc_steps"]
              + "<h4 class='prep-h'><span class='n'>2</span>Data resource: 11 scene categories</h4><p class='note'>Songs "
                "with this dominant scene = number of songs in which this scene has the largest share of the 11 scenes (all "
                "20 years, 2006–2025, out of 1,623 K-pop songs). Top words = the 10 words with the largest weight in that "
                "scene (Korean lyric words, shown as they are). Scene names were translated, with the original Korean name in "
                "parentheses.</p>"
              + D.HTML["scene_cards"] + "</div>")

# =====================================================================================================
#  2. Insights
# =====================================================================================================
elif tab == TABS[1]:
    with st.container(border=True):
        H("<div class='insight-box'><div class='lab'>The final insight from this analysis</div>"
          "<div class='head'>Over the past 20 years, K-pop's emotions have moved closer to pop songs.</div>"
          "<div class='insrow'><div class='tg'>Emotion<small>①–③</small></div><ul>"
          "<li>It is not that Korean lyrics came to resemble pop songs.</li>"
          "<li>The share of <b>English lyrics, whose emotion mix differs from Korean lyrics</b>, grew.</li></ul></div>"
          f"<div class='insrow'><div class='tg'>Scene<small>④–⑤</small></div><ul>"
          f"<li>{scn('이별')} songs, whose emotions differ most from pop, <b>shrank.</b></li>"
          f"<li>Within the same scene, <b>English grew.</b> {scn('당당함')} songs came to sing {emo('신남')}·{emo('자신감')} "
          "in English.</li></ul></div></div>")
        H(D.HTML["tag_legend"])
        sec("Answers from the six sub-topics")
        H("<h4>Emotion analysis (Steps ①–③)</h4>")
        table(pd.DataFrame({
            "Step": ["Tab 1 · English lyrics grew", "Steps ①② · Did emotions grow closer?", "Step ③ · Difference between the two languages"],
            "Question": ["How much has English grown in Korean songs?", "Did K-pop's emotions move toward Billboard?",
                         "Do English and Korean carry the same emotions?"],
            "What we learned": [
                f"English share of lyrics {EN_YM[0]:.0f}% → {EN_YM[19]:.0f}%, English share of emotion words {pc(EM_YR[0], 0)} → {pc(EM_YR[19], 0)}",
                f"Distance between the charts fell by {num(cv['full']['slope'])} per decade ({pval(cv['full']['p'])}). K-pop moved "
                f"({pval(MV['K']['p'])}), Billboard stayed put ({pval(MV['B']['p'])}). About {100 * (CFa - CFf) / CFa:.0f}% of the "
                "narrowed distance is due to the growing English share",
                "English and Korean lyrics differ in emotion mix (Gleeful 7.5% vs 1.2%). As the mixing ratio changed, the gap "
                "narrowed in 10 emotions"],
            "Analyses behind it": ["1. Direction & Topic", "Step ①-2 Who moved closer · ②-2 Counterfactual",
                                   "Step ③-2 Comparing the two languages · ③-4 Robustness"]}))
        H("<h4>Scene analysis (Steps ④–⑥)</h4>")
        table(pd.DataFrame({
            "Step": [f"Step ④ · {scn('이별')} songs shrank", "Step ⑤ · English grew within the same scene",
                     "Step ⑥ · The opposite direction"],
            "Question": ["Which scenes' songs shrank or grew, and why did that narrow the gap with pop songs",
                         "What changed within songs of the same scene", "Was there anything that widened the gap with pop songs"],
            "What we learned": [
                f"Songs of the 3 {scn('이별')}-related scenes, whose emotions differ most from pop, fell from 47 to 19 out of 100 "
                f"K-pop emotion words. The shrinking breakup scenes alone cut the gap with pop (2006–10 = 100) by 39 points, but "
                f"growth of {scn_en('자연·풍경')} and others gave some back, so the scene mix change as a whole cut it by 21 points "
                "(of the 53 points narrowed)",
                f"More English within the same scene cut the gap with pop by 13 points. {scn('당당함')} songs came to sing "
                f"{emo('신남')}·{emo('자신감')} more in English (4.5% → 11.7%) than in Korean (12.0% → 6.8%)",
                f"{emo('몽환')} rose from 2.4% to 6.8%, passing pop songs (2.9%) and widening the gap by 6 points; half of that "
                f"came from the {scn('자연·풍경')} scene"],
            "Analyses behind it": ["Introduction · Step ④-1 scene weight · ④-2 gap with pop by scene · ④-3 contribution of scene mix",
                                   "Step ⑤-1 English share by scene · ⑤-2 contribution by scene · ⑤-3 the Self-Assertion (당당함) scene",
                                   "Step ⑥-1 Dreamy share · ⑥-2 Dreamy contribution by scene"]}), escape=False)
        H(f"<div class='diff-note'><b>How the two analyses differ</b> {D.HTML['sc_diff']}</div>")
        sec("Conclusion")
        well("<b>How pop-like have Korean songs become?</b><br>① English lyrics grew, ② the emotion mix moved toward Billboard "
             "accordingly (Billboard stayed put), and ③ because English lyrics differ from Korean lyrics in emotion mix, the "
             "gap with Billboard narrowed in 10 emotions as their share grew. The Korean lyrics themselves stayed the same."
             "<br><br><b>So the relationship between the two charts is closer to ‘grafting’ than to ‘convergence’.</b> K-pop "
             "attached English lyrics carrying different emotions from its Korean lyrics, while leaving the Korean lyrics "
             "themselves as they were. As a result, a single K-pop song now carries both Billboard's emotions and the emotions "
             "of Korean songs.")
        well(f"<b>Seen through scenes</b> {scn('이별')} songs, which had more {emo('슬픔')} than pop songs, shrank (④), and "
             f"within the same scene English grew; the {scn('당당함')} scene is the clearest case (⑤). But not every emotion "
             f"moved closer. {emo('몽환')} actually came to exceed pop songs, and half of that came from {scn('자연·풍경')} songs (⑥).")
        H(go_links(
            "<div class='limits'><h4>Limitations and open questions</h4>"
            "<div class='insrow'><div class='tg'>Emotion<small>①–③</small></div><ul>"
            f"<li><b>Open question</b> {emo('희망')}·{emo('진심')} remain lower than in Billboard even when sung in English. This "
            "gap, which language does not explain, is a distinctive trait left in K-pop.</li></ul></div>"
            "<div class='insrow'><div class='tg'>Scene<small>④–⑥</small></div><ul>"
            f"<li><b>It does not prove causes.</b> Contributions in the scene analysis are a calculation that splits the narrowed "
            f"gap. The decline of {scn('이별')} songs and the rise of English happened together in the same period.</li>"
            "<li><b>We compared the first and last periods.</b> The scene analysis compared 2006–10 with 2021–25. Chaining in "
            "the middle periods gives the same two major factors (scene mix, English share within scenes), but their order of "
            "size depends on how the split is done.</li>"
            "<li><b>Scenes were found from Korean words and named by the team.</b> Each song uses only one dominant scene.</li>"
            "</ul></div><a class='v8-go' data-go='apx4'>More on the limits of the scene analysis (Appendix 4) →</a></div>"))
        H("<div class='svc-link'><h3>Applying the conclusions → Service</h3><p>We built recommendation features using both "
          "analyses. ‘Each scene carries different emotions’ from the scene analysis is used in Feature 1, and ‘English and "
          "Korean lyrics differ in emotion mix’ from the emotion analysis is used in Feature 2. Both features show the best "
          "top 5 K-pop songs, and each card can be played right away on YouTube.</p>"
          "<div class='fn'><span class='k'>Feature 1</span><span><b>(Find by scene and emotion)</b> : Choose a scene in the "
          "song and the emotion you want to feel, and it picks the 5 K-pop songs of that scene with the strongest chosen "
          "emotion.</span></div><div class='fn'><span class='k k2'>Feature 2</span><span><b>(Find by a pop song you like)</b> "
          ": Choose a Billboard song, and it finds the 5 K-pop songs with the most similar emotion mix, and shows whether "
          "that similarity comes from the English or the Korean lyrics.</span></div></div>")
        st.button("Open recommendations →", type="primary",   # always opens the "How would you like to find K-pop?" screen
                  on_click=lambda: ss.update(d1tab="Recommendations", recview="home", _scroll_to="__top__",
                                             _scroll_n=ss.get("_scroll_n", 0) + 1))

# =====================================================================================================
#  3. Analysis Process
# =====================================================================================================
elif tab == TABS[2]:
    help_text("We checked six things in order. ①–③ are the emotion analysis, ④–⑥ are the scene analysis. Click a "
              "sub-topic in the list on the left.")
    left, right = st.columns([3, 9])
    with left, st.container(key="d1procnav"):   # key -> class st-key-d1procnav (sticky list, CSS in d1_css)
        st.caption("Emotion analysis: ① – ③ · Scene analysis: introduction, ④ – ⑥")
        proc = st.radio("Sub-topic", PROC, key="proc", label_visibility="collapsed",
                        on_change=lambda: ss.update(_scroll_to="__content__", _last_proc=ss["proc"],  # title to top
                                                    _scroll_n=ss.get("_scroll_n", 0) + 1))
    with right, st.container(border=True, key="d1procbody"):
        if proc == PROC[0]:
            H("<h3>① Korean songs' emotions are coming to resemble pop songs' emotions</h3>")
            well("<b>What we confirmed</b><br>The distance between the average emotion mixes of the two charts decreased "
                 "significantly over 20 years. And the side that moved was <b>K-pop</b>; Billboard stayed put.", "lead-box")
            sec("①-1. The emotion mixes of the two charts grew closer")
            a, b = st.columns(2)
            ss.setdefault("cvmode", "dist")
            with a:
                H("<h4>Distance between the K-pop average and the Billboard average, by year</h4>")
                c1, c2 = st.columns(2)
                c1.button("Distance between the two averages", on_click=lambda: ss.update(cvmode="dist"))
                c2.button("Trend lines for K-pop and Billboard", on_click=lambda: ss.update(cvmode="each"))
                if ss["cvmode"] == "each":
                    e = st.selectbox("Choose an emotion", E, index=E.index("Gleeful"), key="cvemo")
                    plot("a2conv0", "each", e, w=6.5, h=2.9)
                    help_text(f"Yearly average share of the chosen emotion ({e}). Red: K-pop, blue: Billboard, dashed "
                              "lines: their trend lines.")
                else:
                    plot("a2conv0", "dist", w=6.5, h=2.9)
                    help_text("Lower means more similar emotion mixes. Dashed line: trend line.")
            with b:
                H(ins([f"The distance between the two charts' average emotion mixes decreased by <b>{num(cv['full']['slope'])}</b> "
                       f"per decade ({pval(cv['full']['p'])}).",
                       "On the surface, K-pop seems to be growing emotionally closer to pop songs. We checked whether this "
                       "comes from real emotional change or from another variable that moved along with it."])
                  + how(steps=["For each year we took the average emotion shares of K-pop songs and of Billboard songs, and "
                               "computed the distance between the two averages. " + TXT["cos"],
                               "Yearly K-pop average share (red) and Billboard average share (blue); the dashed lines are "
                               "their linear trend lines. When the two lines get closer, the gap between the charts in that "
                               "emotion has narrowed."]))
            sec("①-2. Who moved closer: K-pop moved")
            a, b = st.columns(2)
            with a:
                H("<h4>Distance to the other chart's 20-year average</h4>")
                plot("movplot", w=6.5, h=3.1)
                help_text("Red: K-pop's yearly average → Billboard's 20-year average. Blue: Billboard's yearly average → "
                          "K-pop's 20-year average.")
                H("<h4>How to read the chart</h4><ul><li>We fixed one chart's 20-year average as a target and looked at how "
                  "much closer the other chart gets to it each year.</li><li>If only K-pop's line falls, K-pop moved closer; "
                  "if both fall, they moved toward each other.</li></ul>")
            with b:
                H(ins([f"K-pop moved toward Billboard's 20-year average at <b>{num(MV['K']['slope'])}</b> per decade "
                       f"({pval(MV['K']['p'])}). This is a significant change.",
                       f"In contrast, Billboard moved toward K-pop's 20-year average at <b>{num(MV['B']['slope'])}</b> per "
                       f"decade, {pval(MV['B']['p'])}, so there was no change.",
                       "<b>So the side that moved was K-pop.</b> Billboard stayed put and K-pop approached it. The direction "
                       "‘Korean songs became more pop-like’ is confirmed by the data."]))
            well("<b>Next question</b> Convergence happened. But what changed in K-pop lyrics to bring it closer? → to ②")

        elif proc == PROC[1]:
            EV = V["eng"]
            H("<h3>② The English share is a major pathway linked to emotional change</h3>")
            well("<b>What we confirmed</b><br>The English share may act as a <b>mediator</b> explaining the relationship between "
                 "time and emotion mix. The English share rose over time, and when we control for it, 5 of the 12 emotion "
                 "changes over time are no longer significant. So the English share is a <b>major pathway</b> linked to the "
                 "change in emotion mix over time.<br>When we set only the mixing ratio back to its 2006 level, <b>about "
                 "72%</b> of the distance narrowed over 20 years turned out to come from the growing share of English.",
                 "lead-box")
            sec("②-1. The English share of lyrics may act as a mediator")
            a, _ = st.columns(2)
            with a:
                B = R["engbuck"]
                nm = list(B.columns[2:])
                td = "padding:3px 10px;border-top:1px solid #ddd"
                rows = "".join(
                    f"<tr><td style='{td}'>{B['bucket'].iloc[k]}</td><td style='{td};text-align:right'>{int(B['n'].iloc[k])}</td>"
                    + "".join(f"<td style='{td};text-align:right'>{pc(B[e].iloc[k])}</td>" for e in nm) + "</tr>"
                    for k in range(len(B)))
                heads = "".join(f"<th style='padding:3px 10px;text-align:right'>{h}</th>" for h in ["Songs"] + nm)
                top = EV["top"]
                H(f"<p>One of the pathways through which K-pop's emotion mix changed over 20 years goes through <b>the English "
                  f"share of lyrics</b>.</p><ol><li><b>Time → English share</b>: the English share of K-pop lyrics rose by "
                  f"<b>{one(EV['slope']):+.1f}%p</b> per decade ({EN_YM[0]:.0f}% → {EN_YM[19]:.0f}%).</li>"
                  f"<li><b>English share → emotion mix</b>: English words are counted with the English emotion dictionary, and "
                  f"English lyrics express different emotions from Korean lyrics. The English share is significantly related to "
                  f"<b>{one(EV['nsig'])}</b> of the 18 emotions.</li></ol>"
                  "<details style='margin:10px 0 14px'><summary><b>How statement 2 was derived (click to expand)</b></summary>"
                  "<div style='padding:10px 4px'>"
                  f"<p><b>① Pair two numbers for each song.</b> For each of the {int(D.n['M']):,} Melon songs, we take ‘that "
                  "song's English share’ and ‘that song's share of the emotion’ as a pair. The question is ‘do songs with a "
                  "larger left value also tend to have a larger right value?’</p>"
                  "<p><b>② The simplest check is to group and average.</b></p>"
                  f"<table style='border-collapse:collapse;font-size:13px;margin:6px 0 10px'><tr><th style='padding:3px 10px;"
                  f"text-align:left'>English share range</th>{heads}</tr>{rows}</table>"
                  "<p>Gleeful and Confident rise steadily as English increases, and Sad falls. Calm goes up and down, so there "
                  "is no relationship.</p>"
                  "<p><b>③ A correlation coefficient sums this up in one number.</b> Where to cut the ranges is arbitrary, so we "
                  "look at all songs at once without ranges. Close to +1 means more English goes with more of that emotion, 0 "
                  "means no relationship, and −1 means the opposite.</p>"
                  "<p><b>④ Spearman correlation uses ranks.</b> We line songs up by English share and by emotion share and see "
                  "whether the two rankings are similar. Because it uses ranks instead of values, a small number of "
                  "100%-English songs cannot drive the result.</p>"
                  f"<p><b>⑤ Result</b>: <b>{one(EV['nsig'])}</b> of the 18 were significant. The strongest are "
                  + ", ".join(f"{e} ({r:+.2f})" for e, r in zip(top['emotion'], top['rho']))
                  + f"; the two that were not significant are {' and '.join(map(str, EV['nsig_emo']))}, with correlations "
                    "almost at 0.</p>"
                  "<p><b>⑥ What ‘significant’ means</b>: the probability (p-value) of seeing a correlation this large, assuming "
                  "no relationship at all, is below 0.05. It does not mean ‘the probability this correlation is due to "
                  "chance’; it means ‘if it were chance, this would be unlikely’.</p>"
                  "<p style='color:#8a5a12'><b>Caution</b>: this is correlation, not causation. Whether ‘songs became gleeful "
                  "because they used English’ or ‘gleeful songs used English’ cannot be told here, so in ③ we check by "
                  "comparing the two languages within the same song.</p></div></details>"
                  "<p>In other words, the English share is a <b>major pathway</b> linking time and emotional change. As time "
                  "passed, English lyrics grew, and the added English lyrics shifted K-pop's emotion mix toward pop songs.</p>"
                  "<p>So in ②-2 below we calculate <b>what would have happened if the English share had not grown</b>, to "
                  "measure how much of the convergence was due to English lyrics.</p>")
            sec("②-2. What if the English share had not grown?")
            H("<p>The emotion mix of a K-pop song can be written as follows. This is not an assumption; it is <b>simply "
              "‘mixing’ written as a formula</b>.</p>")
            well("Overall K-pop emotions &nbsp;=&nbsp; <b>English share</b> × (emotions of the English part) &nbsp;+&nbsp; "
                 "(1 − <b>English share</b>) × (emotions of the Korean part)")
            H("<p>So, keeping the English and Korean parts as they are, we <b>set only the mixing ratio back to its 2006–2010 "
              "level (10%)</b> and measured the distance to Billboard again.</p>")
            a, b = st.columns([7, 5])
            with a:
                H("<h4>Distance to Billboard: actual vs English share fixed at 10%</h4>")
                plot("cfplot", w=7, h=3.6)
                help_text("Lower means more similar to Billboard. Gray corresponds to ‘if English had not grown’.")
                H("<h4>Numbers by period</h4>")
                table(pd.DataFrame({"Period": CF["period"], "English share": [pc(v, 0) for v in CF["eng_share"]],
                                    "Actual distance": [num(v) for v in CF["actual"]],
                                    "English share fixed at 10%": [num(v) for v in CF["frozen"]],
                                    "Difference": [num(f - a_) for f, a_ in zip(CF["frozen"], CF["actual"])]}))
            with b:
                z = len(CF)
                H(ins([f"In reality, the distance went from <b>{num(CF['actual'].iloc[0])} → {num(CF['actual'].iloc[-1])}</b>, "
                       f"narrowing by {num(CFa)}.",
                       f"If the English share had not grown from {pc(CF_S0, 0)}, it would have gone <b>{num(CF['actual'].iloc[0])} → "
                       f"{num(CF['frozen'].iloc[-1])}</b>, narrowing by only {num(CFf)}.",
                       f"<b>About {100 * (CFa - CFf) / CFa:.0f}% of the narrowed distance came from the growing English share.</b> "
                       "In all four periods the fixed case is farther away, so the direction never flips.",
                       f"However, each period has only about {round(int(D.n['M']) / 4)} songs, so the distance is bumpy "
                       "(2016–20 is especially high). Focus on the direction being the same across the four periods rather than "
                       "on the size."]))
            well("<b>Next question</b> The channel of convergence was English lyrics. Then what emotions do those English lyrics "
                 "express? → to ③")

        elif proc == PROC[2]:
            EM = EM0
            share = EM["share"]
            P = EM["prof"]
            H("<h3>③ English lyrics carry different emotions from Korean lyrics</h3>")
            well("<b>What we confirmed</b><br>K-pop's English lyrics and Korean lyrics have <b>different emotion mixes</b>. "
                 "Gleeful is 7.5% in the English part but 1.2% in the Korean part; conversely, Glad is 8.5% in Korean but 2.2% "
                 "in English. <b>Because English and Korean lyrics express different emotions</b>, the song's overall emotion "
                 "shifts when the mixing ratio changes.", "lead-box")
            sec("③-1. How much English is in the lyrics expressing each emotion?")
            well("<b>This chart is based on ‘emotion’.</b> We fix one emotion and look at what % of its emotion words are "
                 "English.<br>Share = (value of the emotion's <b>English</b> words) ÷ (value of the emotion's <b>Korean + "
                 "English</b> words) &nbsp;→&nbsp; e.g. <b>‘English share among Romantic words’</b><br>Each bar has a "
                 "different denominator, so the 18 bars do not add up to 100%.")
            a, b = st.columns(2)
            with a:
                H("<h4>English share of K-pop emotion words (by emotion)</h4>")
                plot("emshare", w=8, h=5.6)
                help_text("Dashed line = English share across all 18 emotions. Emotions to the right of the line are "
                          "expressed in English more than average.")
            with b:
                s_ = share.sort_values(ascending=False, kind="stable")
                lo = share.sort_values(kind="stable")
                f = lambda v: ", ".join(f"{k} <b>{pc(x)}</b>" for k, x in v.items())
                H(ins([f"English words make up <b>{pc(TOTAL)}</b> of all K-pop emotion words. By year, this rose from "
                       f"{pc(EM_YR[0], 0)} in {D.years[0]} to {pc(EM_YR[19], 0)} in {D.years[19]}.",
                       f"Emotions with a high English share: {f(s_[:5])}. Much higher than the overall average of {pc(TOTAL)}.",
                       f"Emotions expressed almost only in Korean: {f(lo[:5])}.",
                       f"<b>Gleeful has an English share of {pc(share['Gleeful'])}, over half.</b> This means that when K-pop "
                       "expresses gleeful feelings, it uses English slightly more often than Korean."]))
            sec("③-2. English and Korean lyrics differ in emotion mix")
            well("<b>The basis differs from ③-1.</b> ③-1 is based on ‘emotion’ (English share among Romantic words); here it is "
                 "based on ‘language’ (Romantic share among all English emotion words)."
                 f"<p>Even for the same ‘Romantic’, the two numbers answer different questions: 2-1 ‘English share among Romantic "
                 f"words’ = <b>{pc(share['Romantic'])}</b> · 2-2 ‘Romantic share among all English emotion words’ = "
                 f"<b>{pc(P.loc['en', 'Romantic'])}</b>.</p>")
            a, b = st.columns([7, 5])
            with a:
                H("<h4>Comparing three emotion mixes</h4><p class='note'>Click the emotions to show. You can pick several; "
                  "unselected emotions are grouped as ‘Other’.</p>")
                picks = st.pills("Emotions", E, selection_mode="multi", default=D.DEF7, key="emoPick",
                                 label_visibility="collapsed")
                drop = st.checkbox("Remove Romantic entirely and recompute the rest to 100%", False, key="dropRom")
                if picks:
                    plot("divplot", tuple(picks), drop, w=7, h=4.2)
                help_text("Compare the three bands top to bottom. The same emotion has the same color in all three bands.")
            with b:
                g = lambda r, e: pc(P.loc[r, e])
                H(ins([f"<b>The two languages have different emotion mixes.</b> The English part has Gleeful {g('en', 'Gleeful')} "
                       f"· Confident {g('en', 'Confident')}, while the Korean part has only {g('ko', 'Gleeful')} · "
                       f"{g('ko', 'Confident')}. Conversely, Glad is Korean {g('ko', 'Glad')} · English {g('en', 'Glad')}, and "
                       f"Brooding is {g('ko', 'Brooding')} · {g('en', 'Brooding')}, flipped.",
                       "<b>What matters is that ‘English and Korean lyrics express different emotion mixes’.</b> Because the "
                       f"two parts differ, when the mixing ratio (English {pc(TOTAL)}) changes, the song's overall emotion mix moves."])
                  + how(steps=["Shares from summing all emotion-word values of each part and dividing among the 18 emotions. "
                               "The 18 shares of one part (one bar) add up to 100%.",
                               "English part = only the English emotion words of K-pop lyrics; Korean part = only the Korean "
                               "emotion words; Billboard = all Billboard songs.",
                               "This band chart pools all of 2006–2025. The table below uses only 2021–2025, so its numbers "
                               "differ slightly."]))
            H("<h4>Which emotions moved as the English share grew</h4><p>For K-pop in 2021–2025, we compared the actual values "
              "with what we get when the English and Korean parts are kept as they are and only the mixing ratio is set back "
              "to the 2006–2010 level.</p>")
            a, b = st.columns([7, 5])
            cfe = R["cfemo"]
            with a:
                d = cfe.sort_values("closed", ascending=False, kind="stable")
                d = d[d["closed"].abs() >= 0.002]
                table(pd.DataFrame({"Emotion": d["emotion"], "Billboard": [pc(v) for v in d["bb"]],
                                    "If English share were fixed": [pc(v) for v in d["frozen"]],
                                    "Actual": [pc(v) for v in d["actual"]],
                                    "Gap with Billboard": [f"{abs(f_ - b_) * 100:.1f}%p → {abs(a_ - b_) * 100:.1f}%p"
                                                           for f_, a_, b_ in zip(d["frozen"], d["actual"], d["bb"])],
                                    "Verdict": ["Closer" if c > 0 else "Farther" for c in d["closed"]]}))
            with b:
                up = int((cfe["closed"] > 0.002).sum())
                dn = int((cfe["closed"] < -0.002).sum())
                lack = list(cfe.loc[(cfe["frozen"] < cfe["bb"]) & (cfe["closed"] > 0.002), "emotion"])
                over = list(cfe.loc[(cfe["frozen"] > cfe["bb"]) & (cfe["closed"] > 0.002), "emotion"])
                H(ins([f"If only the English share of K-pop in 2021–25 is set back to {pc(CF_S0, 0)}, the gap widens in "
                       f"<b>{up}</b> of the {up + dn} emotions whose gap changes by 0.2%p or more. In other words, in reality "
                       f"those {up} emotions moved toward Billboard.",
                       f"<b>Filling emotions that were scarce</b>: {', '.join(lack[:4])}. English lyrics added emotions that "
                       "were rare in Korean lyrics.",
                       f"<b>Thinning emotions that were excessive</b>: {', '.join(over[:4])}. As English lyrics were mixed in, "
                       "emotions common on the Korean side were diluted.",
                       "<b>It moved broadly in both directions, not in just one or two emotions.</b> The result comes not from "
                       "‘English resembling Billboard’ but from ‘English differing from Korean’."]))
            H(how(steps=["We applied the same calculation as ②-2 to each emotion. Only the mixing ratio was changed; the emotion "
                         "mix of each part was kept.",
                         "Gap with Billboard = |share of that emotion − Billboard share|. If the actual gap is smaller than with "
                         "the ratio fixed, it counts as ‘closer’.",
                         "Emotions whose gap changed by less than 0.2%p were left out of the table."]))
            sec("③-4. Robustness check: is it just because of ‘love’?")
            H("<p>K-pop's English emotion words are heavily concentrated on <b>love</b>. So the convergence might be an illusion "
              "created by ‘love’ in choruses rather than real emotional change. To check, we recalculated in two ways.</p>")
            RB = R["robust"]
            a, b = st.columns(2)
            with a:
                H(ins([f"K-pop's English emotion words are heavily concentrated in the love family (sum of log values "
                       f"{round(RB['n_love']['M'])}). So one may suspect the convergence is an illusion created by the single "
                       "word ‘love’.",
                       f"But when love and 사랑 are removed from both charts, the declining distance trend actually gets stronger "
                       f"(per decade {num(RB['base']['tr']['slope'])} → {num(RB['nolove']['tr']['slope'])}, "
                       f"{pval(RB['nolove']['tr']['p'])}).",
                       f"The same holds when the whole Romantic emotion is removed (per decade {num(RB['norom']['tr']['slope'])}, "
                       f"{pval(RB['norom']['tr']['p'])}), and in both cases the English part is close to Billboard while the "
                       "Korean part is far. <b>The conclusion is not due to ‘love’.</b>"]))
            with b:
                ks = {"base": "Original 18 emotions", "nolove": "Excluding love/사랑", "norom": "Excluding the Romantic emotion"}
                table(pd.DataFrame([{"Calculation": v, "Distance change per decade": num(RB[k]["tr"]["slope"]),
                                     "p-value": pval(RB[k]["tr"]["p"]), "English-part distance": num(RB[k]["en"]),
                                     "Korean-part distance": num(RB[k]["ko"])} for k, v in ks.items()]))
                H(how(steps=["Excluding love/사랑: forms of <code>en:love, in love, loving, loved, lover, lovers, loves, babe</code> "
                             "and <code>ko:사랑…</code> were removed from both Melon and Billboard, and everything was recounted.",
                             "Excluding Romantic: Romantic was removed from the 18 emotions and everything was recalculated with 17 "
                             "emotions.",
                             "Part distances (English/Korean) were computed after building the emotion mix from the sum of all "
                             "word values in that part."]))
            H("<h4>What are the ‘English-part distance’ and ‘Korean-part distance’?</h4><p>Distances computed once over all 20 "
              "years, without splitting into periods.</p><ul><li><b>English-part distance</b> = emotion mix of only K-pop's "
              "<b>English</b> emotion words ↔ emotion mix of all Billboard</li><li><b>Korean-part distance</b> = emotion mix of "
              "only K-pop's <b>Korean</b> emotion words ↔ emotion mix of all Billboard</li></ul>"
              f"<p>They take two of the three bands compared in ③-2 and summarize the differences across 18 emotions in a single "
              f"number. Lower means more similar to Billboard. In all three rows <b>the English part is closer to Billboard than "
              f"the Korean part</b>, and when love and 사랑 are removed, the difference actually widens more than fourfold, to "
              f"<b>{num(RB['nolove']['en'])} vs {num(RB['nolove']['ko'])}</b>.</p>")
            well("<b>Putting the three sub-topics together</b> gives the final insight in tab 2.<br><br><b>Over the past 20 years, "
                 "K-pop's emotions have moved closer to pop songs.</b><br>It is not that Korean lyrics came to resemble pop "
                 "songs. The share of <b>English lyrics, whose emotion mix differs from Korean lyrics</b>, grew.")
            sec("Limitations of the emotion analysis")
            H("<ol><li><b>A dictionary method cannot read context.</b> It only counts whether emotion words appear, so irony, "
              "metaphor and context are not reflected, and negations are only partly filtered.</li>"
              "<li><b>Korean and English were not counted in the same way.</b> Korean was matched by prefix including inflected "
              "forms, English only by identical words, and the two dictionaries differ in size and composition. So part of the "
              "emotional difference between English and Korean lyrics may be a difference in measurement rather than a real "
              "difference.</li><li><b>The emotion classification was originally made for English songs.</b> Hu &amp; Downie's "
              "(2010) 18 emotions were built for English lyrics, so they may not match Korean emotional expressions exactly.</li>"
              "<li><b>The data range is narrow.</b> We looked only at top songs of the year-end charts, so they do not represent "
              "all K-pop or pop songs, and Melon and Billboard rank songs differently. Since we looked only at lyrics, musical "
              "elements like melody and tempo are left out.</li><li><b>Causation cannot be established.</b> This is "
              "observational data, so other factors that move English share and emotions together, like genre shifts or "
              "projects aimed at overseas markets, may exist, and they were not controlled for.</li></ol>")
        else:
            render_v8({PROC[3]: "sc_intro", PROC[4]: "sc_4", PROC[5]: "sc_5", PROC[6]: "sc_6"}[proc])

# =====================================================================================================
#  Recommendations
# =====================================================================================================
elif tab == TABS[3]:
    view = ss["recview"]
    SB, SM = D.SB, D.SM

    def svc_bar(name, appendix_go, other_label, other_view):
        H(go_links(f"<div class='svc-bar'><span class='nm'>{name}</span>"
                   f"<span><a class='v8-go' data-go='{appendix_go}'>How recommendations work (Appendix) →</a></span></div>"))
        c1, c2 = st.columns(2)              # other-feature button sits at the right end (CSS in d1_css)
        c1.button("← Choose a feature", on_click=lambda: ss.update(recview="home"), key=f"home_{other_view}")
        c2.button(other_label, on_click=lambda: ss.update(recview=other_view), key=f"to_{other_view}")

    if view == "home":
        H("<div class='svc-home'><h2>How would you like to find K-pop?</h2><div class='sub'>Choose one of the two "
          "recommendation features. Once inside, you can switch right away with the buttons at the top.</div></div>")
        a, b = st.columns(2)
        with a, st.container(border=True, key="svccard1"):   # the two cards share one height (CSS in d1_css)
            H(f"<div class='svc-card'><span class='k'>Feature 1</span><span class='t'>Find by scene and emotion</span>"
              f"<span class='d'>Choose a scene in the song ({scn_en('이별의 아픔')}, {scn_en('자연·풍경')} …) and the emotion "
              "you want to feel (Sad, Gleeful …), and we pick the 5 K-pop songs that best match that combination.</span>"
              f"<span class='ex'>e.g. {scn_en('이별의 아픔')} × Sad, {scn_en('자기 주장·당당함')} × Confident</span></div>")
            st.button("Open Feature 1 →", on_click=lambda: ss.update(recview="f1"), type="primary", key="go_f1")
        with b, st.container(border=True, key="svccard2"):
            H("<div class='svc-card'><span class='k k2'>Feature 2</span><span class='t'>Find by a pop song you like</span>"
              "<span class='d'>Choose one Billboard song and we pick the 5 K-pop songs with the most similar emotion mix. We "
              "also show whether the similarity comes from the English or the Korean lyrics.</span>"
              "<span class='ex'>e.g. Someone Like You, Happy, Uptown Funk</span></div>")
            st.button("Open Feature 2 →", on_click=lambda: ss.update(recview="f2"), type="primary", key="go_f2")

    elif view == "f1":
        svc_bar("Feature 1 · Find by scene and emotion", "ar1", "Feature 2 · Find by pop song →", "f2")
        side, main = st.columns([3, 9])
        with side, st.container(border=True):
            H("<h4>What would you like to hear?</h4><span class='step'>① Scene in the song</span>")
            scene = st.radio("Scene", D.SC_SCENES, format_func=scn_en, index=D.SC_SCENES.index("이별의 아픔"), key="f1_scene",
                             label_visibility="collapsed")
            H("<span class='step'>② Emotion you want to feel</span>")
            fit = D.SC_FIT[D.SC_FIT["scene"] == scene].set_index("emo")["top5"]
            dot = {"강함": ":orange[●]", "보통": ":orange[○]", "약함": ":gray[○]"}
            emo_pick = st.radio("Emotion", D.SC_EMO, index=D.SC_EMO.index("Sad"), key="f1_emo", horizontal=True,
                                format_func=lambda e: f"{emo_en(e)} {dot[D.fit_level(fit[e])]}", label_visibility="collapsed")
            help_text("Dot next to the emotion: :orange[●] easy to find in this scene · :orange[○] moderate · :gray[○] rare "
                      "in this scene<br>(whether the TOP 5 carry that emotion at 20%+ / 10–20% / under 10% on average)"
                      .replace(":orange[●]", "<span style='color:#e0662a'>●</span>")
                      .replace(":orange[○]", "<span style='color:#f3a77d'>●</span>")
                      .replace(":gray[○]", "<span style='color:#9aa0aa'>○</span>"))
            H("<span class='step'>③ English share of lyrics (optional)</span>")
            eng = st.slider("English share", 0, 100, (0, 100), step=5, format="%d%%", key="f1_eng",
                            label_visibility="collapsed")
            help_text("To see only songs with mostly Korean lyrics, drag the right end to the left.")
        with main:
            r = D.sc_recommend(scene, emo_pick, eng)
            e = emo_en(emo_pick)
            H("<h2>K-pop TOP 5 picked by scene and emotion</h2>"
              f"<div class='svc-head'><h3>{scn_en(scene)} × {e}</h3>"
              f"<span class='mchip'>{r['n_pool']} candidates (of {r['n_all']} songs in this scene)</span>"
              f"<span class='mchip'>English share {eng[0]}–{eng[1]}%</span></div>"
              f"<p class='note'>The average {e} share of this scene's songs is {pc(r['mean_all'])}, and the average across the "
              f"1,298 K-pop songs with a dominant scene is {pc(r['mean_kpop'])}.</p>")
            top = r["top"]
            if len(top):
                v = top[emo_pick].to_numpy()
                if v.mean() * 100 < 10:
                    low = [str(i + 1) for i in np.where(v < r["mean_kpop"])[0]]
                    extra = f" (song #{'·'.join(low)} below the K-pop average of {pc(r['mean_kpop'])})" if low else ""
                    H(go_links(f"<div class='f1-warn'>⚠ Songs strong in {e} are rare in this scene. The TOP 5 average is "
                               f"{pc(v.mean())}{extra}. Try another emotion. <a class='v8-go' data-go='ar1_3'>See good emotions "
                               "to pick for each scene →</a></div>"))
                cards = []
                for i, (_, x) in enumerate(top.iterrows()):
                    vals = x[D.SC_EMO].astype(float)
                    top1 = vals.idxmax()
                    cards.append(rec_card(i + 1, x["title"], x["artist"], tile=emo_en(top1), tile_emo=top1,
                                          chips=[int(x["year"]), scn_en(x["scene"]), f"{e} <b>{pc(x[emo_pick])}</b>",
                                                 f"English share {x['eng_pct']:.0f}%"]))
                H("<div class='mlist'>" + "".join(cards) + "</div>")
            else:
                H("<div class='v8'><div class='next'>No candidate songs in this English-share range. Try widening the "
                  "range.</div></div>")
            H("<h4>Where does my TOP 5 sit among the candidates?</h4><div class='f1-look'>Each dot = a candidate song of the "
              "chosen scene. Horizontal = English share of lyrics, vertical = share of the chosen emotion. <b>Orange numbers = "
              "TOP 5 ranks</b>, dashed line = K-pop average, shaded band = chosen English share (songs outside it are faded)."
              "</div>")
            plot("f1_map", scene, emo_pick, tuple(eng), w=9, h=4.2)

    else:   # feature 2
        svc_bar("Feature 2 · Find by a pop song you like", "a2", "← Feature 1 · Find by scene and emotion", "f1")
        labels = [f"{t} – {a} ({int(y)})" for t, a, y in zip(SB["title"], SB["artist"], SB["year"])]

        def find(t, a):
            hit = np.where((SB["title"] == t) & SB["artist"].str.startswith(a))[0]
            return int(hit[0])
        EX = [find("Someone Like You", "Adele"), find("Happy", "Pharrell"), find("Uptown Funk", "Mark Ronson"),
              find("Shape of You", "Ed Sheeran")]
        ss.setdefault("bsong", EX[0])
        side, main = st.columns([3, 9])
        with side, st.container(border=True):
            H("<h4>Choose a Billboard song</h4>")
            mode = st.radio("How to find it", ["Search by song title", "Find by artist's first letter", "Pick from examples"],
                            key="bmode")
            if mode == "Search by song title":
                pick = st.selectbox("Enter a song title", range(len(SB)), index=ss["bsong"], format_func=lambda i: labels[i],
                                    placeholder="Type a song title")
                if pick is not None and pick != ss["bsong"]:
                    ss["bsong"] = int(pick)
                    st.rerun()
            elif mode == "Find by artist's first letter":
                AB = SB["artist"]
                ini = AB.str[:1].str.upper()
                grp = np.where(ini.isin(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")), ini, "기타")
                H("<b>1) First letter of the artist's name</b>")
                letter = st.pills("letter", list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["Other"], key="letter",
                                  label_visibility="collapsed")
                help_text("‘Other’ = artists starting with a number or symbol (e.g. 50 Cent, 21 Savage)")
                if letter:
                    lv = "기타" if letter == "Other" else letter
                    arts = sorted(set(AB[grp == lv]), key=str.lower)
                    if not arts:
                        help_text("No artists start with this letter.")
                    else:
                        cnt = AB.value_counts()
                        artist = st.selectbox("2) Choose an artist", arts, index=None, format_func=lambda a: f"{a} ({cnt[a]} songs)",
                                              placeholder="Choose an artist", key=f"artist_{lv}")
                        if artist:
                            rows = sorted(np.where(AB == artist)[0], key=lambda i: (SB["year"][i], SB["title"][i]))
                            song = st.radio(f"Songs by {artist} ({len(rows)})", rows, index=None,
                                            format_func=lambda i: f"{SB['title'][i]} ({int(SB['year'][i])})",
                                            key=f"asong_{artist}")
                            if song is not None and song != ss["bsong"]:
                                ss["bsong"] = int(song)
                                st.rerun()
            else:
                H("<p>Popular picks:</p>")
                c = st.columns(2)
                for k, (lab, i) in enumerate(zip(["Someone Like You", "Happy", "Uptown Funk", "Shape of You"], EX)):
                    c[k % 2].button(lab, key=f"ex{k}", on_click=lambda i=i: ss.update(bsong=i), width="stretch")
            b_ = ss["bsong"]
            H(f"<div class='picked'><b>Currently selected</b>{_html.escape(labels[b_])}</div><hr>")
            help_text("We keep only Melon K-pop songs with the same top emotion, then pick the 5 with the highest cosine "
                      "similarity of the 18 emotion shares.")
        with main:
            r = D.rec(ss["bsong"])
            p, op = r["p"], np.argsort(-r["p"], kind="stable")
            i = r["i"]
            H("<h2>The 5 K-pop songs most similar in emotion to the Billboard song</h2>")
            well("<b>What this app takes from the analysis</b><br>In step ③ we saw that K-pop divides emotions between "
                 "languages. So for each recommended song we also show <b>whether the similarity comes from the English lyrics "
                 "or the Korean lyrics</b>.", "lead-box")
            well(f"<h3>{_html.escape(labels[i])}</h3><p>Top emotion {E[op[0]]} {pc(p[op[0]], 0)} · 2nd {E[op[1]]} "
                 f"{pc(p[op[1]], 0)} · 3rd {E[op[2]]} {pc(p[op[2]], 0)}</p>")
            H(f"<h3>Step 4 · Recommended K-pop Top 5 (out of {len(r['cand'])} {E[r['t']]} candidates)</h3>")
            cards = []
            for k, j in enumerate(r["picks"]):
                q = D.CM[j]
                oq = np.argsort(-q, kind="stable")
                dj = int(np.argmax(np.abs(q - p)))
                dval = q[dj] - p[dj]
                if not r["fb"][k]:
                    why = (f"Same top emotion, {E[op[0]]} (Billboard {pc(p[op[0]], 0)} · this song {pc(q[op[0]], 0)}). "
                           + (f"Same 2nd emotion too, {E[op[1]]}. " if op[1] == oq[1]
                              else f"2nd emotion: Billboard {E[op[1]]}, this song {E[oq[1]]}. "))
                else:
                    why = f"Added a song with a different top emotion ({E[oq[0]]}) due to too few candidates. "
                why += f"Biggest difference: {E[dj]} (this song has {abs(dval) * 100:.0f}%p {'more' if dval > 0 else 'less'})"
                cards.append(rec_card(k + 1, SM["title"][j], SM["artist"][j], tile=E[oq[0]], tile_emo=E[oq[0]],
                                      chips=[int(SM["year"][j]), f"Korean lyrics {100 - SM['eng_pct'][j]:.0f}%",
                                             f"Similarity <b>{pc(r['sim'][j])}</b>"], why=why,
                                      note="This slot was filled with a song with a different top emotion because there were "
                                           "fewer than 5 candidates." if r["fb"][k] else None))
            H("<div class='mlist'>" + "".join(cards) + "</div>")
            H("<h3>How we picked</h3>")
            c1, c2, c3 = st.columns(3)
            with c1:
                H("<h4>Step 1 · Emotion mix of the chosen song (top 6)</h4>")
                st.image(PL.png(PL.rec1(D, r), 4.2, 2.6, dpi=110), width="stretch")
            with c2:
                n = len(r["cand"])
                H("<h4>Step 2 · Keep only songs with the same top emotion</h4>"
                  f"<h3>{n} / {len(SM)} songs</h3><p>Melon K-pop songs whose top emotion is {E[r['t']]} ({pc(n / len(SM))})</p>"
                  + (f"<p>There are only {n} candidates, so the remaining slots are filled with the most similar songs that have "
                     "a different top emotion.</p>" if n < 5 else ""))
            with c3:
                s_ = r["sim"][r["cand"]]
                H("<h4>Step 3 · Compute cosine similarity</h4>")
                help_text("Cosine similarity = Σ(Billboard × K-pop) ÷ (√ΣBillboard² × √ΣK-pop²)")
                H(f"<p>Of {len(s_)} candidates: max {pc(s_.max())}, median {pc(np.median(s_))}. Red dots are the Top 5.</p>")
            H("<h4>Which language does the similarity of the 5 recommendations come from?</h4>")
            L2 = D.reclang(r)
            a, b = st.columns([7, 5])
            with a:
                st.image(PL.png(PL.reclang(D, L2), 7, 2.6, dpi=110), width="stretch")
                help_text("Bar length = how similar that song is to the chosen Billboard song (similarity). Red = part "
                          "contributed by English lyrics, light color = part contributed by Korean lyrics.")
            with b:
                hi, lo = int(np.argmax(L2["share"])), int(np.argmin(L2["share"]))
                t0 = L2["top"][0]
                H(ins([f"On average, English lyrics contribute <b>{pc(np.mean(L2['share']), 0)}</b> of the similarity of the 5 "
                       f"recommendations. Compare it with the K-pop average ({pc(TOTAL, 0)}).",
                       f"The recommendation leaning most on English is <b>{SM['title'][L2['j'][hi]]}</b> "
                       f"({pc(L2['share'][hi], 0)}), and the one leaning most on Korean is <b>{SM['title'][L2['j'][lo]]}</b> "
                       f"(English {pc(L2['share'][lo], 0)}).",
                       f"For the #1 song ‘{SM['title'][L2['j'][0]]}’, the emotion contributing most to the similarity is "
                       f"{t0[0]} ({t0[1]}), followed by {t0[2]} ({t0[3]}). The language in parentheses mainly produced that "
                       "emotion, showing how the <b>division of emotions between languages</b> seen in step ③ worked in this "
                       "song."]))

# =====================================================================================================
#  Appendix
# =====================================================================================================
else:
    apx = st.radio("Appendix", ["Scenes", "Recommendations"], horizontal=True, key="apx", label_visibility="collapsed")
    with st.container(border=True):
        if apx == "Scenes":
            h = D.HTML["sc_apx"].replace("<div class='gorow'><a class='v8-go' data-go='body'>← Back to the scene analysis</a></div>",
                                         back_row("← Back to the scene analysis", top=True))
            for n in (2, 3, 4):                       # end of Appendix 1, 2, 3
                h = h.replace(f"<div class='step' id='apx{n}'>", back_row("← Back to the scene analysis") +
                              f"<div class='step' id='apx{n}'>")
            h = h.rstrip()
            h = h[:h.rfind("</div>")] + back_row("← Back to the scene analysis") + "</div>"   # end of Appendix 4
            render_v8("sc_apx", h)
        else:
            sub = st.radio("Feature", ["Feature 1 · Find by scene and emotion",
                                       "Feature 2 · Find by pop song (B. Recommendation methods and validation)"],
                           horizontal=True, key="apx_rec", label_visibility="collapsed")
            if sub.startswith("Feature 1"):
                n_sc = len(D.SC["songs"])
                H(go_links(
                    "<div class='v8 v8-a'>" + back_row("← Back to recommendations", top=True) +
                    "<h3>Feature 1 · Find by scene and emotion</h3><p class='qline'>The scenes and emotions found in the analysis "
                    "are used directly as inputs for recommendations. Organized in the order of questions a user might ask.</p>"
                    "<div class='step'><div class='sh'><span class='stag'>Feature 1-1</span><h4>How are recommendations picked?</h4>"
                    f"</div><div class='aflow'><div><b>{n_sc:,}</b>K-pop songs with both a scene and emotions</div>"
                    "<span class='arr'>→</span><div><b>Scene</b>Only songs whose <u>dominant scene</u> is the chosen scene</div>"
                    "<span class='arr'>→</span><div><b>English share</b>Remove songs outside the slider range</div>"
                    "<span class='arr'>→</span><div><b>TOP 5</b>Highest share of the chosen emotion (ties: more emotion words "
                    "first)</div></div><p class='legend'>Emotion shares are the same values as in the emotion analysis (log "
                    "correction + smoothing). Each song has one dominant scene, so a song is left out of the candidates if the "
                    "chosen scene is not its dominant scene, even if that scene is mixed in.</p></div>"
                    "<div class='step'><div class='sh'><span class='stag'>Feature 1-2</span><h4>How many candidates per scene, "
                    "and how much English is mixed in?</h4></div><div class='look'><b>What to look at</b> The number of candidate "
                    "songs per scene (bar length) and their mix of English shares (color).</div></div></div>"))
                plot("a1_pool", w=9.5, h=420 / 96)
                H("<div class='v8 v8-a'><div class='take'><b>What we learn</b>"
                  f"{scn('썸')} has only 80 candidates. For {scn('당당함')} and {scn('끌림·설렘')}, 55–57% of candidates have 30%+ "
                  f"English, so narrowing the English share cuts the candidates a lot, while for the {scn('이별')}-related scenes "
                  "70–79% have under 10% English.</div><p class='legend'>Before moving the slider, you can estimate ‘how many "
                  "songs remain if I look only at Korean songs in this scene’. This matches step ⑤ (English grew within the same "
                  "scene).</p>"
                  "<div class='step' id='ar1_3'><div class='sh'><span class='stag'>Feature 1-3</span><h4>Which emotions are good "
                  "to pick for each scene?</h4></div><div class='look'><b>What to look at</b> For each scene, when each of the 18 "
                  "emotions is picked one at a time, how many emotions are strong (dark orange) · moderate (light orange) · weak "
                  "(gray), depending on what % of that emotion the TOP 5 carry on average. Same criteria and colors as the dots "
                  "next to the emotion chips on the Feature 1 screen.</div></div></div>")
                plot("a1_fit", w=9.5, h=420 / 96)
                R1 = D.HTML["sc_repeat"]
                H(f"<div class='v8 v8-a'><div class='take'><b>What we learn</b>{scn('당당함')} and {scn('끌림·설렘')} give strong "
                  f"songs for most emotions picked (14–15 strong). {scn('이별 후 회상')} and {scn('헤어짐')} have only 6 strong, "
                  f"and if you pick emotions like {emo('신남')}·{emo('자신감')}, even the TOP 5 hardly carry that emotion.</div>"
                  "<p class='legend'>The ‘characteristic emotions’ in the table below use the same criteria as the scene analysis "
                  "(average of the two periods 2006–10 and 2021–25, emotion-word basis), and to keep rare emotions from rising "
                  "to the top, only emotions at 3% or more in that scene are counted. Candidate songs are from all 20 years.</p>"
                  + D.HTML["sc_a1_table"]
                  + "<div class='step'><div class='sh'><span class='stag'>Feature 1-4</span><h4>Aren't the same songs "
                    "recommended over and over?</h4></div><div class='take'><b>What we learn</b>Across the TOP 5 of all 180 "
                    f"combinations (10 scenes × 18 emotions, {R1['slots']} slots), {R1['songs']} different songs appear, and the "
                    f"most any one song appears is {R1['max']} times. Recommendations do not pile onto a few songs.</div></div>"
                    "<div class='step'><div class='sh'><span class='stag'>Feature 1-5</span><h4>Limitations</h4></div>"
                    "<ul class='lim'><li><b>Filtering uses only one dominant scene.</b> A song is left out of the candidates if "
                    "the chosen scene is not its dominant scene, even if that scene is mixed in.</li><li><b>Emotions are "
                    "measured from lyric words.</b> The mood of the melody and arrangement is not reflected.</li><li><b>Some "
                    "combinations have hardly any strong songs</b> (weak in Feature 1-3). In that case a notice appears on the "
                    "Feature 1 screen.</li><li><b>The YouTube button</b> opens search results for the artist and title. It may "
                    "not be the official video.</li></ul></div></div>")
                H(go_links("<div class='v8'>" + back_row("← Back to recommendations") + "</div>"))
            else:
                MT = R["methods"]["m"]
                H(go_links("<div class='v8'>" + back_row("← Back to recommendations", top=True) +
                           "</div><h2>Comparing and validating recommendation methods</h2>"
                           "<h2>Which method should we recommend with?</h2>"))
                sec("Comparing three recommendation methods (top 5 picked for each of the 1,702 Billboard songs)")
                ms = {"cos": "Cosine similarity", "top12": "Top-1·2 emotion match", "hyb": "Hybrid method"}
                rows = [("Top emotion matches (higher is better)", "same1"), ("Both top 1·2 match (higher is better)", "same12"),
                        ("Emotion mix difference (lower is better)", "dist"), ("Candidates tied for 1st (lower is better)", "ties"),
                        ("Top 5 kept when α changes (higher is better)", "jac"),
                        ("Max recommendations for one song (lower = less concentrated)", "maxhub")]

                def fmt(m, k):
                    m = MT[m]
                    return {"same1": lambda: pc(m["same1"], 0), "same12": lambda: pc(m["same12"], 0),
                            "dist": lambda: num(m["dist"]), "ties": lambda: f"{one(m['ties']):g} songs",
                            "jac": lambda: f"{one(m['jac1']):.2f}~{one(m['jac3']):.2f}",
                            "maxhub": lambda: f"{one(m['maxhub'])} times"}[k]()
                t = pd.DataFrame({"Metric": [r_[0] for r_ in rows]})
                for k, lab in ms.items():
                    t[lab] = [fmt(k, r_[1]) for r_ in rows]
                table(t)
                H(ins([f"The hybrid method matches the top emotion <b>{pc(MT['hyb']['same1'], 0)}</b> of the time while keeping "
                       f"the emotion mix difference (<b>{num(MT['hyb']['dist'])}</b>) almost as low as cosine "
                       f"({num(MT['cos']['dist'])}), so the app uses this method.",
                       f"Its limitation is concentration. The most recommended song is {one(MT['hyb']['hub_song'])}, appearing "
                       f"<b>{one(MT['hyb']['maxhub'])} times</b>."]))
                H("<hr><h2>Are the recommended K-pop songs really similar? Comparing with the most similar pop songs</h2>")
                sec("How well K-pop can stand in, by emotion")
                LK = R["link"]
                cov = LK["cov"]
                a, b = st.columns(2)
                with a:
                    H("<h4>Distance to the 5 nearest songs, by top emotion</h4>")
                    plot("r2db", w=8, h=5.2)
                    help_text("Number on the right = ratio (to Melon ÷ among Billboard). Earnest, the weakest link, is highlighted.")
                with b:
                    c1 = cov[cov["emotion"] == "Earnest"].iloc[0]
                    ratio = c1["ratio"]
                    H(ins([f"The average distance to the 5 nearest Melon songs is <b>{num(c1['melon'])}</b>, versus "
                           f"<b>{num(c1['bb'])}</b> among Billboard songs, a ratio of <b>{ratio:.2f}</b> (overall "
                           f"{LK['all']['nm'] / LK['all']['nb']:.2f}).",
                           f"Songs whose top emotion is Earnest number <b>{int(c1['mel_n'])}</b> on Melon and <b>{int(c1['n'])}</b> "
                           "on Billboard.",
                           "K-pop has few songs centered on this emotion, so the link is weak." if ratio >= 1.35 else
                           "K-pop has more songs centered on this emotion, so more similar songs can be found on Melon than "
                           "among Billboard songs." if ratio < 1 else "Fairly similar songs can be found in K-pop too."]))
                sec("Which K-pop songs connect to Billboard?")
                a, b = st.columns(2)
                with a:
                    H("<h4>Average number of recommendations per Melon song, by release year</h4>")
                    plot("r2yr", w=7, h=3.2)
                with b:
                    H("<h4>Average number of recommendations by English-share range</h4>")
                    plot("r2eng", w=6.5, h=1.9)
                    yr = LK["yr"]
                    H(ins([f"More recent K-pop songs are recommended more often (<b>{yr['slope']:+.1f} times</b> per decade, "
                           f"{pval(yr['p'])}).",
                           f"But controlling for the English share weakens this year effect (t = {yr['t']:.1f} → {yr['t_adj']:.1f}). "
                           "Songs are recommended not because they are recent but because they have more English.",
                           f"K-pop with 50%+ English is recommended <b>{LK['eng']['rate'].iloc[2]:.1f} times</b> on average, and "
                           f"songs with 0% English <b>{LK['eng']['rate'].iloc[0]:.1f} times</b>."]))
                well("<b>Conclusion</b> The hybrid method keeps the top emotion while also picking songs with a close emotion mix. "
                     "But for Hopeful·Earnest·Gleeful songs, which are common in pop, K-pop has few similar songs, so the link is "
                     "weak and recommendations pile onto the same songs. K-pop songs with more English are recommended more "
                     "often, so English lyrics act as the link between the two charts.")
                H(go_links("<div class='v8'>" + back_row("← Back to recommendations") + "</div>"))

# 'v8-go' links press the hidden buttons instead of reloading the page (no blank screen, state kept).
# Installed once into the app page: also remembers the scroll position for the Appendix 'back' buttons,
# and scrolls with the app's top bar taken into account, so a title lands just below it.
components.html("""<script>
(function() {
  const w = window.parent;
  if (w.__d1nav === 3) return;
  w.__d1nav = 3;
  function install() {
    const main = () => document.querySelector('[data-testid="stMain"]') || document.scrollingElement;
    window.__d1scroll = function(t) {
      const m = main(), hd = document.querySelector('[data-testid="stHeader"]');
      const off = (hd ? hd.getBoundingClientRect().height : 0) + 12;
      let y = 0;
      if (t === '__restore__') y = window.__d1retScroll || 0;
      else if (t !== '__top__') {
        const el = t === '__content__' ? document.querySelector('.st-key-d1procbody') : document.getElementById(t);
        if (el) y = m.scrollTop + el.getBoundingClientRect().top - m.getBoundingClientRect().top - off;
      }
      m.scrollTo({top: Math.max(0, y), behavior: t === '__restore__' ? 'auto' : 'smooth'});
    };
    document.addEventListener('click', function(e) {
      const a = e.target.closest ? e.target.closest('a.v8-go') : null;
      if (!a) return;
      const m = (a.getAttribute('href') || '').match(/[?&]go=([A-Za-z0-9_]+)/);
      if (!m) return;
      const b = document.querySelector('.st-key-d1go_' + m[1] + ' button');
      if (!b) return;                    // no hidden button: the link reloads the page as before
      e.preventDefault();
      if (m[1] !== 'back' && !document.querySelector('.v8-go[href*="go=back"]'))
        window.__d1retScroll = main().scrollTop;   // leaving the main text: remember where we were
      b.click();
    }, true);
  }
  const s = w.document.createElement('script');
  s.textContent = '(' + install.toString() + ')();';
  w.document.head.appendChild(s);
})();
</script>""", height=0)

if scroll_to:
    components.html(f"""<script>/* {ss.get("_scroll_n", 0)} {scroll_to} */
      const go = () => window.parent.__d1scroll && window.parent.__d1scroll('{scroll_to}');
      setTimeout(go, 700);
      if ('{scroll_to}' === '__restore__') setTimeout(go, 1600);   // again once the graphs have loaded
    </script>""", height=0)
