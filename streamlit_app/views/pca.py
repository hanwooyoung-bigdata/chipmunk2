"""TAB 1: PCA (Shoe Search, Explain PCA, Upload) — same content as the R Shiny PCA tab."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import (PLOTLY_CONFIG, ROOT, card_header, esc, h5, html_table, md, ul, value_boxes,
                    xp_answer, xp_learned, xp_question, xp_reading)
from core.pca_core import METHOD_GROUPS, LOST_EXAMPLES, NEIGHBORS, confusion_at, get_pca, image_to_vector
from core.shoe_plots import shoe_row

P = get_pca()
LEVELS = P.levels
COLORS = P.colors
BEST_K = P.LOO_BEST_K
K_MAX = P.K_MAX
VE = P.var_explained

# ---- sidebar: PCA controls ------------------------------------------------
ss = st.session_state
ss.setdefault("cat_id", int(P.ids[0]))
ss.setdefault("K", min(20, K_MAX))


def _set_K(v):
    ss["K"] = v


def _tie(i):
    ss["K"] = 20
    ss["cat_id"] = i


with st.sidebar:
    st.markdown("### PCA Controls")
    st.number_input(f"Catalogue ID ({P.ids.min()}–{P.ids.max()})", min_value=int(P.ids.min()),
                    max_value=int(P.ids.max()), step=1, key="cat_id")
    st.slider("Number of Principal Components (K)", 1, K_MAX, step=1, key="K")
    st.button(f"Use best K (K = {BEST_K})", type="primary", on_click=_set_K, args=(BEST_K,))
    md('<p class="shoe-caption" style="margin-top:6px;">Best K = the K with the highest leave-one-out accuracy '
       '(Explain PCA → tab 3).</p>')
    st.divider()
    st.markdown("**Try a tied vote**")
    md('<p class="shoe-caption">At K = 20, these shoes get a 2 : 2 : 1 vote. Click one to load it (K is set to 20) '
       'and see how the tie is broken under the Top 5 table.</p>')
    for pair in ([26, 43], [575, 2]):
        for col, i in zip(st.columns(2), pair):
            col.button(f"ID {i}", key=f"tie_{i}", on_click=_tie, args=(i,), width="stretch")
    md('<p class="shoe-caption">ID 575 and ID 2: the nearest shoe\'s category loses because it has only 1 vote '
       '(ID 2 ends up wrong).</p>')

K = int(ss["K"])
row = P.row_of(ss["cat_id"])
if row is None:
    st.error("Catalogue ID not found.")
    st.stop()
q_vec = P.X[row]
q_id = int(P.ids[row])
q_actual = P.cat[row]
search = P.find_similar(q_vec, K, exclude_id=q_id)
top5 = search["top5"]


def badges(cats):
    return " ".join(P.badge(c) for c in cats)


def gallery(t5):
    return shoe_row([dict(vector=P.X[P.row_of(t5["ID"].iloc[j])],
                          title=f"#{j + 1} ID {t5['ID'].iloc[j]}\n{t5['Category'].iloc[j]}",
                          bottom=f"Distance = {t5['Distance'].iloc[j]:.2f}") for j in range(NEIGHBORS)],
                    height=2.9)


def vote_html(cats):
    cats = list(cats)
    order = list(dict.fromkeys(cats))                  # order of first appearance
    counts = {c: cats.count(c) for c in order}
    return order, counts, " &nbsp; ".join(f"{P.badge(c)} {counts[c]}" for c in order)


tab_search, tab_explain, tab_upload = st.tabs(["Shoe Search", "Explain PCA", "Upload"])

# =========================================================================== Shoe Search
with tab_search:
    with st.container(border=True):
        card_header("Search Results and Prediction")
        md(f'<div class="shoe-caption" style="margin-bottom:4px;"><b>Category colors: </b>{badges(LEVELS)}</div>')
        correct = search["prediction"].lower() == q_actual.lower()
        value_boxes([
            dict(title="Predicted category", value=search["prediction"], bg=COLORS[search["prediction"]], fg="#FFFFFF"),
            dict(title="Actual category", value=q_actual, bg=COLORS[q_actual], fg="#FFFFFF"),
            dict(title="Result", value="Correct" if correct else "Incorrect", bg="#FFFFFF",
                 fg="#2E9E5B" if correct else "#D64545"),
            dict(title="Nearest distance", value=f"{top5['Distance'].iloc[0]:.1f}",
                 sub=f"ID {search['best_id']} at K = {K}", bg="#FFFFFF", fg="#4A3222"),
        ])
        st.divider()
        c1, c2 = st.columns([5, 7])
        with c1:
            with st.container(border=True):
                card_header("Best Match")
                bid = search["best_id"]
                st.image(shoe_row([dict(vector=P.X[P.row_of(bid)], title=f"Catalogue ID {bid}")],
                                  height=2.6, width_per=2.6), width=260)
        with c2:
            with st.container(border=True):
                card_header("Top 5 Similar Shoes")
                t = top5.copy()
                t["Category"] = [P.badge(c) for c in t["Category"]]
                t["Distance"] = [f"{d:.2f}" for d in t["Distance"]]
                html_table(t, escape=False)
                order, counts, vtxt = vote_html(top5["Category"])
                mx = max(counts.values())
                tied = [c for c in order if counts[c] == mx]
                if len(tied) > 1:
                    explain = (f"Tie between {' and '.join(tied)} ({mx} votes each). {search['prediction']} is chosen "
                               f"because its closest shoe is at rank #{list(top5['Category']).index(search['prediction']) + 1}, "
                               "ahead of the other tied categories.")
                else:
                    explain = f"{search['prediction']} has the most votes ({mx} of {NEIGHBORS})."
                md(f"<p><b>Votes: </b>{vtxt}</p><p class='shoe-caption'>{esc(explain)}</p>")

        st.markdown("#### Top 5 Nearest Neighbors")
        st.image(gallery(top5), width="stretch")
        md('<p class="shoe-caption">Distance = Euclidean distance to the selected shoe using its first K PC scores '
           '(smaller = more similar).</p>')

        with st.expander("How are the distance and the predicted category decided?"):
            md("<p><b>1. Distance: </b>Every shoe is turned into K numbers (its PC scores). The distance between the "
               "selected shoe (q) and a catalogue shoe (s) is the straight-line (Euclidean) distance between their K scores:</p>")
            st.image(str(ROOT / "www" / "distance.jpg"))
            md("<p>A smaller distance means a more similar shoe. The selected shoe itself is left out, so it cannot match "
               "itself. Because only the first K scores are used, the distances and even the ranking can change when you "
               "move the K slider.</p>"
               "<p><b>2. Majority vote: </b>The 5 nearest shoes each vote for their own category, and the category with "
               "the most votes is the prediction.</p>"
               "<p><b>3. Tie-break: </b>If two categories get the same number of votes, the one whose shoe appears first "
               "in the ranking (i.e., the closest shoe) wins.</p>")
            html_table(pd.DataFrame({
                "Top 5 categories (rank 1 → 5)": ["Shoes, Shoes, Slippers, Boots, Boots", "Slippers, Boots, Shoes, Shoes, Boots"],
                "Votes": ["Shoes 2 · Boots 2 · Slippers 1", "Boots 2 · Shoes 2 · Slippers 1"],
                "Prediction": ["Shoes (tied with Boots, but Shoes is at rank 1)",
                               "Boots (first tied shoe is at rank 2; Slippers is closest but has only 1 vote)"]}))
            md('<p class="shoe-caption">Illustrative examples. For real tied votes, click ID 26 or ID 43 under '
               '\'Try a tied vote\' in the sidebar.</p>')

        st.divider()
        st.markdown("#### PCA Image Comparison")
        cols = st.columns(3)
        for col, (hdr, vec) in zip(cols, [("Selected Shoe", q_vec), ("Average Shoe", P.x_bar),
                                          ("PCA Reconstruction", P.reconstruct(q_vec, K))]):
            with col:
                with st.container(border=True):
                    card_header(hdr)
                    st.image(shoe_row([dict(vector=vec)], height=2.2, width_per=2.2), width=220)

        lost_txt = ", ".join(f"{c} {100 * P.LOST_BY_CAT[c].iloc[K - 1]:.0f}%" for c in LEVELS)
        recon_caption = (f"K = {K} keeps {P.cum_var[K - 1]:.1f}% of the pixel variation across catalogue photos. "
                         f"This shoe loses {100 * P.detail_lost(q_vec, K):.0f}% of its detail (its difference from the "
                         f"Average Shoe). Average loss: {lost_txt}.")
        md('<div class="d1-method-grid">'
           '<div><b>Selected Shoe</b><p>The chosen catalogue photo, stored as a 64 × 64 grayscale image: 4,096 numbers '
           'from 0 (black) to 255 (white). This shoe itself is excluded from the search results.</p></div>'
           '<div><b>Average Shoe</b><p>The pixel-by-pixel average of all catalogue photos. Sharp areas are where most '
           'shoes look alike; blurry areas are where they differ. Every shoe is described by how it differs from this image.</p></div>'
           '<div><b>PCA Reconstruction</b><p>The selected shoe rebuilt from only K numbers: Average + score<sub>1</sub> × '
           'PC<sub>1</sub> + … + score<sub>K</sub> × PC<sub>K</sub>. Fine details are lost when K is small.</p>'
           f'<p><b>{esc(recon_caption)}</b></p>'
           '<p>Shoe Search measures distances using these same K numbers, so details missing here are also ignored by '
           'the search.</p></div></div>')

        with st.expander("What do these three images show?"):
            md("<p><b>How the app sees a shoe: </b>Selected − Average = how this shoe differs from a typical shoe → that "
               "difference is compressed into K numbers (PC scores) → Average + those K numbers = Reconstruction.</p><ol>"
               "<li><b>Selected − Average: </b>Subtracting the Average Shoe from the Selected Shoe leaves only what makes "
               "this shoe different from a typical shoe, for example a higher ankle or a darker sole.</li>"
               "<li><b>Compressed into K numbers: </b>From the whole catalogue, PCA has learned the most common patterns "
               "of difference between shoes (the principal components). Each PC score says how strongly one of these "
               "patterns appears in this shoe, so K numbers replace 4,096 pixels.</li>"
               "<li><b>Average + those K numbers: </b>Starting from the Average Shoe and adding each pattern in the amount "
               "given by its score rebuilds the shoe. The closer the Reconstruction looks to the original, the better the "
               "K numbers describe the shoe.</li></ol>")

# =========================================================================== Explain PCA
best_acc = P.loo_by_cat.iloc[BEST_K - 1]
easiest = best_acc.idxmax()
hardest = best_acc.idxmin()
hard_curve = P.loo_by_cat[hardest].to_numpy()
MA = P.method_acc
current_name = MA.index[0]

with tab_explain:
    with st.container(border=True):
        card_header("Explain PCA | What PCA learns about shoes, and where it fails")
        md('<p class="xp-question">Key findings</p>')
        items = [
            f"PCA's two biggest patterns are overall brightness (PC1, {VE[0]:.0f}% of pixel variation) and shaft height "
            f"(PC2, {VE[1]:.0f}%), not small details such as straps.",
            f"So {easiest.lower()} are easy to recognise ({100 * best_acc.max():.0f}% correct) but {hardest.lower()} are "
            f"not ({100 * best_acc.min():.0f}%); overall accuracy is {100 * P.loo_overall[BEST_K - 1]:.0f}% at the best K = {BEST_K}.",
            f"Adding PCs does not fix this: {hardest.lower()} accuracy peaks at {100 * hard_curve.max():.0f}% "
            f"(K = {int(np.argmax(hard_curve)) + 1}) and ends at {100 * hard_curve[-1]:.0f}% (K = {K_MAX}).",
            f"Better ways of using the PC scores help only a little: the best idea reaches {100 * MA['Overall'].max():.0f}% "
            f"(from {100 * MA['Overall'].iloc[0]:.0f}%), so the limit is in the 64 × 64 grayscale images.",
        ]
        md('<ol class="xp-findings">' + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ol>")
        md('<p class="shoe-caption">Each tab below answers one question: a short answer, the graphs that support it, and '
           'what we learned. The selected shoe and the K slider in the sidebar still apply.</p>')

    x1, x2, x3, x4 = st.tabs(["1. What does PCA look at?", "2. Which shoes can it tell apart?",
                              "3. How many PCs, and what is the limit?", "4. Can we do better?"])

    # ---- Tab 1 -------------------------------------------------------------
    with x1, st.container(border=True):
        xp_question("Question: PCA turns 4,096 pixels into a few patterns. What are those patterns?")
        xp_answer(f"The biggest patterns are overall brightness (PC1, {VE[0]:.0f}%) and shaft height (PC2, {VE[1]:.0f}%), "
                  "not details like straps or open toes.")
        h5("The average shoe")
        a, b = st.columns([4, 8])
        with a:
            st.image(shoe_row([dict(vector=P.x_bar, title="Average shoe")], height=2.4, width_per=2.4), width=240)
        with b:
            xp_reading(ul(["<b>Sharp sole and toe: </b>almost every catalogue shoe has them in the same place.",
                           "<b>Blurry area above the ankle: </b>this is where shoes differ most, because some shoes have "
                           "a tall shaft and most do not."]))
        h5("The four biggest patterns (eigenshoes)")
        md('<div class="xp-legend"><span class="pca-swatch" style="background:#C64342;"></span>red and '
           '<span class="pca-swatch" style="background:#245A9C;"></span>blue areas change in opposite directions; white '
           'areas barely matter. The % is the share of all pixel variation.</div>')
        st.image(shoe_row([dict(vector=P.loadings[:, k], title=f"PC{k + 1} ({VE[k]:.1f}%)", signed=True)
                           for k in range(4)], height=2.5), width="stretch")
        xp_reading(ul([
            "<b>PC1 (brightness): </b>one color over the whole shoe, so the biggest difference between photos is how dark "
            "or bright the shoe is overall.",
            "<b>PC2 (shaft height): </b>the ankle and shaft against the toe and heel, so a tall-shafted shoe sits at one "
            "end and a low shoe at the other.",
            "<b>PC3, PC4: </b>smaller contrasts between parts of the shoe. Details such as straps or open toes are too "
            "small to appear among the biggest patterns."]))
        xp_learned("PCA does not know the categories. It ranks patterns by how much they vary across photos, so its "
                   "biggest patterns are brightness and shaft height. <b>Whether a pattern helps to tell categories apart "
                   "is a different question:</b> tab 2 answers it.")

    # ---- Tab 2 -------------------------------------------------------------
    with x2, st.container(border=True):
        xp_question("Question: using these patterns, which categories are recognised well, and why?")
        xp_answer(f"Only {easiest.lower()} stand apart ({100 * P.loo_by_cat[easiest].iloc[K - 1]:.0f}% correct at K = {K}), "
                  "because they are the only category marked by one big pattern: a tall shaft (PC2). The other categories "
                  "share a low silhouette and overlap.")

        h5("Each category on the two biggest patterns (PC1 and PC2)")
        xy = P.scores[:, :2]
        t5_rows = [P.row_of(i) for i in top5["ID"]]
        titles = [f"<b>{c}</b>: {100 * P.loo_by_cat[c].iloc[K - 1]:.0f}% correct at K = {K}" for c in LEVELS]
        fig = make_subplots(rows=2, cols=2, shared_xaxes=True, shared_yaxes=True, subplot_titles=titles,
                            horizontal_spacing=0.05, vertical_spacing=0.09)
        hover = np.array(P.hover)
        for i, c in enumerate(LEVELS):
            r, cc = i // 2 + 1, i % 2 + 1
            is_c = P.cat == c
            first = i == 0
            fig.add_trace(go.Scatter(x=xy[~is_c, 0], y=xy[~is_c, 1], mode="markers", name="Other categories",
                                     legendgroup="other", showlegend=first, marker=dict(color="#D5DBDF", size=4),
                                     text=hover[~is_c], hoverinfo="text"), r, cc)
            fig.add_trace(go.Scatter(x=xy[is_c, 0], y=xy[is_c, 1], mode="markers", name=c,
                                     marker=dict(color=COLORS[c], size=5, opacity=0.8),
                                     text=hover[is_c], hoverinfo="text"), r, cc)
            fig.add_trace(go.Scatter(x=xy[t5_rows, 0], y=xy[t5_rows, 1], mode="markers", name="Top 5 matches",
                                     legendgroup="top5", showlegend=first,
                                     marker=dict(color="#E74C3C", size=11, symbol="circle-open", line=dict(width=2)),
                                     text=[f"Match #{j + 1}<br>{hover[t5_rows[j]]}" for j in range(NEIGHBORS)],
                                     hoverinfo="text"), r, cc)
            fig.add_trace(go.Scatter(x=[xy[row, 0]], y=[xy[row, 1]], mode="markers", name="Selected photo",
                                     legendgroup="selected", showlegend=first,
                                     marker=dict(color="black", size=12, symbol="diamond", line=dict(color="#FFD43B", width=2)),
                                     text=[f"Selected ID: {q_id}"], hoverinfo="text"), r, cc)
        for cc in (1, 2):
            fig.update_xaxes(title_text=f"PC1: brightness ({VE[0]:.1f}%)", row=2, col=cc)
        for r in (1, 2):
            fig.update_yaxes(title_text=f"PC2: shaft height ({VE[1]:.1f}%)", row=r, col=1)
        fig.update_layout(height=720, legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"),
                          margin=dict(t=40, l=60, r=20, b=70),
                          plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        fig.update_xaxes(showgrid=True, gridcolor="#EEEEEE", zeroline=True, zerolinecolor="#DDDDDD")
        fig.update_yaxes(showgrid=True, gridcolor="#EEEEEE", zeroline=True, zerolinecolor="#DDDDDD")
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
        xp_reading(ul([
            "Each panel colors one category; all other shoes are gray. The panel title is that category's accuracy at the current K.",
            "<b>Boots </b>sit in the upper part (high PC2 = tall shaft), mostly apart from the gray cloud.",
            "<b>Sandals, slippers and shoes </b>all sit in the lower part and overlap each other, so PC1 and PC2 cannot separate them.",
            "Black diamond = the selected shoe, red circles = its Top 5 matches. Hover over a dot to see its ID."]))

        h5("How each category differs from the average shoe")
        bound = max(np.abs(d).max() for d in P.cat_diff.values())
        size = {c: float(np.sqrt(np.mean(P.cat_diff[c] ** 2))) for c in LEVELS}
        st.image(shoe_row([dict(vector=P.cat_diff[c], title=f"{c} - average", signed=True, bound=bound,
                                title_col=COLORS[c], bottom=f"difference size {size[c]:.1f}") for c in LEVELS],
                          height=2.7), width="stretch")
        a, b = P.MOST_ALIKE["pair"]
        xp_reading(ul([
            "Each image = the average shoe of one category minus the average of all shoes, on the same color scale "
            "(red = brighter, blue = darker than average).",
            "<b>Boots </b>show strong colors around the ankle and shaft: one clear feature marks them out.",
            esc(f"{a} and {b} differ from the average in the most similar way (correlation r = {P.MOST_ALIKE['r']:.2f}; "
                "1 = identical pattern), so their average shapes are hard to tell apart."),
            esc("Difference size (under each image, average pixel difference): "
                + ", ".join(f"{c} {size[c]:.1f}" for c in LEVELS)
                + f". {min(size, key=size.get)} are the closest to the average shoe, so they have no strong pattern of their own.")]))

        h5("So which PCs do separate each category?")
        pc_names = [f"PC{k}" for k in range(1, P.DISC_PCS + 1)]
        y_max = 1.15 * P.pc_t.to_numpy().max()
        fig = make_subplots(rows=2, cols=2, shared_xaxes=True, horizontal_spacing=0.04, vertical_spacing=0.09,
                            subplot_titles=[f"<b>{c}</b>" for c in LEVELS])
        for i, c in enumerate(LEVELS):
            tv = P.pc_t[c].to_numpy()
            top2 = [k in P.best_t_pcs[c] for k in range(1, P.DISC_PCS + 1)]
            fig.add_trace(go.Bar(x=pc_names, y=tv, showlegend=False,
                                 marker_color=["#18BC9C" if t else "#BDC3C7" for t in top2],
                                 text=[f"{v:.1f}" if t else "" for v, t in zip(tv, top2)], textposition="outside",
                                 textfont=dict(size=11, color="#2C3E50"), cliponaxis=False,
                                 hovertext=[f"{c} vs. all other shoes<br>{n}: |t| = {v:.1f}" for n, v in zip(pc_names, tv)],
                                 hoverinfo="text"), i // 2 + 1, i % 2 + 1)
        for i, c in enumerate(LEVELS):
            fig.layout.annotations[i].font.color = COLORS[c]
        fig.update_yaxes(range=[0, y_max])
        fig.update_layout(height=440, margin=dict(t=40, l=40, r=20, b=30), plot_bgcolor="#FFFFFF")
        fig.update_yaxes(showgrid=True, gridcolor="#EEEEEE")
        st.plotly_chart(fig, width="stretch", config={**PLOTLY_CONFIG, "displayModeBar": False})
        best_t = P.pc_t.max()
        top_pc = {c: P.best_t_pcs[c][0] for c in LEVELS}
        strong = best_t.idxmax()
        others = [c for c in LEVELS if c != strong]
        gain = MA.loc["Standardized + 5-check", "Overall"] - MA.loc["Standardized PCs", "Overall"]
        xp_reading(ul([
            "Each panel compares one category with all other shoes on PC1–PC10. A taller bar (larger |t|) means the "
            "category sits further from the other shoes on that PC. Green = that category's top 2 PCs (value on top).",
            "<b>All four panels use the same scale, </b>so the bars can be compared between categories.",
            f"{P.badge(strong)} are set apart by one PC: PC{top_pc[strong]} reaches |t| = {best_t[strong]:.1f}.",
            "For the others even the best PC is much smaller: "
            + ", ".join(f"{P.badge(c)} PC{top_pc[c]} {best_t[c]:.1f}" for c in others)
            + f" ({100 * best_t[others].min() / best_t[strong]:.0f}% to {100 * best_t[others].max() / best_t[strong]:.0f}% "
              f"of the {strong.lower()}' PC{top_pc[strong]}). Every other PC is lower still.",
            "<b>So no single PC, or pair of PCs, separates sandals, shoes and slippers. </b>"
            f"Using only each category's top 2 PCs reaches just {100 * MA.loc['One-vs-rest (2 PCs per category)', 'Overall']:.0f}%, "
            f"and giving them 3 times the weight adds {100 * gain:.1f} points (tab 4)."]))

        h5("Where the wrong predictions go (confusion matrix)")
        cm = confusion_at(K)
        cmv = cm.to_numpy()
        pct = 100 * cmv / cmv.sum(axis=1, keepdims=True)
        fig = go.Figure(go.Heatmap(
            x=LEVELS, y=LEVELS, z=pct, colorscale=[[0, "#FFFFFF"], [1, "#2A9D8F"]], zmin=0, zmax=100,
            colorbar=dict(title="% of row"),
            text=[[f"Real: {LEVELS[i]}<br>Predicted: {LEVELS[j]}<br>{cmv[i, j]} shoes ({pct[i, j]:.0f}%)"
                   for j in range(len(LEVELS))] for i in range(len(LEVELS))], hoverinfo="text"))
        for i in range(len(LEVELS)):
            for j in range(len(LEVELS)):
                fig.add_annotation(x=LEVELS[j], y=LEVELS[i], text=f"{cmv[i, j]}<br>({pct[i, j]:.0f}%)", showarrow=False,
                                   font=dict(color="white" if pct[i, j] > 55 else "#264653"))
        fig.update_layout(height=380, xaxis=dict(title="Predicted category", side="top"),
                          yaxis=dict(title="Real category", autorange="reversed"), margin=dict(t=60, l=60, r=20, b=20))
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
        items = []
        for c in LEVELS:
            r_ = cm.loc[c]
            wrong = r_.drop(c)
            txt = f"{100 * r_[c] / r_.sum():.0f}% correct"
            if wrong.sum() > 0:
                txt += f"; most mistakes are predicted as {wrong.idxmax()} ({wrong.max()} of {wrong.sum()} mistakes)."
            items.append(f"{P.badge(c)} {txt}")
        off = cmv.copy()
        np.fill_diagonal(off, 0)
        # R which(arr.ind = TRUE)[1, ]: first cell in column order
        bi, bj = sorted(map(tuple, np.argwhere(off == off.max())), key=lambda t: (t[1], t[0]))[0]
        fr, to = LEVELS[bi], LEVELS[bj]
        extra = (" A sandal can look like a slipper with holes, but a slipper rarely looks like a sandal."
                 if (fr, to) == ("Sandals", "Slippers") else "")
        items.append(f"<b>Mistakes are one-sided:</b> {cm.loc[fr, to]} {fr.lower()} are predicted as {to.lower()}, but only "
                     f"{cm.loc[to, fr]} {to.lower()} are predicted as {fr.lower()}.{extra}")
        xp_reading("<p>Rows = real category, columns = predicted category, using the 5 nearest neighbours at the current K "
                   "(each shoe is left out of its own search). The diagonal is correct; darker cells off the diagonal show "
                   "which categories are confused.</p>" + ul(items))

        xp_learned("Classification works when a category's defining feature is also one of PCA's biggest patterns: the "
                   "shaft of a boot is PC2. <b>When the difference is small and varies from shoe to shoe (sandal straps, "
                   "slipper shapes),</b> the categories overlap and the 5 nearest neighbours often vote for the wrong one, "
                   "mostly in one direction: a sandal looks like a slipper with holes, but a slipper rarely looks like a "
                   "sandal. Their differences live in smaller PCs (for example PC3 and PC6 for shoes), which is why many "
                   "PCs are needed (tab 3) and why giving those PCs more weight helps a little (tab 4).")

    # ---- Tab 3 -------------------------------------------------------------
    with x3, st.container(border=True):
        xp_question("Question: if some categories are hard, does adding more PCs help?")
        xp_answer(f"No. Overall accuracy levels off at about {100 * P.loo_overall[BEST_K - 1]:.0f}% (best K = {BEST_K}), "
                  f"and {hardest.lower()} even get worse with more PCs: {100 * hard_curve.max():.0f}% at "
                  f"K = {int(np.argmax(hard_curve)) + 1}, {100 * hard_curve[-1]:.0f}% at K = {K_MAX}.")

        h5("Accuracy for each category as K grows")
        Ks = np.arange(1, K_MAX + 1)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=Ks, y=100 * P.loo_overall, mode="lines", name="Overall",
                                 line=dict(color="black", width=4),
                                 hovertext=[f"Overall<br>K = {k}: {100 * v:.1f}%" for k, v in zip(Ks, P.loo_overall)],
                                 hoverinfo="text"))
        for c in LEVELS:
            acc = 100 * P.loo_by_cat[c].to_numpy()
            fig.add_trace(go.Scatter(x=Ks, y=acc, mode="lines", name=c,
                                     line=dict(color=COLORS[c], width=2, dash="dash"),
                                     hovertext=[f"{c}<br>K = {k}: {v:.1f}%" for k, v in zip(Ks, acc)], hoverinfo="text"))
        fig.add_shape(type="line", x0=K, x1=K, y0=0, y1=100, line=dict(color="#E76F51", dash="dot"))
        fig.add_shape(type="line", x0=BEST_K, x1=BEST_K, y0=0, y1=100, line=dict(color="#666666", dash="dash"))
        fig.add_annotation(x=K, y=100, text=f"Selected K = {K}", showarrow=False, xanchor="left", yanchor="top",
                           font=dict(color="#E76F51"))
        fig.add_annotation(x=BEST_K, y=6, text=f"Best K = {BEST_K}", showarrow=False, xanchor="left")
        fig.update_layout(height=420, xaxis_title="Number of PCs (K)", yaxis=dict(title="Leave-one-out accuracy (%)",
                          range=[0, 100]), legend=dict(orientation="h", y=-0.2), margin=dict(t=20, l=60, r=20, b=20),
                          plot_bgcolor="#FFFFFF")
        fig.update_xaxes(showgrid=True, gridcolor="#EEEEEE"); fig.update_yaxes(showgrid=True, gridcolor="#EEEEEE")
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
        items = []
        for c in LEVELS:
            acc = P.loo_by_cat[c].to_numpy()
            items.append(f"{P.badge(c)} best {100 * acc.max():.0f}% at K = {int(np.argmax(acc)) + 1}; "
                         f"{100 * acc[BEST_K - 1]:.0f}% at the best overall K = {BEST_K}; {100 * acc[-1]:.0f}% at K = {K_MAX}.")
        xp_reading(f"<p>Each line is the leave-one-out accuracy for K = 1 to {K_MAX} (computed once in advance). Hover to "
                   "see exact values; click a legend item to hide a line.</p>"
                   f"<p>Overall accuracy rises quickly up to about K = 10–20, then stays flat around "
                   f"{100 * P.loo_overall[BEST_K - 1]:.0f}%. The best overall K ({BEST_K}) is a compromise between categories:</p>"
                   + ul(items))

        h5("The selected shoe rebuilt from K patterns")
        ks = sorted({1, 5, BEST_K, min(50, K_MAX), K})
        ks = [k for k in ks if k <= K_MAX]
        panels = [dict(vector=q_vec, title=f"Original\n(ID {q_id})", bottom="all 4,096 pixels")]
        for k in ks:
            lab = [s for s, ok in (("best K", k == BEST_K), ("selected", k == K)) if ok]
            panels.append(dict(vector=P.reconstruct(q_vec, k),
                               title=f"K = {k}" + (f"\n({', '.join(lab)})" if lab else ""),
                               bottom=f"{P.cum_var[k - 1]:.0f}% variation"))
        st.image(shoe_row(panels, height=3.0), width="stretch")
        xp_reading(ul([
            "Small K keeps only the silhouette; details come back as K grows. The % under each image is how much of all "
            "pixel variation those K patterns keep.",
            "The pictures keep improving after the best K, but accuracy (above) does not: most added details differ "
            "between individual shoes, not between categories."]))

        h5("What PCA throws away: sandals lose the most")
        a, b = st.columns([5, 7])
        lost = (100 * P.LOST_BY_CAT.iloc[K - 1]).sort_values(kind="stable")
        with a:
            fig = go.Figure(go.Bar(x=list(lost.index), y=lost.values, marker_color=[COLORS[c] for c in lost.index],
                                   text=[f"{v:.0f}%" for v in lost.values], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{x}: %{y:.1f}% of detail lost<extra></extra>"))
            fig.update_layout(height=300, title=dict(text=f"Average detail lost at K = {K}", font=dict(size=14)),
                              yaxis=dict(title="Detail lost (%)", range=[0, 100]), margin=dict(t=50, l=50, r=10, b=30),
                              plot_bgcolor="#FFFFFF")
            fig.update_yaxes(showgrid=True, gridcolor="#EEEEEE")
            st.plotly_chart(fig, width="stretch", config={**PLOTLY_CONFIG, "displayModeBar": False})
        with b:
            panels = []
            for c, sid in LOST_EXAMPLES.items():
                v = P.X[sid - 1]
                panels.append(dict(vector=v, title=f"{c} {sid}\noriginal"))
                panels.append(dict(vector=P.reconstruct(v, K), title=f"rebuilt from K = {K}",
                                   bottom=f"{100 * P.LOST_SHARE[sid - 1, K - 1]:.0f}% detail lost"))
            st.image(shoe_row(panels, height=3.0), width="stretch")
        xp_reading(ul([
            "Detail lost = how much of a shoe's difference from the average shoe is missing after it is rebuilt from K PCs "
            "(0% = perfect copy). The bars follow the K slider.",
            f"At K = {K}: " + ", ".join(f"{P.badge(c)} {v:.0f}%" for c, v in lost.items())
            + f". {lost.index[-1]} lose the most and {lost.index[0].lower()} the least.",
            "<b>Sandal 116: </b>the open gaps between the straps are filled in, so the rebuilt sandal looks like a closed "
            "boot. Straps and holes are small and differ from sandal to sandal, so they are the first details PCA drops.",
            "Shoe Search compares only these rebuilt versions, so a sandal without its holes is easily matched with "
            "slippers or shoes."]))
        xp_learned("More detail is not more useful information. After the best K, extra PCs mostly add details that differ "
                   "from shoe to shoe, so they can even hurt a hard category. Sandals suffer most: their defining feature "
                   "(open straps) is exactly the kind of detail PCA drops first. <b>More PCs cannot fix this. Tab 4 tests "
                   "whether a better way of using the PC scores can.</b>")

    # ---- Tab 4 -------------------------------------------------------------
    with x4, st.container(border=True):
        xp_question("Question: the PC scores stay the same. Can a better way of using them fix the hard categories?")
        best_name = MA["Overall"].idxmax()
        std_gain = 100 * (MA.loc["Standardized PCs", "Overall"] - MA.loc[current_name, "Overall"])
        xp_answer(f"A little. Giving every PC the same weight raises accuracy by {std_gain:.1f} points, and the best idea "
                  f"({best_name}) reaches {100 * MA['Overall'].max():.1f}%, up from {100 * MA.loc[current_name, 'Overall']:.1f}%. "
                  f"But no idea goes above {np.ceil(100 * MA['Overall'].max()):.0f}%: the limit is in the images, not in the method.")

        h5("The ideas we tried")
        html_table(pd.DataFrame({
            "Idea": ["<b>Change the vote</b>", "<b>Listen to the small PCs</b>", "<b>5-check</b>",
                     "<b>Use only each category's best PCs</b>"],
            "What we changed": [
                "Ask 3 or 9 nearest shoes instead of 5, or let closer shoes count more.",
                "Divide each PC score by that PC's standard deviation, so 1 unit means '1 standard deviation away' on every "
                "PC. Like comparing people by height in cm and weight in tonnes: without rescaling, the measure with the "
                "bigger numbers decides alone.",
                "Classify each shoe 4 times, each time assuming one category and giving its top 2 PCs (by |t|) 3 times "
                "more weight. The assumed category that gets the most votes from its own check wins.",
                "One-vs-rest: each category decides 'is it me?' using only its top 2 PCs."],
            "Why we tried it": [
                "Maybe 5 votes are too few or too many, and ties (2 : 2 : 1) are decided by a fixed rule.",
                "PC1 and PC2 have the widest scores and decide most of the distance, but tab 2 shows that the other "
                "categories are separated by smaller PCs.",
                "Each category has its own best PCs (tab 2), so each check looks at the shoe the way that category is best recognised.",
                "If a category is defined by 2 PCs, maybe the other PCs only add noise."]}), striped=False, escape=False)

        sds = P.scores[:, [0, 5]].std(axis=0, ddof=1)
        diff = np.array([1000, 500])
        raw = diff ** 2
        z = (diff / sds) ** 2
        std_tbl = pd.DataFrame({
            " ": ["PC1", "PC6"],
            "Score difference": [f"{d:,}" for d in diff],
            "Current: difference squared": [f"{r:,} ({100 * r / raw.sum():.0f}% of the distance)" for r in raw],
            "Usual spread (SD)": [f"{round(s):,}" for s in sds],
            "In SDs": [f"{d / s:.2f}" for d, s in zip(diff, sds)],
            "Standardized: (in SDs) squared": [f"{v:.2f} ({100 * v / z.sum():.0f}% of the distance)" for v in z]})
        md('<div class="xp-reading"><span class="xp-label">How standardizing changes the distance: an example</span>'
           '<p>Distance between two shoes = square root of (PC1 difference)² + (PC2 difference)² + … . Suppose shoes A '
           'and B differ by 1,000 on PC1 and by 500 on PC6:</p>' + html_table(std_tbl, ret=True) + ul([
            f"Current: PC1 scores are spread much wider (SD {round(sds[0]):,}) than PC6 scores (SD {round(sds[1]):,}), so "
            f"the PC1 difference takes {100 * raw[0] / raw.sum():.0f}% of the distance and PC6 is almost ignored.",
            f"But 1,000 on PC1 is only {diff[0] / sds[0]:.1f} usual steps, while 500 on PC6 is {diff[1] / sds[1]:.1f} usual "
            "steps: the shoes really differ more on PC6.",
            f"Standardized: each difference is first divided by that PC's SD (like standard scores in exams), so PC6 now "
            f"takes {100 * z[1] / z.sum():.0f}% of the distance.",
            "This matters because tab 2 shows that sandals, shoes and slippers are separated by small PCs (PC3, PC4, PC6), "
            "which the current distance hardly hears."]) + "</div>")

        h5("Where the 5-check weights come from: a t-test for each category")
        st.write("For every category we ran a t-test on each PC: does this category's average PC score differ from the "
                 "average of all other shoes? A bigger |t| means the PC separates that category more clearly. The top 2 PCs "
                 "of each category (the green bars in the tab 2 graph) are the ones the 5-check gives 3 times more weight:")
        a, b = st.columns(2)
        with a:
            html_table(pd.DataFrame({
                "Check": [f"Assume {c}" for c in LEVELS],
                "PCs weighted x3": [f"PC{P.best_t_pcs[c][0]}, PC{P.best_t_pcs[c][1]}" for c in LEVELS],
                "Their |t|": [f"{P.pc_t.loc[P.best_t_pcs[c][0], c]:.1f}, {P.pc_t.loc[P.best_t_pcs[c][1], c]:.1f}"
                              for c in LEVELS]}))
        with b:
            md('<div class="xp-reading"><span class="xp-label">How the t-test is used</span>' + ul([
                "t = (category average - average of the rest) / standard error, using Welch's t-test (the two groups may "
                "have different spreads).",
                "In tab 2 (same scale for every category), only the boots' PC2 is really tall. The best PCs of sandals, "
                "shoes and slippers are 2 to 3 times smaller, so even with 3 times the weight they change the result only a little.",
                "In each check, the shoe is compared again with these 2 PCs counted 3 times; the category that most often "
                "wins its own check is the answer."]) + "</div>")

        h5(f"Leave-one-out accuracy of each idea (K = {P.methods_K}, the best K)")
        view = st.radio("view", ["Overall"] + LEVELS, horizontal=True, label_visibility="collapsed", key="xp_method_view")
        vals = 100 * MA[view]
        now = vals[current_name]
        names_ord = list(MA.index[::-1])                   # current method at the top
        colors = ["#264653" if n == current_name else "#2A9D8F" if vals[n] > now + 0.5
                  else "#E76F51" if vals[n] < now - 0.5 else "#A8B5BF" for n in names_ord]
        fig = go.Figure(go.Bar(x=[vals[n] for n in names_ord], y=names_ord, orientation="h", marker_color=colors,
                               text=[f"{vals[n]:.1f}%" for n in names_ord], textposition="outside",
                               hovertext=[f"{n}<br>{METHOD_GROUPS.get(n, '')}<br>{view} accuracy: {vals[n]:.1f}% "
                                          f"({vals[n] - now:+.1f} vs. now)" for n in names_ord], hoverinfo="text"))
        fig.add_shape(type="line", x0=now, x1=now, y0=0, y1=1, yref="paper", line=dict(color="#264653", dash="dash"))
        fig.update_layout(height=440, xaxis=dict(title=f"{view} accuracy (%)", range=[0, 105]),
                          yaxis=dict(categoryorder="array", categoryarray=names_ord), margin=dict(l=10, t=20, r=20, b=40),
                          plot_bgcolor="#FFFFFF")
        fig.update_xaxes(showgrid=True, gridcolor="#EEEEEE")
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
        xp_reading(ul([
            "Each bar is one idea; the dashed line is the current method. Teal = better than now, coral = worse. Choose a "
            "category above to see its accuracy only.",
            esc(f"{view}: the current method gets {now:.1f}%; the best idea is {vals.idxmax()} with {vals.max():.1f}%.")]))
        with st.expander("Show all numbers"):
            t = pd.DataFrame({"Idea": [METHOD_GROUPS.get(n, "") for n in MA.index], "Method": list(MA.index)})
            for col in MA.columns:
                t[col] = [f"{100 * v:.1f}%" for v in MA[col]]
            html_table(t)
            md('<p class="shoe-caption">Each shoe is classified without itself, like Step 7. The ideas were chosen and '
               'tested on the same 2,000 shoes, so small gains (1-2 percentage points) may not hold on new photos.</p>')
        xp_learned("Using the scores better helps a little: giving the small PCs a voice is the only idea that clearly beats "
                   "the current method. Changing the vote changes almost nothing, and using only 2 PCs per category loses "
                   "too much information. <b>Every idea stops below about 80%, and sandals stay near 60%.</b> The missing "
                   "information (straps, colour, material) is not in the 64 × 64 grayscale photos, so the next step is "
                   "better images (higher resolution, colour) or an image model, not another way of voting.")

# =========================================================================== Upload
with tab_upload, st.container(border=True):
    card_header("Upload your own shoe photo")
    st.write("Upload a photo and the app searches the catalogue for the 5 most similar shoes, exactly like Shoe Search: "
             "the photo is turned into K PC scores (K from the sidebar) and the 5 nearest catalogue shoes vote on the category.")
    a, b = st.columns([5, 7])
    with a:
        up = st.file_uploader("Choose a PNG or JPG image", type=["png", "jpg", "jpeg"])
        flip = st.checkbox("Flip left-right (if your shoe faces the other way)", False)
        md('<p class="shoe-caption"><b>For the best result: </b>one shoe seen from the side, on a white or plain light '
           'background, filling most of the photo. The catalogue photos are like this, so other photos can match poorly.</p>')
    u_vec = None
    if up is not None:
        try:
            u_vec = image_to_vector(up.getvalue(), flip)
        except Exception:
            with b:
                st.error("Could not read this image. Please upload a PNG or JPG file.")
    if u_vec is not None:
        u = P.find_similar(u_vec, K)                       # no shoe to leave out
        with b:
            value_boxes([
                dict(title="Predicted category", value=u["prediction"], bg=COLORS[u["prediction"]], fg="#FFFFFF"),
                dict(title="Nearest distance", value=f"{u['top5']['Distance'].iloc[0]:.1f}",
                     sub=f"ID {u['best_id']} at K = {K}", bg="#FFFFFF", fg="#4A3222")])
            md(f"<p><b>Votes: </b>{vote_html(u['top5']['Category'])[2]}</p>")
        c1, c2 = st.columns(2)
        for col, hdr, vec in [(c1, "What the app sees (64 × 64 grayscale)", u_vec),
                              (c2, "Rebuilt from K PC scores", P.reconstruct(u_vec, K))]:
            with col, st.container(border=True):
                card_header(hdr)
                st.image(shoe_row([dict(vector=vec)], height=2.4, width_per=2.4), width=240)
        st.markdown("#### Top 5 Most Similar Catalogue Shoes")
        st.image(gallery(u["top5"]), width="stretch")
        md('<p class="shoe-caption">Distance = Euclidean distance between the K PC scores of your photo and of each '
           'catalogue shoe (smaller = more similar).</p>')
