"""TAB 3: DATA 2 — Incheon Airport: who fills the seats in the quiet months? (same content as the R Shiny Data 2 tab)"""
import html as _html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import PLOTLY_CONFIG, h5, html_table, md, ul, value_boxes, xp_learned
from core.d2_core import (D2_CARRIER_COLORS, D2_CARRIERS, D2_GROUP_COLORS, D2_REGIONS, D2_SCATTER_GROUPS,
                          D2_SHARE_YEARS, MONTH_ABB, get_d2, intercept, pct, response)

D = get_d2()
k = D.key
NOBAR = {**PLOTLY_CONFIG, "displayModeBar": False}

# magnifier icon from app.R (64 x 64 PNG stored in the code, so no extra file is needed)
D2_Q_ICON = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAIsUlEQVR42uWbfbBVVRnGf/vcc/kQVFQQCRig68clQS+IYqMTRmFhNklDWn7UZFmOVpAfqCk3jNBx0mpGSWtISxv1jyT7MK3UUccZykpKTITQFBBBPhUK4d57jn+cZ819WJ19u/ey9+nOcc/s4fDuvdd617PWej+ed92Enl8F3e0mGwQ0A+OBJmAEcJCe/Rt4A3gZeAF4Edhu3zYAZaBEH78SKRuuIcA5wD3AamCPBtLV3Q68CiwFviigHIikrw7eBz4GuAlYlzLIXcBrwBrgn3rvzZR3twA/Aiak9NUnrqL+PQBYAGyNBrEeuB+4BDgJGFqljSFAC/B54C6B4238B7gNOLyvgRAUORV4LlL6ceA8YGD0zRHAZOA04IPAFGBUlbbPBB4E2qzNtcAnzdYkfWG/fxXYa0r+CTjD3h0FXKrBrJHRi5f6bu39R4CrZDDD9X7g4ej9G02P5P85+O+YUm8D19p7U4H7utjfXd27gd8CH7H2vhBtr/u0/Wq+EsKe/74ps05LGmAYcGe0dMvAKnmEK4BPAacDM7Sk5wBLtI1K0Xe/BI5W28cCf7dnSwVAzTxEGPy10cCOlPwMLWU3XncDH5aR7E4MMVUGb5u1s10GEuBQ4El7tiTSLXeD93Hr/F/AWMkvATqimWupAmCjfh8JHKffjVUs+1gNzlfDDXp2EPBHk8/J2zuE6O4IRW0l4C1gkp7PjWb94uj7cTbYBBgN7BBgJ0ZWvRDN5lnqM7T/Xcnfo9VWkhE+3trJbfbvNUU+J9k5JtsKTLPvhgI3azmXgJkGyC59MzVl9hyI5ig2uEryaWZrltlE5ebrgwK/MMV2anA7bTDIx8cBzZn2/CjbIkk37M5YxQGhrQ9JfrPJLsjDHgREH7WBjpPSboxm2TfnRl7gMVM49t1JD4zvFLnIEvAScKDswVptp1VA/zzig8lm4G6T7Hwb4OIoggvyPcDXUgbb0+XaWMXeLJBsjslm57EKbrUApUmNrxQo64GDNZhxMm7h3Zm2jRoyCsAS4C/qeytwGDAYeF0r4+GsjeFAZW0lhaqxK/y6vfuQyT8tWb8c4hDv/3LJbrdsc1SWIEyz5f9lyX4uQDbL0ifAdFPqzmjZZh2KF4HnpcOfJZ+elzFsVaN7tcQHABslu8feWyqFdojIyMUl2aAWmJ0ZK+MX9PphVgAUgBP0+1VFfi3AcMn+oBkZIbeXAA9oPyY50Vhl67usLfYBAfGCngUCpSMLAEKc/7L+DdFfuyUmJ4rUCCshz8QkgLpSRhCLJ1ZZCn6AdEv2F4DAwqy3KA51vsGyNGSAPFsjxxWw3XQaY6s0MEyH9CDO6BKAQdYhRmm9qaAIYKRWxGablXKOq6BgoTc22G3muQZl1VEwJHsjy95me6xR73VoL9aKoGiLdNpbRe/9trht6qC/ZHvMvxeMHBksA1iSvBY8fv9o4P3N+LVnBcAuGZTDJNti+2yQAFkpAjQ2VHkawsR02hZtz93SO5MtsMksK0pCUOejDagswt3uBkJhsKPMQyVGzmw3UMr7C8Bq/W5SJ39VowVlZ4ktu44aABCIkwmixwCelU6BTV4rkjbJAoAQao4WObmCSmUHJTt5ury0FVAGPmrL/Sltx/GSPZclRXay5faBe/uZ/h/C3iQvKqrK4BMZuzWyBU8bIRsm4+wsc4F+wD/U2ZNVEo9v1oqVtT7Otf5DgvZTOhnk4VkEQX7dZAnRRLMFJXmF4TkmPzEf0M+4iA1ihQ5VUFRSKJ45QzzetsHdVXLye3NMf2NGaKH1O1ey+SabmTUAoaEH6SyBTZTsV9bxRTmCENqcoQCnDPxNtmAYFdq8A1ieR5UoNNhinT9uscEmydqAj5nCScaDn2T0+ttywQA/tkn4RF4FktDgYuvsMpuVNuMBZ6ecGOmNCw7fnxIVRy6ks2gSZI/kWR0Kbu5gkSKhGjNdz88z2qwEXG+K9KR4mVSJKC9m35L61XTWJEK1eCfw3og4Ja9VcIpthS1GRsyWImWr1MxIyS6r3bEHmQL8xtrrsDhkpMiPQIlV4wALefrhi0yx16kcfQlKL4+qQb/XChnejfaHaB8/EB2qesUOXYxTNBoOVT1m8UpidcPcQbjGFNxh0VcjsEgBiQOxWTze9zSTn9XMfYXKQYuHxPCUo0MXd1jWNy0qj4UVMN/0u1+Z4Lw8A7TQ6OWRMrcqMEGZ2S3ReYHu3m9Qoda9vD5fgIR37lIW6PWJVvNIZeAbtQDh7Gi211A5zuKkxVnAD6jU9DdQKaF3mEvbpIzuJ1RKbofY97MsAw0zHooxE80Np93X1AKEZu1F73gFcKVxBm5MRyizPEaxRFw9GqoYf1nU5nIZYa84NWkCwkGtTcBnZJtiz1HM+5Dkl0SYuNI7gSdkF2Ypjx9GpcAyQHF8M5WiaivwuypnDTdqJgfYQIJ7Xaj4I9iik+mkyjfy32cKinmSFChWmFPFG8SgbNH9VnS0xu/VAiU+Mhus+xKLPVbb4AM3eHy0Reblnbk2RL9PkyF8xqrGXd2hrnC7wuqBKWeFAwDLLEa4I9oaxSxA6E1EFaKxmJUdqf06RjHBYGN0Nsu9vWTnftzOdESsU6gLNFE5uDHG0var9U27/duieGSY3psn11vMij3uCohiL43r/wppC3ba7BWb4UXRDBfNJng+cWUNiZx9coK0ULihF6c+iykgfLubIFxRaxDydMVHRUFXGgiTtOXiAxZ1CcLCdyMIR0f5wrdSQJgcgXBZPYFwTATC9SkgnKBYJD7vVDcgrOsFCHPrCYTmCIQFKSBMqXcQ1ndRyHEQPAe5lDq4ilbXcBBaU0A4KQLh9HoD4bVugDDV8pZl1MkVBve+CIT59jyxRGqxJWfUIwgbDITrLFQPafQtdP7xB/UIwrERCK32znEiUkpKzalXECZEjNEzwK9F0MTnDKjnlfBiFWKmxL5/A1mXV4Md9lpEhbFeQaUoE/5gs/AOpDk3buQ2wlYAAAAASUVORK5CYII="
md("""<style>
.d2-title { font-size: 2rem; font-weight: 800; color: #4A3222; line-height: 1.25; margin: 4px 0 8px; }
.d2-subtitle { font-size: 1.05rem; color: #576574; margin-bottom: 4px; }
.d2-question { display: flex; align-items: center; gap: 12px; font-size: 1.3rem; font-weight: 750; color: #1F2D3A;
  background: #FFFFFF; border: 2px solid #1F2D3A; border-radius: 12px; padding: 12px 18px; margin: 4px 0 18px; }
.d2-q-icon { width: 30px; height: 30px; flex-shrink: 0; }
.d2-why { background: #FBF8F4; border-left: 4px solid #7A5C45; border-radius: 8px; padding: 10px 14px; margin: 6px 0 12px; color: #4A3222; }
.d2-why b { color: #7A5C45; }
.d2-insight-headline { font-size: 1.2rem; font-weight: 650; color: #4A3222; margin: 4px 0 14px; }
.xp-learned { margin-bottom: 16px; }   /* keep the box off the card border at the end of a tab */
</style>""")


def question(text):
    md(f'<div class="d2-question"><img src="{D2_Q_ICON}" class="d2-q-icon" alt=""><span>Q. {_html.escape(text)}</span></div>')


def why(inner):
    md(f'<div class="d2-why">{inner}</div>')


def reading(items):
    md('<div class="xp-reading"><span class="xp-label">What this graph shows</span>' + ul(items) + "</div>")


def chart(fig, h, bar=False):
    fig.update_layout(height=h, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                      font=dict(family="Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"))
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG if bar else NOBAR)


S = D.season
g = lambda r: S[S["region"] == r].iloc[0]

# ---- header ------------------------------------------------------------------------------------------
with st.container(border=True):
    md("<h2 class='d2-title'>Passengers drop in the quiet months. Do airlines cut flights, and if not, who fills the seats?</h2>"
       "<p class='d2-subtitle'><b>How the tabs build on each other: </b>① Some regions have clear quiet months every year → "
       "② some airlines keep flying anyway → ③ so who sits in their seats in those months? → ④ we check whether something "
       "else could explain it → ⑤ what airlines can do.</p>")
    with st.expander("About the data"):
        md(ul([
            "<b>Source: </b><a href='https://www.data.go.kr/data/15062056/fileData.do#/tab-layer-file-05' target='_blank'>"
            "인천국제공항공사_항공사별 노선별 운송실적 (Public Data Portal, 2026-07-07)</a>. We downloaded the monthly CSV files "
            "and organized the data from January 2018 to December 2025 into one table (the flight counts in tab 2 also use "
            "January–June 2026).",
            "<b>Cleaning (prepare_data2_routes.R): </b>kept scheduled international passenger flights only (charter and cargo "
            "flights removed), standardized airline names that changed over time, and added arrivals and departures together. "
            "Result: data/incheon_routes_monthly.csv, one row = one airline, one destination airport, one month.",
            "<b>Local passengers: </b>Incheon is where their trip starts or ends (Korean or foreign, paid + free). "
            "<b>Transfer passengers: </b>Incheon is only a stop on the way: they fly in and change to another flight. They also "
            "sit on flights leaving Korea, but they are not local passengers.",
            "<b>Flights </b>are recorded only from January 2025, so tabs 2 and 3 use 2025. Passenger numbers go back to 2018, so "
            "tabs 1 and 4 use several years.",
            "<b>Years left out: </b>2020–2022 (COVID) and 2023 (recovery year) in tab 1; Japan 2019 too, because of the "
            "boycott of Japanese products and travel.",
            "<b>Per day: </b>tab 1 uses passengers per day, so February is not low just because it is short.",
            "<b>Airline types: </b>Korean LCC (Jeju Air, Jin Air, T'way, Air Premia, ...), Korean full-service (Korean Air, "
            "Asiana), Foreign airlines (all others). Tab 2 explains why we split them this way."]))

t1, t2, t3, t4, t5 = st.tabs(["1. Demand moves with the seasons", "2. Do flights follow demand?",
                              "3. Transfer passengers fill the gap", "4. Can we trust it?", "5. Key insights"])

# ========================================================================================= Tab 1
with t1, st.container(border=True):
    question("Which months are busy and which are quiet, and do they come back every year?")
    h5("How much busier or quieter each month is than an average month")
    da = D.demand_avg
    z, rng = [], []
    for r in D2_REGIONS:
        d = da[da["region"] == r].sort_values("month")
        z.append(list(100 * (d["idx"] - 1)))
        rng.append([f"{100 * (lo - 1):+.0f}% to {100 * (hi - 1):+.0f}%" for lo, hi in zip(d["lo"], d["hi"])])
    z = np.array(z)
    lim = np.abs(z).max()
    txt = [["0%" if round(v) == 0 else f"{int(round(v)):+d}%" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(x=MONTH_ABB, y=D2_REGIONS, z=z, zmin=-lim, zmax=lim,
                               colorscale=[[0, "#457B9D"], [0.5, "#FFFFFF"], [1, "#E76F51"]],
                               text=txt, texttemplate="%{text}", customdata=rng,
                               colorbar=dict(title="vs average<br>month", ticksuffix="%"),
                               hovertemplate="%{y}, %{x}: %{text} vs an average month<br>range over the years: %{customdata}<extra></extra>"))
    fig.update_layout(xaxis=dict(title="", categoryorder="array", categoryarray=MONTH_ABB),
                      yaxis=dict(title="", autorange="reversed"), margin=dict(t=10, b=30, l=10, r=10))
    chart(fig, 330)
    reading(["Each cell = passengers per day in that month compared with an average month of the year. <b>Orange = busier</b> "
             "(e.g. +17% = 17% more passengers than usual), <b>blue = quieter</b>, white = average. Average of the normal years "
             "2018, 2019, 2024 and 2025.",
             "<b>Passengers here = local passengers</b>: Incheon is where their trip starts or ends (Korean or foreign). Not "
             "everyone on a flight leaving Incheon is local: passengers who only change planes here (transfer passengers) are "
             "not counted in this tab; they come back in tab 3."])

    h5("Busy and quiet months at a glance")
    html_table(pd.DataFrame({
        "Region": S["region"],
        "Busy months (+10% or more)": ["None: steady all year" if b == "none" else f"{b} (peak {MONTH_ABB[p - 1]} {100 * pp:+.0f}%)"
                                       for b, p, pp in zip(S["busy"], S["peak"], S["peak_pct"])],
        "Quiet months (−10% or less)": ["None: steady all year" if q == "none" else f"{q} (lowest {MONTH_ABB[l - 1]} {100 * lp:+.0f}%)"
                                        for q, l, lp in zip(S["quiet"], S["low"], S["low_pct"])],
        "Busiest ÷ quietest": [f"{v:.2f}×" for v in S["ratio"]]}))
    md('<p class="shoe-caption">Busy = at least 10% more passengers per day than an average month; quiet = at least 10% fewer. '
       'Southeast Asia is the other way round: busy in the Korean winter, quiet in May.</p>')
    jp, ne, am, eu = g("Japan"), g("Northeast Asia"), g("Americas"), g("Europe")
    why("<b>Why Japan and Northeast Asia have no busy or quiet months:</b> people fly there in similar numbers in every season. "
        f"No month is even 10% above or below the average (Japan: between {100 * jp['low_pct']:+.0f}% and {100 * jp['peak_pct']:+.0f}%; "
        f"Northeast Asia: between {100 * ne['low_pct']:+.0f}% and {100 * ne['peak_pct']:+.0f}%), so their year cannot be split "
        "into a busy season and a quiet season. For these routes there is no 'quiet month' problem to solve.")

    h5("How big is the season?")
    big = S["ratio"] >= 1.4
    fig = go.Figure(go.Bar(x=S["ratio"], y=S["region"], orientation="h", showlegend=False,
                           marker_color=np.where(big, "#E76F51", "#C9D3DA"), text=[f"{v:.2f}×" for v in S["ratio"]],
                           textposition="outside", cliponaxis=False, textfont=dict(size=13, color="#264653"),
                           hovertemplate="%{y}: busiest month = %{x:.2f}× the quietest month<extra></extra>"))
    fig.update_layout(xaxis=dict(title="Busiest month ÷ quietest month (passengers per day)", range=[1, 1.55], ticksuffix="×"),
                      yaxis=dict(title="", categoryorder="array", categoryarray=list(S["region"][::-1])),
                      margin=dict(l=10, t=10, b=40), bargap=0.35)
    chart(fig, 300)
    reading(["Passengers per day in the <b>busiest month ÷ the quietest month</b>. 1.43× = the busiest month has 43% more "
             "passengers per day than the quietest one; 1.00× = no season.",
             f"Europe ({eu['ratio']:.2f}×) and the Americas ({am['ratio']:.2f}×) have the biggest season in our data: their gap "
             f"between the busiest and quietest month is almost three times Japan's ({jp['ratio']:.2f}×)."])

    h5("Does the season come back every year?")
    why("<b>Why we check this:</b> airlines can only plan for seasons that repeat. If the quiet months come at the same time "
        "every year, an airline that keeps its full schedule in those months is making a choice, not being surprised.")
    big = S["ratio"] >= 1.25
    fig = go.Figure(go.Bar(x=S["r"], y=S["region"], orientation="h", showlegend=False,
                           marker_color=np.where(big, "#2A9D8F", "#C9D3DA"), text=[f"{v:.2f}" for v in S["r"]],
                           textposition="outside", cliponaxis=False, textfont=dict(size=13, color="#264653"),
                           customdata=S["years"], hovertemplate="%{y}: %{x:.2f} (%{customdata} years compared)<extra></extra>"))
    fig.update_layout(xaxis=dict(title="Same pattern every year? (1.0 = identical)", range=[0, 1.12]),
                      yaxis=dict(title="", categoryorder="array", categoryarray=list(S["region"][::-1])),
                      margin=dict(l=10, t=10, b=40), bargap=0.35)
    chart(fig, 300)
    bg = S[S["ratio"] >= 1.25]
    reading(["We compared the 12-month pattern of every pair of normal years (2018, 2019, 2024, 2025). <b>1.0 = exactly the same "
             "pattern every year</b>, 0 = no relation between years.",
             f"Yes, where there is a season: in the {len(bg)} regions with clear busy and quiet months ({', '.join(bg['region'])}) "
             f"the pattern is almost the same every year ({bg['r'].min():.2f}–{bg['r'].max():.2f}). Japan ({jp['r']:.2f}) and "
             f"Northeast Asia ({ne['r']:.2f}) are lower because they have almost no season to repeat: when every month is close "
             "to average, small one-off changes decide which month comes out a little higher."])
    why("<b>Why we focus on the Americas next:</b> the question 'what happens to the planes in the quiet months?' only matters "
        f"where there are clear quiet months. The Americas have a big season ({am['ratio']:.2f}×) that comes back every year "
        f"({am['r']:.2f}), with January–March down to {100 * am['low_pct']:+.0f}%, and Korean full-service airlines fly "
        f"{100 * D.AM_FSC_FLIGHT_SHARE:.0f}% of the flights there.")
    xp_learned("<b>The Americas and Europe have the biggest season in our data (busiest month about 1.4× the quietest), and it "
               "comes back every year;</b> Japan and Northeast Asia have similar demand in every season, with no real busy or "
               "quiet month. So the question 'what happens to the planes in the quiet months?' matters most on the Americas "
               "routes, and the next tabs focus there.")

# ========================================================================================= Tab 2
with t2, st.container(border=True):
    question("When passengers go up and down, do airlines add and cut flights?")
    why("<b>What we can and cannot see:</b> we count <b>flights</b>, not seats. An airline could also keep its flights and "
        "switch to a smaller plane in the quiet months, and that would not show here. So 'does not follow demand' below means "
        "'does not change the number of flights'. We also only see that passengers and flights move together (or not), not "
        "which one causes the other.")
    h5("First: why we split airlines into three types")
    st.write("Tab 1 looked at whole regions. But airlines work in different ways, so they may react to the quiet months "
             "differently. The clearest difference in our data is how many of their passengers only change planes at Incheon:")
    tt = D.transfer_type
    fig = go.Figure()
    for c in D2_CARRIERS:
        dc = tt[tt["carrier"] == c]
        fig.add_trace(go.Bar(x=dc["region"], y=100 * dc["share"], name=c, marker_color=D2_CARRIER_COLORS[c],
                             text=[f"{100 * v:.0f}%" for v in dc["share"]], textposition="outside", cliponaxis=False,
                             hovertemplate=c + "<br>%{x}: %{y:.0f}% of passengers transfer<extra></extra>"))
    fig.update_layout(barmode="group", xaxis=dict(title="", categoryorder="array", categoryarray=D2_REGIONS),
                      yaxis=dict(title="Passengers who transfer at Incheon (%)", range=[0, 100 * tt["share"].max() * 1.2]),
                      legend=dict(orientation="h", y=-0.15), margin=dict(t=20, l=10, r=10))
    chart(fig, 330)
    ta = D.transfer_all.set_index("carrier")["share"]
    amt = tt[tt["region"] == "Americas"]
    reading(["Share of passengers who change planes at Incheon, 2025 (groups with 2,000+ flights).",
             f"All routes in 2025: {100 * ta['Korean full-service']:.0f}% of passengers transfer on Korean full-service airlines, "
             f"{100 * ta['Foreign airlines']:.0f}% on foreign airlines and only {100 * ta['Korean LCC']:.0f}% on Korean LCCs. On "
             "the Americas routes: " + ", ".join(f"{c} {100 * s:.0f}%" for c, s in zip(amt["carrier"], amt["share"])) + ".",
             "So from here on we compare Korean LCCs, Korean full-service airlines and foreign airlines separately. Keep the "
             "transfer share in mind: it becomes the key in tab 3."])

    h5("LCCs change flights with demand; full-service flights to the Americas stay flat (2025)")
    groups = st.pills("Groups", D2_SCATTER_GROUPS, selection_mode="multi",
                      default=["Korean LCC (all regions)", "Korean full-service, Americas"], key="d2_scatter_groups",
                      label_visibility="collapsed")
    if not groups:
        st.info("Select at least one group.")
    else:
        xr = [0.4, 2.5]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=xr, y=xr, mode="lines", name="Follows fully (1.0)", line=dict(color="#7F7F7F", dash="dash"),
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xr, y=[1, 1], mode="lines", name="No change (0)", line=dict(color="#B3B3B3", dash="dot"),
                                 hoverinfo="skip"))
        for grp in [x for x in D2_SCATTER_GROUPS if x in groups]:
            df = D.scatter_group(grp)
            b, a = response(df), intercept(df)
            xs = np.exp(np.linspace(np.log(df["pax_idx"].min()), np.log(df["pax_idx"].max()), 30))
            col = D2_GROUP_COLORS[grp]
            many = len(df) > 500
            fig.add_trace(go.Scatter(
                x=df["pax_idx"], y=df["fl_idx"], mode="markers", name=grp, legendgroup=grp,
                marker=dict(color=col, size=5 if many else 8, opacity=0.25 if many else 0.85),
                text=[f"{al} → {ap}, {MONTH_ABB[m - 1]} {y}<br>passengers {p:.2f}, flights {f:.2f}"
                      for al, ap, m, y, p, f in zip(df["airline"], df["airport"], df["month"], df["year"], df["pax_idx"], df["fl_idx"])],
                hoverinfo="text"))
            fig.add_trace(go.Scatter(x=xs, y=np.exp(a) * xs ** b, mode="lines", name=f"{grp}: {b:.2f}", legendgroup=grp,
                                     line=dict(color=col, width=4), hoverinfo="skip"))
        log_axis = lambda t: dict(title=t, type="log", range=list(np.log10(xr)), tickvals=[0.5, 0.75, 1, 1.5, 2],
                                  ticktext=["0.5", "0.75", "1", "1.5", "2"])
        fig.update_layout(xaxis=log_axis("Passengers (1 = the route's average month)"),
                          yaxis=log_axis("Flights (1 = the route's average month)"),
                          legend=dict(orientation="h", y=-0.2, yanchor="top"), margin=dict(t=20, l=10, r=10, b=40))
        fig.update_xaxes(showgrid=True, gridcolor="#EEEEEE"); fig.update_yaxes(showgrid=True, gridcolor="#EEEEEE")
        chart(fig, 460, bar=True)
    reading(["One dot = one route in one month of 2025. Right = more passengers than the route's average month; up = more flights.",
             "<b>Diagonal: </b>flights follow passengers fully (response 1.0). <b>Flat line: </b>the same flights every month "
             "(response 0). The colored line is fitted to the dots; its slope is the supply response.",
             f"Korean LCCs: when passengers rise 10%, flights rise about {10 * k['resp_lcc']:.0f}% (response {k['resp_lcc']:.2f}), "
             f"so the dots follow the diagonal. Korean full-service to the Americas: flights rise only about "
             f"{10 * k['resp_fsc_am']:.0f}% ({k['resp_fsc_am']:.2f}), so the dots lie almost flat."])
    with st.expander("Is it the airline type or the region? Same region, different airline types"):
        st.write("LCCs fly mostly short routes in Asia and full-service airlines many long routes, so we compare them inside the "
                 f"same region. The gap stays (for example Japan {D.resp_of('Japan', 'Korean LCC'):.2f} vs "
                 f"{D.resp_of('Japan', 'Korean full-service'):.2f}), so it is not only a matter of region. – = fewer than 100 "
                 "route-months.")
        html_table(D.region_table)
    xp_learned("<b>Korean LCCs change their number of flights with the seasons; Korean full-service airlines to the Americas "
               "hardly do.</b> But their local passengers still fall by about 20% in the quiet months (February 2025: −22%, "
               "flights only −8%). Same flights, fewer passengers: shouldn't each flight carry far fewer passengers in "
               "January–March? Tab 3 checks.")

# ========================================================================================= Tab 3
with t3, st.container(border=True):
    question("Americas routes: same flights, fewer local passengers in the quiet months. Are the planes emptier, and if not, "
             "who fills the seats?")
    why("<b>Why the Americas and January–March:</b> tab 1 showed that the Americas have the clearest quiet season, and it is "
        "always <b>January–March</b> (13–19% fewer local passengers than an average month). So this tab looks at the Americas "
        "only and compares the three airline types there.")
    h5("Every year, January–March on the Americas routes: how big is the drop without and with transfer passengers?")
    order = ["Korean full-service", "Foreign airlines", "Korean LCC"]
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.03)
    for i, c in enumerate(order):
        d = D.total_year("Americas", c)
        first = i == 0
        yrs = [str(y) for y in d["year"]]
        fig.add_trace(go.Bar(x=yrs, y=100 * d["q_l"], name="Local passengers only", legendgroup="l", showlegend=first,
                             marker_color="#E76F51", text=[f"{100 * v:+.0f}%" for v in d["q_l"]], textposition="outside",
                             cliponaxis=False, textfont=dict(size=10),
                             hovertemplate=c + ", %{x}: local only %{y:+.0f}%<extra></extra>"), 1, i + 1)
        fig.add_trace(go.Bar(x=yrs, y=100 * d["q_a"], name="Local + transfer passengers", legendgroup="a", showlegend=first,
                             marker_color="#2A9D8F", text=[f"{100 * v:+.0f}%" for v in d["q_a"]], textposition="outside",
                             cliponaxis=False, textfont=dict(size=10),
                             hovertemplate=c + ", %{x}: local + transfer %{y:+.0f}%<extra></extra>"), 1, i + 1)
        fig.update_xaxes(title=dict(text=f"<b>{c}</b>", font=dict(size=13)), type="category", categoryorder="array",
                         categoryarray=[str(y) for y in D2_SHARE_YEARS], range=[-0.5, len(D2_SHARE_YEARS) - 0.5], row=1, col=i + 1)
        if c == "Korean LCC":
            fig.add_annotation(x=0.5, y=-18, xref=f"x{i + 1}", yref="y", showarrow=False, font=dict(size=11, color="#576574"),
                               text="No Korean LCC flights<br>to the Americas yet<br>(first: Air Premia, Oct 2022)")
    fig.update_yaxes(range=[-48, 3], ticksuffix="%", zeroline=True, zerolinecolor="#576574", showgrid=True, gridcolor="#EEEEEE")
    fig.update_yaxes(title="Jan–Mar vs average month (%)", row=1, col=1)
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.22), bargap=0.25, margin=dict(t=10, l=10, r=10))
    chart(fig, 380)
    f_, o_, l_ = (D.total_year("Americas", c) for c in ["Korean full-service", "Foreign airlines", "Korean LCC"])
    reading(["Passengers per day in January–March compared with that year's average month. <b>Coral</b> = local passengers only; "
             "<b>teal</b> = local + transfer passengers. No flight counts are needed for this, so we can use every year we have "
             "(2018, 2019, 2023, 2024, 2025; Korean LCCs only fly to the Americas from 2023). If transfer passengers fill the "
             "gap, the teal bar is much shorter than the coral one.",
             f"Korean full-service airlines: in all {len(f_)} years transfer passengers make the January–March drop much smaller "
             f"(on average {100 * f_['q_l'].mean():+.0f}% → {100 * f_['q_a'].mean():+.0f}%). Foreign airlines: smaller too "
             f"({100 * o_['q_l'].mean():+.0f}% → {100 * o_['q_a'].mean():+.0f}%). Korean LCCs (mostly Air Premia): no change "
             f"({100 * l_['q_l'].mean():+.0f}% → {100 * l_['q_a'].mean():+.0f}%), because almost none of their passengers transfer.",
             "Korean LCCs first flew to the Americas in October 2022 (Air Premia), so their panel starts in 2023. 2023 was the "
             "route's first full year and its passengers were still growing (about 11,000 local passengers in January, 25,000 in "
             "July), so part of that year's −41% is growth, not only the season."])

    h5("Why only the Americas? The same comparison for every region (average of 2018, 2019, 2023, 2024, 2025)")
    df = D.total_all.sort_values("removed", kind="stable")
    fig = go.Figure(go.Bar(
        x=100 * np.maximum(df["removed"], 0), y=df["label"], orientation="h",
        marker_color=[D2_CARRIER_COLORS[c] for c in df["carrier"]],
        text=[f"{100 * max(v, 0):.0f}%" for v in df["removed"]], textposition="outside", cliponaxis=False,
        textfont=dict(color="#264653"),
        customdata=np.stack([100 * df["sd_l"], 100 * df["sd_a"], df["years"]], axis=1),
        hovertemplate="%{y}<br>swing, local only: %{customdata[0]:.1f}%<br>with transfers: %{customdata[1]:.1f}%"
                      "<br>removed: %{x:.0f}% (%{customdata[2]} years)<extra></extra>"))
    for i, c in enumerate(D2_CARRIERS):
        fig.add_annotation(x=1, xref="paper", y=0.02 + 0.06 * i, yref="paper", xanchor="right", showarrow=False,
                           text=f"<span style='color:{D2_CARRIER_COLORS[c]}'>■</span> {c}")
    fig.update_layout(xaxis=dict(title="Share of the month-to-month swing removed by transfer passengers (%)",
                                 range=[0, 100 * df["removed"].max() * 1.25]),
                      yaxis=dict(title="", categoryorder="array", categoryarray=list(df["label"]), tickfont=dict(size=11)),
                      margin=dict(l=10, t=10, b=40), bargap=0.3, showlegend=False)
    chart(fig, 520)
    d = D.total_all
    gr = lambda r, c: float(d.loc[(d["region"] == r) & (d["carrier"] == c), "removed"].iloc[0])
    rest = d[d["region"] != "Americas"]
    reading(["For each region and airline type: how much smaller the month-to-month swing in passengers per day becomes when "
             "transfer passengers are added (5-year average, no flight counts needed). 40% = transfers remove 40% of the swing; "
             "0% = no help. Groups with fewer than 3 years or 300,000 passengers a year are left out.",
             f"Only the Americas have a real buffer: transfer passengers remove {100 * gr('Americas', 'Korean full-service'):.0f}% "
             f"of the swing for Korean full-service airlines and {100 * gr('Americas', 'Foreign airlines'):.0f}% for foreign "
             f"airlines. Everywhere else it is at most {100 * rest['removed'].max():.0f}% "
             f"({rest['label'].iloc[int(rest['removed'].to_numpy().argmax())]}), because far fewer passengers transfer there "
             f"(tab 2). Korean LCCs to the Americas: {100 * max(0, gr('Americas', 'Korean LCC')):.0f}%."])
    xp_learned("<div style='font-size: 1.2rem; font-weight: 800; margin-bottom: 6px;'>Korean full-service airlines to the "
               "Americas can keep the same flights all year because of the transfer buffer.</div>In the quiet months they lose "
               "local passengers, but transfer passengers rise at the same time. In every year from 2018 to 2025, adding "
               "transfer passengers made the January–March drop much smaller (on average −16% → −7%). Outside the Americas "
               "this buffer is small. Korean LCCs flying long-haul (mostly Air Premia) have few transfer passengers and no such "
               "buffer.")

# ========================================================================================= Tab 4
with t4, st.container(border=True):
    question("Could something else explain the results?")
    h5("Check (tab 2): the supply response computed three ways (2025)")
    ch = D.checks
    checks = list(dict.fromkeys(ch["check"]))
    short = ["Main result<br>(route by route)", "Without holiday<br>months", "All routes<br>added up"]
    fig = go.Figure()
    for grp in D2_SCATTER_GROUPS:
        d = ch[ch["group"] == grp].set_index("check").loc[checks]
        fig.add_trace(go.Scatter(
            x=short, y=d["slope"], mode="lines+markers+text", name=grp,
            line=dict(color=D2_GROUP_COLORS[grp], width=3, dash="dash" if grp == "Korean full-service, Americas" else "solid"),
            marker=dict(color=D2_GROUP_COLORS[grp], size=11), text=[f"{v:.2f}" for v in d["slope"]],
            textposition="top center" if grp in ("Korean LCC (all regions)", "Foreign airlines (all regions)") else "bottom center",
            textfont=dict(color=D2_GROUP_COLORS[grp]), hovertemplate=grp + "<br>%{x}: %{y:.2f}<extra></extra>"))
    fig.update_layout(xaxis=dict(title="", categoryorder="array", categoryarray=short),
                      yaxis=dict(title="Supply response", range=[0, 1.15], showgrid=True, gridcolor="#EEEEEE"),
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=20, l=10, r=10))
    chart(fig, 380)
    v = lambda grp, i: float(ch[(ch["group"] == grp) & (ch["check"] == checks[i - 1])]["slope"].iloc[0])
    reading(["One line per group; each dot is the supply response computed in a different way. Lines that keep their order = "
             "the result does not depend on the method.",
             "<b>Without holidays: </b>Lunar New Year (Jan/Feb) and Chuseok 2025 (Oct) left out. <b>All routes added up: </b>"
             "months in which a route paused (0 flights) also count.",
             f"Korean LCCs stay on top and full-service flights to the Americas at the bottom in all three ways. Adding up all "
             f"routes even widens the gap (LCC {v('Korean LCC (all regions)', 3):.2f}, full-service to the Americas "
             f"{v('Korean full-service, Americas', 3):.2f}), because LCCs also pause whole routes in quiet months."])
    h5("What we could not fix")
    md(ul(["We count flights, not seats: airlines could adjust with smaller planes, which we cannot see.",
           "Flights are recorded only from January 2025, so the supply results in tab 2 rest on one year (2025).",
           f"Korean LCCs to the Americas are mostly one airline (Air Premia, {100 * D.YP_SHARE:.0f}% of route-months), so 'LCCs "
           "have no buffer' rests on very few routes.",
           "We do not know where transfer passengers come from, so we cannot say why their demand peaks in the quiet months.",
           "The data has no nationality, so we only speak of local passengers (start or end their trip at Incheon), not of who they are.",
           "These are patterns, not proof of cause: transfer demand may also have its own seasons."]))

# ========================================================================================= Tab 5
with t5, st.container(border=True):
    md('<style>div[data-testid="stVerticalBlockBorderWrapper"]:has(.d2-insight-headline) '
       '{ border: 2px solid #C9A27E !important; background: #FBF6EF; }</style>')
    question("So what? What should airlines do with this?")
    md("<p class='d2-insight-headline'>Korean full-service airlines keep almost the same number of flights to the Americas all "
       "year, and their total passengers drop much less than local passengers in January–March, every year from 2018 to 2025: "
       "transfer passengers rise when local passengers fall. Long-haul LCCs have no such buffer.</p>")
    value_boxes([
        dict(title="Flights barely follow demand", value=f"+{10 * k['resp_fsc_am']:.0f}%",
             sub=f"more flights when passengers rise 10%, Korean full-service to the Americas (Korean LCCs: +{10 * k['resp_lcc']:.0f}%)",
             bg="#FFFFFF", fg="#4A3222"),
        dict(title="Transfers shrink the swings", value=f"{100 * k['tot_sd_l']:.0f}% → {100 * k['tot_sd_a']:.0f}%",
             sub=f"month-to-month swing in passengers, without → with transfer passengers (Korean full-service, Americas, "
                 f"{k['tot_years']}-year average)", bg="#FFFFFF", fg="#8B5E3C"),
        dict(title="Quiet months run on transfers", value=f"{pct(k['off_mean'])} vs {pct(k['peak_mean'])}",
             sub="transfer share: January–March vs September–October (5-year averages)", bg="#FFFFFF", fg="#E76F51")])
    h5("How we got here")
    md("<ol><li>Tab 1: the Americas have a big season that comes back every year, so airlines know their quiet months.</li>"
       "<li>Tab 2: Korean LCCs cut flights in the quiet months; Korean full-service airlines to the Americas keep almost the "
       "same schedule.</li><li>Tab 3: they can do this because of the transfer buffer: in every year from 2018 to 2025, when "
       "local passengers fall in January–March, transfer passengers make the drop much smaller.</li>"
       "<li>Tab 4: the flight result holds when measured three ways.</li></ol>")
    h5("What airlines can do")
    md('<ul class="xp-findings"><li><b>Long-haul LCCs: </b>with no transfer passengers to fill the gap, cut flights in '
       'January–March or find transfer partners. A new long-haul route should not start in the quiet season.</li>'
       '<li><b>Full-service airlines: </b>sell transfer fares to fill January–March, and keep seats for local passengers in '
       'the busy months (September–October)</li></ul>')
