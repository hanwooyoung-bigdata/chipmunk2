"""
Data 2 (Incheon Airport routes): the Python (pandas) version of section 2B of app.R.
One row of data/incheon_routes_monthly.csv = one airline x one destination airport x one month.
  passengers = start or end the trip at Incheon, transfer = change planes at Incheon,
  flights = number of flights (recorded from January 2025 only)
"""
import numpy as np
import pandas as pd
import streamlit as st

from common import DATA_DIR

D2_CARRIERS = ["Korean LCC", "Korean full-service", "Foreign airlines"]
D2_CARRIER_COLORS = {"Korean LCC": "#E76F51", "Korean full-service": "#264653", "Foreign airlines": "#A8B5BF"}
D2_REGIONS = ["Americas", "Europe", "China", "Japan", "Southeast Asia", "Northeast Asia"]
D2_NORMAL_YEARS = [2018, 2019, 2024, 2025]
D2_SHARE_YEARS = [2018, 2019, 2023, 2024, 2025]
D2_SCATTER_GROUPS = ["Korean LCC (all regions)", "Korean full-service (all regions)",
                     "Foreign airlines (all regions)", "Korean full-service, Americas"]
D2_GROUP_COLORS = {"Korean LCC (all regions)": "#E76F51", "Korean full-service (all regions)": "#264653",
                   "Foreign airlines (all regions)": "#A8B5BF", "Korean full-service, Americas": "#457B9D"}
MONTH_ABB = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def pct(x, digits=0):
    return f"{100 * x:.{digits}f}%"


def days_in(y, m):
    y, m = np.asarray(y), np.asarray(m)
    base = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])[m - 1]
    return base + ((m == 2) & (y % 4 == 0))


def response(df):
    """Supply response = slope of log(flights index) on log(passengers index). 1 = follows fully, 0 = no change."""
    return float(np.polyfit(np.log(df["pax_idx"]), np.log(df["fl_idx"]), 1)[0])


def intercept(df):
    return float(np.polyfit(np.log(df["pax_idx"]), np.log(df["fl_idx"]), 1)[1])


def sd(x):
    return float(np.std(np.asarray(x, float), ddof=1))


def month_ranges(m):
    """Runs of months, wrapping December -> January (R: d2_month_ranges)."""
    m = sorted(set(int(v) for v in m))
    if not m:
        return "none"
    if len(m) == 12:
        return "all year"
    in_set = [k in m for k in range(1, 13)]
    out = []
    for st_ in range(1, 13):
        if in_set[st_ - 1] and not in_set[(st_ - 2) % 12]:
            en = st_
            while in_set[en % 12] and en % 12 + 1 != st_:
                en = en % 12 + 1
            out.append(MONTH_ABB[st_ - 1] if en == st_ else f"{MONTH_ABB[st_ - 1]}–{MONTH_ABB[en - 1]}")
    return ", ".join(out)


class D2:
    def __init__(self):
        r = pd.read_csv(DATA_DIR / "incheon_routes_monthly.csv", encoding="utf-8")
        r["carrier"] = np.where(r["airline_group"].isin(D2_CARRIERS[:2]), r["airline_group"], "Foreign airlines")
        self.routes = routes = r

        # ---- tab 1: demand by month in normal years (passengers per day; idx 1 = that year's average month)
        d = routes[routes["year"].isin(D2_NORMAL_YEARS) & routes["region"].isin(D2_REGIONS)
                   & ~((routes["region"] == "Japan") & (routes["year"] == 2019))]
        d = d.groupby(["region", "year", "month"], as_index=False)["passengers"].sum().rename(columns={"passengers": "p"})
        d["p"] = d["p"] / days_in(d["year"], d["month"])
        d["idx"] = d["p"] / d.groupby(["region", "year"])["p"].transform("mean")
        self.demand = d
        self.demand_avg = d.groupby(["region", "month"], as_index=False).agg(idx=("idx", "mean"), lo=("idx", "min"),
                                                                              hi=("idx", "max"))
        rep = []
        for reg in D2_REGIONS:
            w = d[d["region"] == reg].pivot(index="month", columns="year", values="idx").sort_index()
            cm = np.corrcoef(w.to_numpy().T)
            a = self.demand_avg[self.demand_avg["region"] == reg].sort_values("month")
            rep.append(dict(region=reg, r=cm[np.triu_indices_from(cm, 1)].mean(), years=w.shape[1], swing=sd(a["idx"]),
                            peak=int(a["month"].iloc[a["idx"].argmax()]), peak_pct=a["idx"].max() - 1,
                            low=int(a["month"].iloc[a["idx"].argmin()]), low_pct=a["idx"].min() - 1))
        self.repeat = pd.DataFrame(rep).sort_values("r", ascending=False, kind="stable").reset_index(drop=True)

        rows = []
        for reg, a in self.demand_avg.groupby("region", sort=True):
            a = a.sort_values("month")
            rows.append(dict(region=reg, ratio=a["idx"].max() / a["idx"].min(),
                             busy=month_ranges(a.loc[a["idx"] >= 1.10, "month"]),
                             quiet=month_ranges(a.loc[a["idx"] <= 0.90, "month"]),
                             peak=int(a["month"].iloc[a["idx"].argmax()]), peak_pct=a["idx"].max() - 1,
                             low=int(a["month"].iloc[a["idx"].argmin()]), low_pct=a["idx"].min() - 1))
        self.season = (pd.DataFrame(rows).merge(self.repeat[["region", "r", "years"]], on="region", how="left")
                       .sort_values("ratio", ascending=False, kind="stable").reset_index(drop=True))

        # ---- tab 2: does supply follow demand? (2025, regular routes)
        f = routes[(routes["year"] >= 2025) & (routes["flights"] > 0) & (routes["passengers"] > 0)]
        reg_routes = f.groupby(["airline", "airport"]).size().reset_index(name="n")
        reg_routes = reg_routes[reg_routes["n"] >= 12][["airline", "airport"]]
        rm = routes[(routes["year"] == 2025) & (routes["flights"] > 0) & (routes["passengers"] > 0)]
        rm = rm.merge(reg_routes, on=["airline", "airport"], how="inner")
        g = rm.groupby(["airline", "airport"])
        rm["pax_idx"] = rm["passengers"] / g["passengers"].transform("mean")
        rm["fl_idx"] = rm["flights"] / g["flights"].transform("mean")
        rm["transfer_share"] = g["transfer"].transform("sum") / (g["passengers"].transform("sum") + g["transfer"].transform("sum"))
        self.rm25 = rm

        resp = [dict(carrier=c, n=len(sub), slope=response(sub), region="All regions")
                for c, sub in rm.groupby("carrier", sort=True)]
        for (reg, c), sub in rm[rm["region"].isin(D2_REGIONS)].groupby(["region", "carrier"], sort=True):
            if len(sub) >= 100:
                resp.append(dict(carrier=c, n=len(sub), slope=response(sub), region=reg))
        self.response = pd.DataFrame(resp)

        self.region_table = pd.DataFrame({"Region": ["Japan", "Southeast Asia", "China", "Northeast Asia", "Europe", "Americas"]})
        for c in D2_CARRIERS:
            self.region_table[c] = [("–" if v is None else f"{v:.2f}") for v in
                                    (self.resp_of(r_, c) for r_ in self.region_table["Region"])]

        # ---- tab 3: transfer share by airline type
        t25 = routes[(routes["year"] == 2025) & routes["region"].isin(D2_REGIONS)]
        tt = t25.groupby(["region", "carrier"], as_index=False).agg(t=("transfer", "sum"), p=("passengers", "sum"),
                                                                     flights=("flights", "sum"))
        tt["share"] = tt["t"] / (tt["p"] + tt["t"])
        self.transfer_type = tt[tt["flights"] >= 2000].reset_index(drop=True)
        ta = routes[routes["year"] == 2025].groupby("carrier", as_index=False).agg(t=("transfer", "sum"), p=("passengers", "sum"))
        ta["share"] = ta["t"] / (ta["p"] + ta["t"])
        self.transfer_all = ta
        am25 = routes[(routes["year"] == 2025) & (routes["region"] == "Americas")]
        self.AM_FSC_FLIGHT_SHARE = am25.loc[am25["carrier"] == "Korean full-service", "flights"].sum() / am25["flights"].sum()

        # ---- tab 3: buffer stats per region and airline type (2025)
        bs = []
        for reg in D2_REGIONS:
            for c in D2_CARRIERS:
                m = self.monthly(reg, c, [2025])
                if len(m) < 12 or m["flights"].sum() < 2000:
                    continue
                od = m["passengers"] / m["flights"]
                al = (m["passengers"] + m["transfer"]) / m["flights"]
                bs.append(dict(region=reg, carrier=c, sd_od=sd(od / od.mean()), sd_all=sd(al / al.mean()),
                               corr=np.corrcoef(m["passengers"], m["transfer"])[0, 1], flights=m["flights"].sum()))
        self.buffer_summary = pd.DataFrame(bs)

        # ---- tab 4: checks
        rows = []
        for grp in D2_SCATTER_GROUPS:
            sub = self.scatter_group(grp)
            if grp == "Korean full-service, Americas":
                agg = self.monthly("Americas", "Korean full-service", [2025])
            else:
                agg = (routes[(routes["year"] == 2025) & (routes["carrier"] == sub["carrier"].iloc[0])]
                       .groupby("month", as_index=False)[["passengers", "flights"]].sum())
            agg = agg.assign(pax_idx=agg["passengers"] / agg["passengers"].mean(), fl_idx=agg["flights"] / agg["flights"].mean())
            for chk, s in [("Main result (route by route)", response(sub)),
                           ("Without Jan, Feb, Oct (holidays)", response(sub[~sub["month"].isin([1, 2, 10])])),
                           ("All routes added up (paused months count)", response(agg))]:
                rows.append(dict(group=grp, check=chk, slope=s))
        self.checks = pd.DataFrame(rows)

        lcc_am = rm[(rm["region"] == "Americas") & (rm["carrier"] == "Korean LCC")]
        self.YP_SHARE = (lcc_am["airline_code"] == "YP").mean()

        # ---- tab 3 main: total demand steadier with transfers? (per day, every year)
        self.tot_am = self.total_year("Americas", "Korean full-service")
        tall = []
        for reg in D2_REGIONS:
            for c in D2_CARRIERS:
                dd = self.total_year(reg, c)
                sel = routes[(routes["region"] == reg) & (routes["carrier"] == c) & routes["year"].isin(dd["year"])]
                pax = (sel["passengers"] + sel["transfer"]).sum() / max(len(dd), 1)
                if len(dd) < 3 or pax < 300000:
                    continue
                tall.append(dict(region=reg, carrier=c, years=len(dd), sd_l=dd["sd_l"].mean(), sd_a=dd["sd_a"].mean()))
        ta_ = pd.DataFrame(tall)
        ta_["removed"] = 1 - ta_["sd_a"] / ta_["sd_l"]
        ta_["label"] = ta_["region"] + " · " + ta_["carrier"]
        self.total_all = ta_

        # ---- key numbers used in the text
        b = self.buf_of("Americas", "Korean full-service")
        s = self.monthly("Americas", "Korean full-service", D2_SHARE_YEARS)
        sh = lambda yy, mm: float(s.loc[(s["year"] == yy) & (s["month"] == mm), "share"].iloc[0])
        self.key = dict(
            resp_lcc=self.resp_of("All regions", "Korean LCC"), resp_fsc_am=self.resp_of("Americas", "Korean full-service"),
            sd_od=b["sd_od"], sd_all=b["sd_all"], corr=b["corr"],
            tot_sd_l=self.tot_am["sd_l"].mean(), tot_sd_a=self.tot_am["sd_a"].mean(), tot_years=len(self.tot_am),
            off_mean=s.loc[s["month"].isin([1, 2, 3]), "share"].mean(), peak_mean=s.loc[s["month"].isin([9, 10]), "share"].mean(),
            oct25=sh(2025, 10), sep25=sh(2025, 9), sep24=sh(2024, 9), oct24=sh(2024, 10))

    # ---- helpers ----
    def resp_of(self, region, carrier):
        v = self.response[(self.response["region"] == region) & (self.response["carrier"] == carrier)]["slope"]
        return float(v.iloc[0]) if len(v) else None

    def scatter_group(self, g):
        rm = self.rm25
        return {"Korean LCC (all regions)": rm[rm["carrier"] == "Korean LCC"],
                "Korean full-service (all regions)": rm[rm["carrier"] == "Korean full-service"],
                "Foreign airlines (all regions)": rm[rm["carrier"] == "Foreign airlines"],
                "Korean full-service, Americas": rm[(rm["carrier"] == "Korean full-service") & (rm["region"] == "Americas")]}[g]

    def monthly(self, region, carrier, years):
        r = self.routes
        m = (r[(r["region"] == region) & (r["carrier"] == carrier) & r["year"].isin(years)]
             .groupby(["year", "month"], as_index=False)
             .agg(passengers=("passengers", "sum"), transfer=("transfer", "sum"),
                  flights=("flights", lambda x: x.sum(min_count=len(x)))))
        m["share"] = m["transfer"] / (m["passengers"] + m["transfer"])
        return m

    def buf_of(self, region, carrier):
        b = self.buffer_summary
        return b[(b["region"] == region) & (b["carrier"] == carrier)].iloc[0]

    def total_year(self, region, carrier):
        r = self.routes
        m = (r[(r["region"] == region) & (r["carrier"] == carrier) & r["year"].isin(D2_SHARE_YEARS)]
             .groupby(["year", "month"], as_index=False).agg(l=("passengers", "sum"), t=("transfer", "sum")))
        days = days_in(m["year"], m["month"])
        m["l"] = m["l"] / days
        m["a"] = m["l"] + m["t"] / days
        out = []
        for y, g in m.groupby("year", sort=True):
            if len(g) != 12 or g["l"].sum() <= 0:
                continue
            li, ai = g["l"] / g["l"].mean(), g["a"] / g["a"].mean()
            q = g["month"].isin([1, 2, 3])
            out.append(dict(year=int(y), sd_l=sd(li), sd_a=sd(ai), q_l=li[q].mean() - 1, q_a=ai[q].mean() - 1))
        return pd.DataFrame(out, columns=["year", "sd_l", "sd_a", "q_l", "q_a"])


@st.cache_resource(show_spinner="Loading Data 2 ...")
def get_d2():
    return D2()
