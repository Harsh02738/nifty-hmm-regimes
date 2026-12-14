"""Build report/research_note.pdf from results/*.csv (numbers in tables come straight from files)."""
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
R, FIG = ROOT / "results", ROOT / "results" / "figures"
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.3, leading=12.4, alignment=TA_JUSTIFY, spaceAfter=5)
h1 = ParagraphStyle("h1", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4)
small = ParagraphStyle("s", parent=body, fontSize=8, leading=10, textColor=colors.HexColor("#444444"))
title = ParagraphStyle("t", parent=ss["Title"], fontSize=16, leading=19, spaceAfter=2)
sub = ParagraphStyle("sub", parent=body, alignment=1, fontSize=9, textColor=colors.HexColor("#555555"))


def tbl(df, col_w=None, font=7.6, bold_rows=()):
    data = [list(df.columns)] + df.astype(str).values.tolist()
    t = Table(data, colWidths=col_w, repeatRows=1)
    st = [("FONTSIZE", (0, 0), (-1, -1), font), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
          ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
          ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#b5b5b5")),
          ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("TOPPADDING", (0, 0), (-1, -1), 2),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    for r in bold_rows:
        st.append(("FONTNAME", (0, r + 1), (-1, r + 1), "Helvetica-Bold"))
    t.setStyle(TableStyle(st))
    return t


def f(x, n=3):
    return f"{x:.{n}f}"


L = pd.read_csv(R / "v3_losses.csv")
q = L[(L.proxy == "gk") & (L.period == "full 2013-26")].pivot(index="model", columns="h", values="QLIKE")
order = ["Naive", "EWMA", "VIX raw", "VIX cal", "HAR", "GARCH-t", "GJR-t", "EGARCH-t", "HMM-K3", "HMM-K2",
         "HMM-K3-trend", "HMM-K2-trend", "HMM-K3-noVIX", "HMM-K3 LEAKY (full-sample, smoothed)"]
qt = q.loc[order].reset_index()
qt.columns = ["Model", "1 day", "5 days", "21 days"]
for c in qt.columns[1:]:
    qt[c] = qt[c].map(lambda v: f(v, 3))
qt["Model"] = qt["Model"].str.replace(" (full-sample, smoothed)", " [look-ahead]", regex=False)

DM = pd.read_csv(R / "v3_dm_vs_har.csv")
dm = DM[DM.model.isin(["VIX cal", "GJR-t", "EGARCH-t", "HMM-K3", "HMM-K2", "HMM-K3-noVIX"])]
dmt = dm.pivot(index="model", columns="h", values=["mean_QLIKE_diff_vs_HAR", "p"])
dm_rows = []
for m in ["VIX cal", "GJR-t", "EGARCH-t", "HMM-K3", "HMM-K2", "HMM-K3-noVIX"]:
    row = [m]
    for h in (1, 5, 21):
        row.append(f"{dmt.loc[m, ('mean_QLIKE_diff_vs_HAR', h)]:+.3f} (p={dmt.loc[m, ('p', h)]:.2f})")
    dm_rows.append(row)
dmdf = pd.DataFrame(dm_rows, columns=["Model minus HAR (QLIKE)", "1 day", "5 days", "21 days"])

ENC = pd.read_csv(R / "v3_encompassing.csv")
enc = ENC[ENC.term.str.startswith("HMM")]
enc_rows = []
for m in ["HMM-K3", "HMM-K2", "HMM-K3-noVIX"]:
    row = [m]
    for h in (1, 5, 21):
        e = enc[(enc.hmm == m) & (enc.h == h)].iloc[0]
        row.append(f"coef {e['coef']:+.2f}, t={e['t']:+.2f}")
    enc_rows.append(row)
encdf = pd.DataFrame(enc_rows, columns=["HMM term in RV ~ HAR + VIXcal + HMM", "1 day", "5 days", "21 days"])

MZ = pd.read_csv(R / "v3_mincer_zarnowitz.csv")
mzs = MZ[MZ.model.isin(["VIX raw", "HAR", "GJR-t", "HMM-K3"])]
mz_rows = []
for m in ["VIX raw", "HAR", "GARCH-t", "HMM-K3"]:
    mm = MZ[MZ.model == m].set_index("h")
    mz_rows.append([m] + [f"b={mm.loc[h, 'beta']:.2f}, R2={mm.loc[h, 'r2']:.2f}" for h in (1, 5, 21)])
mzdf = pd.DataFrame(mz_rows, columns=["Model (RV = a + b F)", "1 day", "5 days", "21 days"])

EV = pd.read_csv(R / "v3_economic_value.csv")
ev = EV[EV.model.isin(["Buy & hold", "Naive", "HAR", "VIX cal", "GJR-t", "HMM-K3", "HMM-K2-trend"])].copy()
evdf = pd.DataFrame({"Strategy": ev.model, "Exposure": ev.avg_exposure.map(lambda v: f"{v:.0%}"),
                     "Sharpe (exc.)": ev["Sharpe(exc)"].map(f), "Max DD": ev.MaxDD.map(lambda v: f"{v:.1%}"),
                     "Fee vs B&H (bps)": ev.fee_vs_BH_bps.map(lambda v: f"{v:+.0f}"),
                     "Fee vs static (bps)": ev.fee_vs_Naive_bps.map(lambda v: f"{v + 0.0:+.0f}".replace("-0", "0").replace("+0", "0") if abs(v) < 0.5 else f"{v:+.0f}")})

ER = pd.read_csv(R / "v3_detection_latency.csv")
erdf = pd.DataFrame({"Event (peak)": ER.event + " (" + ER.peak + ")", "Max DD": ER.min_dd.map(lambda v: f"{v:.0%}"),
                     "-10% DD": ER["days_to_-10%"].astype(str),
                     "HMM hv>0.5": ER["days_to_HMM_hv>0.5"].map(lambda v: "never" if pd.isna(v) else str(int(v))),
                     "HMM hv+bear>0.5": ER["days_to_HMM_hv+bear>0.5"].map(lambda v: str(int(v))),
                     "VIX>25": ER["days_to_VIX>25"].map(lambda v: "never" if pd.isna(v) else str(int(v))),
                     "RV21>25%": ER["days_to_RV21>25%"].map(lambda v: "never" if pd.isna(v) else str(int(v)))})

doc = SimpleDocTemplate(str(ROOT / "report" / "research_note.pdf"), pagesize=letter,
                        leftMargin=0.8 * inch, rightMargin=0.8 * inch, topMargin=0.7 * inch, bottomMargin=0.7 * inch,
                        title="Do hidden-Markov regimes add information about Nifty volatility?", author="")
S = []
S.append(Paragraph("Do hidden-Markov regimes add information about Nifty 50 volatility beyond VIX and HAR?", title))
S.append(Paragraph("An out-of-sample forecast evaluation, 2013-2026", sub))
S.append(Spacer(1, 6))
S.append(Paragraph("<b>Abstract.</b> Gaussian hidden Markov models (HMMs) are popular for market-regime detection, but "
    "regime labels are rarely tested as forecasts. We evaluate HMM-implied variance forecasts for the Nifty 50 at 1, 5 and "
    "21 trading days against EWMA, GARCH-family, HAR-RV and VIX-based forecasts, using a leak-free quarterly walk-forward "
    "protocol (training from March 2008, forecasts from January 2013, 3,411 origins). With QLIKE loss, Diebold-Mariano and Model "
    "Confidence Set tests, the HMM is dominated by VIX-based and GJR-GARCH forecasts at every horizon and is statistically "
    "indistinguishable from HAR at 5 and 21 days. In an encompassing regression the HMM forecast has no incremental "
    "information once HAR and VIX are included (all |t| &lt; 1). A full-sample HMM with smoothed probabilities appears to match the "
    "best models, so look-ahead bias alone would have produced the opposite conclusion. A volatility-timing exercise "
    "shows no gain from any dynamic forecaster over a static reduction in exposure.", body))

S.append(Paragraph("1. Data and protocol", h1))
S.append(Paragraph("Daily Nifty 50 open, high, low, close and India VIX (Yahoo Finance, 4,585 sessions, 2008-03-03 to 2026-12-14). "
    "Volatility target: average daily variance over the next h sessions, proxied by the Garman-Klass range variance plus the "
    "squared overnight gap (a full close-to-close variance estimate with lower noise than squared returns); squared returns "
    "are used as a robustness proxy. No intraday data are available. Every model is refit every 63 trading days on data "
    "before the block starts, and a forecast at close t uses only information up to t. HAR and VIX-calibration regressions "
    "use only rows whose h-day target was fully observed before the refit date. HMM: 3 (or 2) Gaussian states on return, "
    "10-day realized volatility, log VIX and its 5-day change (variants add momentum and the distance from the 200-day "
    "average, or drop VIX). The h-day forecast is the mean over j=1..h of p<sub>t</sub> A<super>j</super> s, where p<sub>t</sub> are "
    "forward-filtered state probabilities, A is the fitted transition matrix and s the state return variances.", body))

S.append(Paragraph("2. Forecast accuracy", h1))
S.append(Paragraph("Table 1 reports mean QLIKE (Patton 2011), which is robust to noise in the variance proxy; lower is better. "
    "GJR-GARCH and the VIX-based forecasts lead at all horizons. The best HMM (3 states with VIX) is 0.03 to 0.06 QLIKE worse "
    "than GJR at each horizon. Removing VIX from the HMM inputs costs 0.05 QLIKE at 1 day, which shows that the HMM leans on VIX for "
    "its information. The bracketed row is the same HMM fit on the full sample with smoothed probabilities: it closes "
    "the entire gap to the best models, which quantifies how much a look-ahead leak would have flattered it.", body))
S.append(tbl(qt, col_w=[2.5 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch], bold_rows=[order.index("HMM-K3")]))
S.append(Paragraph("Table 1. Mean QLIKE, Garman-Klass plus overnight proxy, 3,411 out-of-sample origins (fewer at longer horizons).", small))
S.append(Image(str(FIG / "v3_qlike.png"), width=6.9 * inch, height=2.2 * inch))

S.append(Paragraph("3. Inference", h1))
S.append(Paragraph("<b>Diebold-Mariano</b> (Bartlett HAC, Harvey-Leybourne-Newbold correction, HAR as benchmark; negative = better "
    "than HAR). GJR-GARCH and VIX-calibrated beat HAR at 5 and 21 days (p &lt; 0.01). The 3-state HMM is worse than HAR at 1 day "
    "(p = 0.06) and not distinguishable at 5 and 21 days. The 2-state HMM is significantly worse than HAR at every horizon.", body))
S.append(tbl(dmdf, col_w=[2.0 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch]))
S.append(Paragraph("Table 2. Mean QLIKE difference to HAR and DM p-value.", small))
S.append(Paragraph("<b>Model Confidence Set</b> (90%). At 5 days the surviving set is EGARCH, GARCH, GJR, VIX raw and VIX calibrated; "
    "neither HAR nor any HMM survives. At 1 and 21 days one HMM variant (3 states, trend features) is retained while its base "
    "sibling is not, which we read as low test power rather than evidence for that variant.", body))
S.append(Paragraph("<b>Calibration versus resolution.</b> The 3-state HMM is well calibrated at short horizons (beta near 1) but resolves little of the "
    "variation: its forecast takes only three distinct levels, so its R-squared is roughly 40 to 55 percent of VIX's (Table 3).", body))
S.append(tbl(mzdf, col_w=[2.0 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch]))
S.append(Paragraph("Table 3. Mincer-Zarnowitz slope b and R-squared (Newey-West errors).", small))
S.append(Paragraph("<b>Encompassing.</b> Regressing realized variance on the HAR, calibrated-VIX and HMM forecasts jointly, "
    "the HMM coefficient is statistically zero at every horizon and for every HMM variant. The regimes carry no incremental "
    "information beyond what VIX and recent realized variance already contain.", body))
S.append(tbl(encdf, col_w=[2.4 * inch, 1.4 * inch, 1.4 * inch, 1.4 * inch]))
S.append(Paragraph("Table 4. HMM coefficient (variance in percent-squared units) and HAC t-statistic.", small))
S.append(Paragraph("<b>Sub-samples and proxy.</b> At 21 days the 3-state HMM is competitive before 2020 (QLIKE 0.189 vs HAR 0.245 and "
    "GJR 0.186) but worse than HAR, VIX and GJR in 2020-26 (0.380) and in the COVID window (1.338 vs GJR 0.968). With squared returns as the proxy, "
    "the HMM matches HAR at 5 days (0.407) and edges it at 21 days (0.316 vs 0.329), so the HAR comparison at long horizons "
    "is sensitive to the proxy; the dominance of GJR and VIX is not.", body))

S.append(Paragraph("4. Economic value of volatility timing", h1))
S.append(Paragraph("Each 21-day forecast sets a position of 12% target volatility divided by forecast volatility (cap 100%, "
    "10 bps costs, cash earns 6%). Fees follow Fleming, Kirby and Ostdiek: the annual return a quadratic-utility investor "
    "(risk aversion 5) would give up to switch to the strategy. Against buy-and-hold, HAR, VIX and 2-state HMM timing look "
    "valuable, but the static-exposure benchmark (a 54% average position from an expanding variance) beats every dynamic "
    "forecaster. The utility gain over buy-and-hold is therefore a level effect from lower exposure, not timing skill.", body))
S.append(tbl(evdf, col_w=[1.5 * inch, 0.8 * inch, 1.0 * inch, 0.9 * inch, 1.2 * inch, 1.3 * inch]))
S.append(Paragraph("Table 5. Vol-timing strategies, 2013-2026. Fee vs static uses the Naive strategy as benchmark.", small))

S.append(Paragraph("5. Detection latency", h1))
S.append(Paragraph("Trading days from the pre-crash market peak until each signal first fires. The HMM stress state "
    "flags COVID 5 days before the 10% drawdown, roughly with VIX; it is faster than VIX and realized volatility in 2022 and "
    "never flags the 2015 and 2018 episodes as high-vol.", body))
S.append(tbl(erdf, col_w=[2.0 * inch, 0.6 * inch, 0.7 * inch, 0.8 * inch, 0.95 * inch, 0.6 * inch, 0.7 * inch], font=7))
S.append(Paragraph("Table 6. Days after peak; 'hv' = high-vol state probability, 'bear' = moderate-volatility state.", small))

S.append(Paragraph("6. Limitations", h1))
S.append(Paragraph("Daily-range variance is a noisy proxy for realized variance; intraday data would sharpen every test. The sample "
    "has one extreme episode (COVID) and a long bull market. Only Gaussian-emission HMMs with constant transition "
    "probabilities were tested: Student-t emissions, duration-dependent states and VIX-driven transition probabilities "
    "may do better and are natural next steps. The MCS and DM tests have limited power at 3,400 overlapping observations. "
    "The 3-state labelling is by return and volatility means, and the 'bear' state behaves more like moderate volatility. "
    "The HMM variants (3 vs 2 states, feature sets) come from earlier rounds of this project; all are reported and none was selected as best. "
    "Data are from Yahoo Finance and have only been sanity-checked.", body))
S.append(Paragraph("<b>Reproducibility.</b> All code, tests and cached fits are in the accompanying repository: "
    "<font face='Courier'>make setup test data run</font>, then <font face='Courier'>python -m regimes.experiment3</font>.", body))
doc.build(S)
print("built")
