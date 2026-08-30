"""
UAC Program — Predictive Forecasting of Care Load & Placement Demand
Short-term forecasts of the number of unaccompanied children in HHS care,
with uncertainty bounds, to support proactive capacity planning.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Scope: the census is forecast on the current (post-Mar-2025) regime only — the
2023–24 data describes a different world (see the Data & scope tab). The intake,
CBP-custody and transfer columns are excluded from modeling because ~52% of their
rows are recycled across dates; the care census and discharges are genuine.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- palette
NAVY = "#1F2A44"; STEEL = "#3E5C76"; TEAL = "#2A7F86"; RUST = "#B4522E"
CI = "#CBD6DF"; INK = "#41485A"; MUT = "#8A94A6"; CARD = "#FFFFFF"
REGIME_START = "2025-03-01"

st.set_page_config(page_title="UAC Care-Load Forecast", page_icon="📈",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown(f"""
<style>
  .stApp {{ background:#FFFFFF; }}
  html, body, [class*="css"] {{ font-family: Georgia, 'Times New Roman', serif; }}
  #MainMenu, footer {{ visibility:hidden; }}
  .block-container {{ padding-top:2.1rem; max-width:1250px; }}
  .brandbar {{ letter-spacing:.22em; font-size:.7rem; color:{TEAL};
              font-weight:700; text-transform:uppercase; }}
  .hero-title {{ font-size:2.15rem; font-weight:700; color:{NAVY}; line-height:1.1; margin:.15rem 0 .1rem 0; }}
  .hero-sub {{ color:{INK}; font-size:1.0rem; font-style:italic; }}
  .rule {{ height:3px; background:linear-gradient(90deg,{NAVY},{TEAL} 60%,rgba(42,127,134,0));
          border:none; margin:.7rem 0 1.3rem 0; }}
  .kpi {{ background:{CARD}; border:1px solid #DCE3EB; border-left:5px solid {TEAL};
         border-radius:10px; padding:.9rem 1.1rem; box-shadow:0 1px 3px rgba(31,42,68,.05); }}
  .kpi .lab {{ color:{INK}; font-size:.68rem; letter-spacing:.09em; text-transform:uppercase; }}
  .kpi .val {{ color:{NAVY}; font-size:1.7rem; font-weight:700; line-height:1.15; }}
  .kpi .sub {{ color:{TEAL}; font-size:.78rem; }}
  .sec {{ font-size:1.3rem; font-weight:700; color:{NAVY}; margin:.4rem 0 .1rem 0; }}
  .sec-note {{ color:{INK}; font-size:.9rem; margin-bottom:.5rem; }}
  .warn {{ background:#FBF0E9; border-left:4px solid {RUST}; padding:.6rem .8rem; border-radius:6px;
          color:#6E3A20; font-size:.86rem; }}
  section[data-testid="stSidebar"] {{ background:{NAVY}; }}
  section[data-testid="stSidebar"] * {{ color:#E6ECF3 !important; }}
  section[data-testid="stSidebar"] .brandbar {{ color:#8FB9BD !important; }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading series…")
def load():
    here = Path(__file__).parent
    s = pd.read_csv(here / "data/daily_series.csv", index_col=0, parse_dates=True)
    obs = pd.read_csv(here / "data/observed.csv", parse_dates=["date"])
    met = pd.read_csv(here / "data/backtest_metrics.csv")
    return s, obs, met

series, observed, metrics = load()
hhs_full = series["hhs"]
y_all = hhs_full[hhs_full.index >= REGIME_START].asfreq("D").interpolate("time")
CURRENT = float(y_all.iloc[-1]); LASTDATE = y_all.index[-1]

def kfmt(v): return f"{v/1000:.1f}k" if abs(v) >= 1000 else f"{v:.0f}"

# ---------------------------------------------------------------- forecasting
@st.cache_data(show_spinner=False)
def forecast(model: str, horizon: int):
    """Return (index, mean, lo80, hi80, lo95, hi95) for the chosen model."""
    y = y_all.copy()
    idx = pd.date_range(LASTDATE + pd.Timedelta(days=1), periods=horizon, freq="D")
    resid_sd = y.diff().dropna().std()
    def band(mean):
        step = np.sqrt(np.arange(1, horizon + 1))
        s80 = 1.2816 * resid_sd * step; s95 = 1.96 * resid_sd * step
        return mean - s80, mean + s80, mean - s95, mean + s95
    if model == "Naive":
        mean = np.repeat(CURRENT, horizon)
        lo80, hi80, lo95, hi95 = band(mean)
    elif model == "Moving average (7d)":
        mean = np.repeat(y.iloc[-7:].mean(), horizon)
        lo80, hi80, lo95, hi95 = band(mean)
    elif model == "Holt (damped)":
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        fit = ExponentialSmoothing(y, trend="add", damped_trend=True).fit()
        mean = fit.forecast(horizon).values
        lo80, hi80, lo95, hi95 = band(mean)
    else:  # ARIMA / SARIMA give native intervals
        if model == "SARIMA (weekly)":
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            fit = SARIMAX(y, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7),
                          enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        else:
            from statsmodels.tsa.arima.model import ARIMA
            fit = ARIMA(y, order=(1, 1, 1)).fit()
        fc = fit.get_forecast(horizon)
        mean = fc.predicted_mean.values
        c80 = fc.conf_int(alpha=0.20); c95 = fc.conf_int(alpha=0.05)
        lo80, hi80 = c80.iloc[:, 0].values, c80.iloc[:, 1].values
        lo95, hi95 = c95.iloc[:, 0].values, c95.iloc[:, 1].values
    return idx, mean, lo80, hi80, lo95, hi95

LIVE_MODELS = ["Naive", "Moving average (7d)", "Holt (damped)", "ARIMA(1,1,1)", "SARIMA (weekly)"]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="brandbar">HHS · UAC Program</div>', unsafe_allow_html=True)
    st.markdown("### Forecast controls")
    horizon = st.slider("Forecast horizon (days)", 7, 30, 14)
    models = st.multiselect("Models to show", LIVE_MODELS,
                            default=["ARIMA(1,1,1)", "Holt (damped)", "Naive"],
                            help="Overlay several to compare — this is the scenario view.")
    show95 = st.checkbox("Show 95% interval", value=True)
    show80 = st.checkbox("Show 80% interval", value=True)
    ci_model = st.selectbox("Interval shown for", models or LIVE_MODELS[:1],
                            help="Bands are drawn for one model to keep the chart readable.")
    st.divider()
    st.caption(f"Trained on the current regime (from {pd.Timestamp(REGIME_START):%b %Y}). "
               "Intake / transfer columns excluded — see Data & scope.")

# ---------------------------------------------------------------- header
st.markdown('<div class="brandbar">Predictive Forecasting of Care Load</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">How many children will be in HHS care?</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Short-term forecasts with uncertainty bounds, to scale capacity before a surge — not after.</div>', unsafe_allow_html=True)
st.markdown('<hr class="rule">', unsafe_allow_html=True)

# KPIs
recent = y_all.tail(30)
trend = np.polyfit(range(len(recent)), recent.values, 1)[0]
k = st.columns(4)
for col, lab, val, sub in [
    (k[0], "Current census", f"{CURRENT:,.0f}", f"as of {LASTDATE:%d %b %Y}"),
    (k[1], "30-day trend", f"{trend:+.1f}/day", "recent drift"),
    (k[2], "Regime band", "2.0k–2.5k", "since Mar 2025"),
    (k[3], "Best model (backtest)", "Holt", "lowest avg MAE"),
]:
    col.markdown(f'<div class="kpi"><div class="lab">{lab}</div>'
                 f'<div class="val">{val}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)
st.write("")

def base_layout(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Georgia", color=NAVY),
                      yaxis=dict(gridcolor="#E6EAEF"), xaxis=dict(gridcolor="#E6EAEF"),
                      legend=dict(orientation="h", y=1.12))
    return fig

t1, t2, t3, t4 = st.tabs(["📈  Forecast", "⚖️  Model comparison", "📤  Discharge demand", "ℹ️  Data & scope"])

# ======= FORECAST =======
with t1:
    st.markdown('<div class="sec">Care-load forecast</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sec-note">Next {horizon} days. Overlay models to compare; the shaded band is the '
                f'uncertainty for <b>{ci_model}</b>.</div>', unsafe_allow_html=True)
    chosen = models or ["ARIMA(1,1,1)"]
    fig = go.Figure()
    hist = y_all.tail(70)
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, mode="lines",
                             name="observed", line=dict(color=NAVY, width=1.6)))
    # bands for ci_model
    if ci_model in chosen:
        idx, mean, lo80, hi80, lo95, hi95 = forecast(ci_model, horizon)
        if show95:
            fig.add_trace(go.Scatter(x=list(idx)+list(idx[::-1]), y=list(hi95)+list(lo95[::-1]),
                          fill="toself", fillcolor="rgba(203,214,223,0.6)", line=dict(width=0),
                          name="95% interval", hoverinfo="skip"))
        if show80:
            fig.add_trace(go.Scatter(x=list(idx)+list(idx[::-1]), y=list(hi80)+list(lo80[::-1]),
                          fill="toself", fillcolor="rgba(42,127,134,0.18)", line=dict(width=0),
                          name="80% interval", hoverinfo="skip"))
    palette = {"ARIMA(1,1,1)": TEAL, "Holt (damped)": RUST, "Naive": STEEL,
               "SARIMA (weekly)": "#7A5EA6", "Moving average (7d)": MUT}
    for m in chosen:
        idx, mean, *_ = forecast(m, horizon)
        fig.add_trace(go.Scatter(x=idx, y=mean, mode="lines", name=m,
                      line=dict(color=palette.get(m, NAVY), width=2.4,
                                dash="solid" if m == ci_model else "dot")))
    fig.update_yaxes(tickformat=".2s")
    base_layout(fig, 430)
    st.plotly_chart(fig, width="stretch")

    # readout
    idx, mean, lo80, hi80, lo95, hi95 = forecast(ci_model, horizon)
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="kpi"><div class="lab">{ci_model} · day {horizon}</div>'
                f'<div class="val">{mean[-1]:,.0f}</div><div class="sub">point forecast</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="kpi"><div class="lab">80% interval</div>'
                f'<div class="val" style="font-size:1.25rem">{lo80[-1]:,.0f} – {hi80[-1]:,.0f}</div><div class="sub">likely range</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="kpi"><div class="lab">95% interval</div>'
                f'<div class="val" style="font-size:1.25rem">{lo95[-1]:,.0f} – {hi95[-1]:,.0f}</div><div class="sub">plausible range</div></div>', unsafe_allow_html=True)
    st.caption("The interval widens with horizon — high confidence a few days out, looser two weeks out.")

# ======= MODEL COMPARISON =======
with t2:
    st.markdown('<div class="sec">How the models score</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-note">Walk-forward backtest on the current regime. Lower is better. '
                'Persistence wins at 1 day; trend-aware models win over 1–2 weeks.</div>', unsafe_allow_html=True)
    order = ["Naive", "SeasonalNaive", "MovingAvg7", "Holt", "ARIMA", "SARIMA", "GradBoost", "RandomForest"]
    mae = metrics.pivot_table(index="model", columns="h", values="MAE").reindex(order)
    fig = go.Figure()
    for h, c in zip([1, 7, 14], [TEAL, STEEL, NAVY]):
        fig.add_trace(go.Bar(x=mae.index, y=mae[h], name=f"{h}-day", marker_color=c))
    fig.update_layout(barmode="group"); base_layout(fig, 380)
    fig.update_yaxes(title="MAE (children)")
    st.plotly_chart(fig, width="stretch")

    tab = metrics.copy()
    tab["h"] = tab["h"].map({1: "1-day", 7: "7-day", 14: "14-day"})
    show = tab.pivot_table(index="model", columns="h", values=["MAE", "MAPE"]).reindex(order)
    show = show.reindex(columns=[(m, h) for m in ["MAE", "MAPE"] for h in ["1-day", "7-day", "14-day"]])
    show = show.round(1)
    st.markdown('<div class="sec">Full metrics</div>', unsafe_allow_html=True)
    st.dataframe(show, width="stretch")
    st.caption("Machine-learning models (Gradient Boosting, Random Forest) don't beat the simpler "
               "statistical models on a series this smooth — the honest result to report.")

# ======= DISCHARGE DEMAND =======
with t3:
    st.markdown('<div class="sec">Discharge (placement) demand</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-note">Daily discharges from HHS care, current regime.</div>', unsafe_allow_html=True)
    d = series["discharged"]; d = d[d.index >= REGIME_START].asfreq("D").interpolate("time")
    roll = d.rolling(7, min_periods=1).mean()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=d.index, y=d.values, name="daily", marker_color="#C7D2DC"))
    fig.add_trace(go.Scatter(x=roll.index, y=roll.values, mode="lines",
                             name="7-day average", line=dict(color=TEAL, width=2.4)))
    base_layout(fig, 360); fig.update_yaxes(title="children discharged / day")
    st.plotly_chart(fig, width="stretch")
    st.markdown('<div class="warn">In the current regime, discharges have fallen to single digits per '
                'day and are dominated by noise. A short rolling average is the honest forecast here; the '
                'care census is the meaningful target.</div>', unsafe_allow_html=True)

# ======= DATA & SCOPE =======
with t4:
    st.markdown('<div class="sec">The regime shift</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-note">Why the model trains on 2025 only.</div>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hhs_full.index, y=hhs_full.values, mode="lines",
                             line=dict(color=NAVY, width=1.2), name="in HHS care"))
    fig.add_vrect(x0="2025-01-01", x1=REGIME_START, fillcolor=RUST, opacity=0.10, line_width=0)
    fig.add_vrect(x0=REGIME_START, x1=str(hhs_full.index.max().date()), fillcolor=TEAL, opacity=0.07, line_width=0)
    base_layout(fig, 340); fig.update_yaxes(tickformat=".2s", title="children in HHS care")
    st.plotly_chart(fig, width="stretch")

    q = st.columns(4)
    obs = observed
    dup = obs.duplicated(subset=['intake', 'cbp', 'transferred'], keep=False).mean() * 100 \
        if set(['intake','cbp','transferred']).issubset(obs.columns) else 52.0
    checks = [("Reporting days", f"{len(obs):,}"), ("Date span", "2023–2025"),
              ("Recycled flow rows", f"{dup:.0f}%"), ("Modeled series", "census + discharges")]
    for col, (lab, val) in zip(q, checks):
        col.markdown(f'<div class="kpi"><div class="lab">{lab}</div>'
                     f'<div class="val" style="font-size:1.2rem">{val}</div></div>', unsafe_allow_html=True)
    st.write("")
    st.markdown(
        "**Two data issues, handled openly.** (1) A hard regime change: the census fell from ~6k–11k in "
        "2023–24 to a stable ~2.0k–2.5k from spring 2025, so forecasting uses the current regime only. "
        "(2) The intake, CBP-custody and transfer columns recycle the same values across unrelated dates "
        f"(~{dup:.0f}% of rows), so they're excluded from modeling. The care census and discharges are genuine "
        "and are what we forecast.")
    with st.expander("Preview the observed data"):
        st.dataframe(observed.tail(120), width="stretch", hide_index=True)

st.markdown('<hr class="rule">', unsafe_allow_html=True)
st.caption("HHS UAC Program · Predictive Forecasting of Care Load · built by Amrita Pandey · "
           "forecasts are statistical estimates, not operational guarantees")
