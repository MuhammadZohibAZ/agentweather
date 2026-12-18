"""AgentWeather dashboard (Streamlit).  Run locally:  streamlit run dashboard/app.py"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data import open_reader
from agentweather.config import CITY_REGISTRY, PRIMARY_CITY, slug

st.set_page_config(page_title="AgentWeather", page_icon="🌦️", layout="wide")
# reference palette roles: forecast = series-1 blue, observed = neutral text-secondary gray
FORECAST, OBSERVED, SECOND = "#257de0", "#8a8a8a", "#f47230"
SEVERITY = {"advisory": ("🟡", "#fbb315"), "warning": ("🟠", "#f18a59"), "danger": ("🔴", "#dc3c3d"),
            "hazardous": ("🟣", "#6a4ce2")}
METRICS = {  # key: (label, unit)
    "aqi": ("Air Quality Index (US EPA)", ""), "temperature": ("Temperature", "°C"),
    "precipitation": ("Precipitation", "mm/h"), "humidity": ("Humidity", "%"),
    "uv_index": ("UV Index", ""), "wind_speed": ("Wind speed", "km/h"),
}
TABLES_RECENT = ["forecast_ledger", "alerts", "weather_reports", "agent_call_log", "agent_failure_log",
                 "drift_log", "agent_run_state", "raw_current"]


# ------------------------------------------------------------------------------- data
@st.cache_resource(ttl=1800, show_spinner=False)
def reader(pref: str):
    return open_reader(pref)


@st.cache_data(ttl=900, show_spinner="Loading data…")
def load(pref: str, city: str, name: str, months: int | None = None) -> pd.DataFrame:
    r, _ = reader(pref)
    if r is None:
        return pd.DataFrame()
    try:
        df = r.read(name, months, city)
    except Exception as exc:
        st.toast(f"{name}: {exc}")
        return pd.DataFrame()
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]) and getattr(df[c].dt, "tz", None) is not None:
            df[c] = df[c].dt.tz_convert("UTC").dt.tz_localize(None)
    return df


def local(ts):
    return pd.to_datetime(ts).dt.tz_localize("UTC").dt.tz_convert(TZ).dt.tz_localize(None)


def chart(fig, height=300):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=70, b=10), hovermode="x unified",
                      title=dict(y=0.97, yanchor="top"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)")
    st.plotly_chart(fig, width="stretch", theme="streamlit")


def badge(sev: str) -> str:
    icon, _ = SEVERITY.get(sev, ("⚪", "#999"))
    return f"{icon} **{sev.upper()}**"


# ------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🌦️ AgentWeather")
    st.caption("24h weather & air-quality forecasts for South Asian cities, by a LangGraph agent team")
    pref = st.radio("Data source", ["auto", "mirror", "hopsworks"], horizontal=True,
                    help="auto = GitHub mirror if configured, else Hopsworks Feature Store")
    r, notes = reader(pref)
    if r is None:
        st.error("No data source available. Set STORE_URL or HOPSWORKS_API_KEY in the app secrets.")
        st.stop()
    present = set(r.cities())
    CITIES = [c for c in CITY_REGISTRY if not present or slug(c) in present]
    CITY = st.selectbox("City", CITIES, index=CITIES.index(PRIMARY_CITY) if PRIMARY_CITY in CITIES else 0,
                        format_func=lambda c: f"{c}, {CITY_REGISTRY[c][3]}")
    TZ = CITY_REGISTRY[CITY][2]
    st.success(f"Source: {r.label}")
    st.caption(f"Mirror updated: {r.manifest.get('updated', '?')} UTC")
    for n in notes:
        st.warning(n)
    if st.button("↻ Refresh data"):
        st.cache_data.clear()
        st.rerun()

feats = load(pref, CITY, "weather_features", 2)
ledger = load(pref, CITY, "forecast_ledger", 2)
if feats.empty:
    st.warning("No features yet - run the bootstrap workflow first.")
    st.stop()
feats = feats.sort_values("timestamp")
feats["local_time"] = local(feats["timestamp"])
latest_ts = feats["timestamp"].max()

# latest forecast = forecasts issued by the most recent run
fc = pd.DataFrame()
if not ledger.empty:
    last_run = ledger.sort_values("made_at")["run_id"].iloc[-1]
    fc = ledger[ledger.run_id == last_run].pivot_table(index="target_time", columns="metric", values="value").reset_index()
    fc["local_time"] = local(fc["target_time"])

tabs = st.tabs(["🌏 Region", "🌤️ Forecast", "📰 Weather report", "🤖 Agent activity", "📉 Drift",
                "🧠 Models & SHAP", "📊 EDA"])

# =============================================================================== region overview
with tabs[0]:
    st.subheader("South Asia at a glance")
    st.caption("Latest observation and the next-24h forecast peak per city. Pick a city in the sidebar for details.")
    rows = []
    for c in CITIES:
        f1 = load(pref, c, "weather_features", 1)
        l1 = load(pref, c, "forecast_ledger", 1)
        a1 = load(pref, c, "alerts", 1)
        if f1.empty:
            continue
        last = f1.sort_values("timestamp").iloc[-1]
        row = {"city": c, "country": CITY_REGISTRY[c][3], "observed (UTC)": last["timestamp"],
               "AQI now": last["aqi"], "temp now °C": last["temperature"], "humidity now %": last["humidity"]}
        if not l1.empty:
            lr = l1[l1.run_id == l1.sort_values("made_at")["run_id"].iloc[-1]]
            pv = lr.pivot_table(index="target_time", columns="metric", values="value")
            row.update({"AQI 24h max": pv["aqi"].max(), "temp 24h max °C": pv["temperature"].max(),
                        "UV 24h max": pv["uv_index"].max(), "rain chance max": pv["rain"].max()})
        if not a1.empty:
            cur = a1[a1.run_id == a1.sort_values("created_at")["run_id"].iloc[-1]]
            fresh = cur["created_at"].max() >= last["timestamp"] - pd.Timedelta(hours=2)
            sev = cur.sort_values("level", ascending=False)
            row["alerts"] = (", ".join(f"{SEVERITY.get(v, ('⚪',))[0]} {m}" for m, v in
                                       sev.drop_duplicates("metric")[["metric", "severity"]].values) if fresh else "none")
        rows.append(row)
    if rows:
        ov = pd.DataFrame(rows)
        st.dataframe(ov.style.format({k: "{:.0f}" for k in ["AQI now", "AQI 24h max", "humidity now %"] if k in ov}
                                     | {k: "{:.1f}" for k in ["temp now °C", "temp 24h max °C", "UV 24h max"] if k in ov}
                                     | ({"rain chance max": "{:.0%}"} if "rain chance max" in ov else {})),
                     hide_index=True, width="stretch")
        if "AQI 24h max" in ov:
            long = ov.melt(id_vars="city", value_vars=["AQI now", "AQI 24h max"], var_name="when", value_name="AQI")
            fig = px.bar(long, x="city", y="AQI", color="when", barmode="group", title="AQI now vs next-24h peak",
                         color_discrete_map={"AQI now": OBSERVED, "AQI 24h max": FORECAST})
            for y, label in ((100, "sensitive 100+"), (150, "unhealthy 150+"), (200, "very unh. 200+")):
                fig.add_hline(y=y, line_dash="dot", line_color="#999", annotation_text=label)
            chart(fig, 360)
    else:
        st.info("No city data yet.")

# =============================================================================== forecast
with tabs[1]:
    now_row = feats.iloc[-1]
    st.subheader(f"{CITY} - next 24 hours")
    st.caption(f"Latest observation {now_row['local_time']:%a %d %b %H:%M} (local). Forecasts are 24h-ahead model outputs.")
    cols = st.columns(6)
    for c, (k, (label, unit)) in zip(cols, METRICS.items()):
        peak = f"24h max {fc[k].max():.1f}{unit}" if not fc.empty and k in fc else ""
        c.metric(label.split(" (")[0], f"{now_row[k]:.1f}{unit}", peak, delta_color="off", delta_arrow="off")
    if fc.empty:
        st.info("No forecasts yet.")
    else:
        obs = feats[feats.timestamp > latest_ts - pd.Timedelta(hours=48)]
        grid = st.columns(2)
        for i, (k, (label, unit)) in enumerate(METRICS.items()):
            with grid[i % 2]:
                fig = go.Figure()
                if k == "precipitation":
                    fig.add_bar(x=obs.local_time, y=obs[k], name="observed", marker_color=OBSERVED)
                    fig.add_bar(x=fc.local_time, y=fc[k], name="forecast", marker_color=FORECAST)
                else:
                    fig.add_scatter(x=obs.local_time, y=obs[k], name="observed", line=dict(color=OBSERVED, width=2))
                    fig.add_scatter(x=fc.local_time, y=fc[k], name="forecast", line=dict(color=FORECAST, width=2))
                if k == "wind_speed" and "wind_direction" in fc:
                    every = fc.iloc[::3]
                    fig.add_scatter(x=every.local_time, y=every[k], mode="markers", name="direction (from)",
                                    marker=dict(symbol="arrow", size=13, angle=(every["wind_direction"] + 180) % 360,
                                                color=FORECAST), hovertext=every["wind_direction"].round(0).astype(str) + "°")
                fig.update_layout(title=f"{label} {('(' + unit + ')') if unit else ''}")
                chart(fig, 280)
        if "rain" in fc:
            fig = go.Figure(go.Scatter(x=fc.local_time, y=fc["rain"] * 100, name="rain probability",
                                       line=dict(color=FORECAST, width=2), fill="tozeroy"))
            fig.update_layout(title="Chance of rain (%)", yaxis_range=[0, 100])
            chart(fig, 220)

    st.markdown("##### Forecast vs what actually happened (last 7 days)")
    m = st.selectbox("Metric", list(METRICS), format_func=lambda k: METRICS[k][0], key="fva")
    past = ledger[(ledger.metric == m) & (ledger.target_time <= latest_ts) &
                  (ledger.target_time > latest_ts - pd.Timedelta(days=7))] if not ledger.empty else pd.DataFrame()
    if past.empty:
        st.info("Needs at least a day of hourly runs.")
    else:
        past = past.sort_values("made_at").drop_duplicates("target_time", keep="first")
        j = past.merge(feats[["timestamp", m]], left_on="target_time", right_on="timestamp")
        j["local_time"] = local(j["target_time"])
        fig = go.Figure()
        fig.add_scatter(x=j.local_time, y=j[m], name="observed", line=dict(color=OBSERVED, width=2))
        fig.add_scatter(x=j.local_time, y=j["value"], name="forecast (made 24h earlier)", line=dict(color=FORECAST, width=2))
        rmse = float(np.sqrt(np.mean((j["value"] - j[m]) ** 2)))
        fig.update_layout(title=f"{METRICS[m][0]} · live RMSE {rmse:.2f} over {len(j)} hours")
        chart(fig, 300)

# =============================================================================== report
with tabs[2]:
    reports = load(pref, CITY, "weather_reports", 3)
    if reports.empty:
        st.info("No report yet.")
    else:
        reports = reports.sort_values("created_at", ascending=False)
        rep = reports.iloc[0]
        st.markdown(f"## {rep['headline']}")
        st.caption(f"Published {local(pd.Series([rep['created_at']])).iloc[0]:%A %d %B %Y, %H:%M} · "
                   f"trigger: {rep['trigger']} · written by: {'LLM (Groq)' if rep['generated_by'] == 'llm' else 'template fallback'}")
        st.markdown(rep["body"])
        with st.expander("Previous reports"):
            for _, rr in reports.iloc[1:15].iterrows():
                st.markdown(f"**{rr['headline']}** · {rr['created_at']:%d %b %H:%M} UTC · {rr['generated_by']}\n\n{rr['body']}")
                st.divider()

# =============================================================================== agents
with tabs[3]:
    alerts = load(pref, CITY, "alerts", 2)
    calls = load(pref, CITY, "agent_call_log", 2)
    fails = load(pref, CITY, "agent_failure_log", 2)
    runs = load(pref, CITY, "agent_run_state", 2)
    st.subheader("Active alerts")
    if alerts.empty:
        st.success("No alerts issued yet.")
    else:
        cur = alerts[alerts.run_id == alerts.sort_values("created_at")["run_id"].iloc[-1]]
        if cur["created_at"].max() < latest_ts - pd.Timedelta(hours=2):
            st.success("✅ No hazards in the latest forecast.")
        else:
            aud_tabs = st.tabs(["👥 General public", "🫁 Sensitive groups", "👷 Outdoor workers"])
            for t, aud in zip(aud_tabs, ["general_public", "sensitive_groups", "outdoor_workers"]):
                with t:
                    for _, a in cur[cur.audience == aud].sort_values("level", ascending=False).iterrows():
                        st.markdown(f"{badge(a['severity'])} · {a['label']} · *{a['generated_by']}*\n\n> {a['message']}")
        with st.expander("Alert history"):
            hist = alerts[alerts.audience == "general_public"].sort_values("created_at", ascending=False)
            st.dataframe(hist[["created_at", "metric", "severity", "label", "peak_value", "peak_time", "is_new", "generated_by"]],
                         hide_index=True, width="stretch")

    st.subheader("LLM calls")
    if calls.empty:
        st.info("No LLM calls logged yet.")
    else:
        real = calls[calls.status != "cached"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Calls (incl. cache hits)", len(calls))
        c2.metric("Success rate", f"{(real.status == 'success').mean():.0%}" if len(real) else "-")
        c3.metric("Template fallbacks", int((calls.status == "fallback_template").sum()))
        ok = calls[calls.status == "success"]
        c4.metric("Median latency", f"{ok.latency_ms.median():.0f} ms" if len(ok) else "-")
        daily = calls.assign(day=calls.created_at.dt.floor("D")).groupby(["day", "status"]).size().reset_index(name="n")
        fig = px.bar(daily, x="day", y="n", color="status", title="LLM calls per day by status",
                     color_discrete_map={"success": "#0aac23", "cached": "#84b9f3", "fallback_template": "#fbb315",
                                         "error": "#dc3c3d", "invalid_response": "#f18a59", "skipped_no_api_key": "#8a8a8a"})
        chart(fig, 260)
        st.dataframe(calls.sort_values("created_at", ascending=False)[
            ["created_at", "agent", "model", "status", "latency_ms", "total_tokens", "error", "prompt", "response"]].head(200),
            hide_index=True, width="stretch")
    st.subheader("❌ Failed agent calls")
    if fails.empty:
        st.success("No failed LLM calls.")
    else:
        st.dataframe(fails.sort_values("created_at", ascending=False)[["created_at", "agent", "model", "status", "error", "latency_ms"]],
                     hide_index=True, width="stretch")
    if not runs.empty:
        with st.expander("Agent runs (shared LangGraph state)"):
            st.dataframe(runs.sort_values("created_at", ascending=False).drop(columns=["state_json"]).head(100),
                         hide_index=True, width="stretch")
            last = json.loads(runs.sort_values("created_at").iloc[-1]["state_json"])
            st.json({k: v for k, v in last.items() if k != "alert_advice"})

# =============================================================================== drift
with tabs[4]:
    dl = load(pref, CITY, "drift_log", 2)
    if dl.empty:
        st.info("No drift checks yet.")
    else:
        dl["ratio"] = dl["score"] / dl["threshold"]
        events = dl[dl.drifted]
        c1, c2, c3 = st.columns(3)
        c1.metric("Drift checks logged", len(dl))
        c2.metric("Drift events", len(events))
        c3.metric("Retrains requested", int(dl.action.str.contains("retrain_requested").groupby(dl.run_id).any().sum()))
        for kind, title in (("data", "Data drift: PSI ÷ calibrated threshold (>1 = drift)"),
                            ("model", "Model drift: live RMSE ÷ validation RMSE ÷ 1.5 (>1 = drift)")):
            sub = dl[dl.drift_type == kind]
            if sub.empty:
                st.info(f"No {kind}-drift checks yet" + (" (needs 24h of forecasts to compare)" if kind == "model" else ""))
                continue
            sel = st.multiselect(f"{kind} metrics", sorted(sub.metric.unique()),
                                 default=sorted(sub.metric.unique())[:4], key=f"d{kind}")
            s = sub[sub.metric.isin(sel)]
            fig = px.line(s, x="created_at", y="ratio", color="metric", title=title)
            fig.add_hline(y=1, line_dash="dash", line_color="#dc3c3d", annotation_text="threshold")
            chart(fig, 300)
        st.markdown("##### Drift events")
        st.dataframe(events.sort_values("created_at", ascending=False)[
            ["created_at", "metric", "drift_type", "score", "threshold", "action", "detail"]],
            hide_index=True, width="stretch")

# =============================================================================== models
with tabs[5]:
    met = load(pref, CITY, "model_metrics")
    expl = load(pref, CITY, "model_explanations")
    if met.empty:
        st.info("No training runs yet.")
    else:
        runs_t = met.sort_values("created_at")["train_run_id"].unique()
        run = st.selectbox("Training run", runs_t[::-1])
        m = met[met.train_run_id == run]
        info = m.iloc[0]
        st.caption(f"reason: {info['reason']} · promoted: {info['promoted']} · registry version: {info['registry_version'] or '-'} · "
                   f"challenger skill {info['challenger_skill']:.3f} vs champion "
                   f"{'none (first model)' if pd.isna(info['champion_skill']) else format(info['champion_skill'], '.3f')} "
                   "(skill = mean RMSE ÷ naive RMSE, lower is better)")
        st.markdown("##### Validation error per model (time-based split, last 45 days)")
        metric_pick = st.radio("Measure", ["rmse", "mae", "r2"], horizontal=True)
        piv = m.pivot_table(index="target", columns="model", values=metric_pick)
        st.dataframe(piv.style.format("{:.3f}").highlight_min(axis=1, color="#cce3fd") if metric_pick != "r2"
                     else piv.style.format("{:.3f}").highlight_max(axis=1, color="#cce3fd"), width="stretch")
        chosen = m[m.chosen][["target", "model", "rmse", "mae", "r2", "skill_vs_naive"]]
        st.markdown("##### Best model for each metric in this run"
                    + (" (promoted to production)" if bool(info["promoted"])
                       else " (not promoted: the current production model scored better)"))
        st.dataframe(chosen, hide_index=True, width="stretch")
        sk = m[m.target.isin(list(METRICS) + ["rain", "wind_u", "wind_v"]) & m.skill_vs_naive.notna()]
        fig = px.bar(sk, x="target", y="skill_vs_naive", color="model", barmode="group",
                     title="RMSE relative to the naive baseline (<1 beats it)",
                     color_discrete_sequence=["#8a8a8a", "#257de0", "#f47230", "#00b894", "#6a4ce2"],
                     category_orders={"model": ["naive", "ridge", "random_forest", "sarimax", "lstm"]})
        fig.add_hline(y=1, line_dash="dash", line_color="#8a8a8a")
        chart(fig, 340)
        if not expl.empty:
            st.markdown("##### SHAP explanations: what drives each 24h forecast")
            e = expl[expl.train_run_id == run] if run in set(expl.train_run_id) else expl[expl.train_run_id == expl.train_run_id.iloc[-1]]
            c1, c2 = st.columns(2)
            tgt = c1.selectbox("Target", sorted(e.target.unique()), index=0)
            mdl = c2.selectbox("Model", sorted(e[e.target == tgt].model.unique()))
            top = e[(e.target == tgt) & (e.model == mdl)].sort_values("mean_abs_shap").tail(15)
            fig = px.bar(top, x="mean_abs_shap", y="feature", orientation="h", color_discrete_sequence=[FORECAST],
                         title=f"Mean |SHAP| for {tgt} ({mdl}) in target units")
            chart(fig, 460)

# =============================================================================== EDA
with tabs[6]:
    full = load(pref, CITY, "weather_features")
    if full.empty:
        st.info("No data.")
    else:
        full = full.sort_values("timestamp").drop_duplicates("timestamp")
        full["local_time"] = local(full["timestamp"])
        lt = full["local_time"]
        st.caption(f"{len(full):,} hourly rows from {lt.min():%d %b %Y} to {lt.max():%d %b %Y}")
        k = st.selectbox("Metric", list(METRICS) + ["pm2_5", "pm10", "pressure", "dew_point", "cloud_cover"],
                         format_func=lambda x: METRICS.get(x, (x, ""))[0])
        daily = full.set_index("local_time")[k].resample("D").agg(["mean", "min", "max"]).dropna().reset_index()
        fig = go.Figure()
        fig.add_scatter(x=daily.local_time, y=daily["max"], line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=daily.local_time, y=daily["min"], fill="tonexty", line=dict(width=0),
                        fillcolor="rgba(37,125,224,0.18)", name="daily min-max")
        fig.add_scatter(x=daily.local_time, y=daily["mean"], line=dict(color=FORECAST, width=2), name="daily mean")
        fig.update_layout(title="Time series (daily)")
        chart(fig, 320)
        c1, c2 = st.columns(2)
        with c1:
            prof = full.assign(hour=lt.dt.hour).groupby("hour")[k].agg(["mean", "std"]).reset_index()
            fig = go.Figure(go.Scatter(x=prof.hour, y=prof["mean"], line=dict(color=FORECAST, width=2),
                                       error_y=dict(type="data", array=prof["std"], color="rgba(37,125,224,0.35)")))
            fig.update_layout(title="Daily cycle (mean ± std by local hour)")
            chart(fig, 300)
        with c2:
            mon = full.assign(month=lt.dt.month).groupby("month")[k].mean().reset_index()
            fig = px.bar(mon, x="month", y=k, title="Seasonality (monthly mean)", color_discrete_sequence=[FORECAST])
            chart(fig, 300)
        c3, c4 = st.columns(2)
        with c3:
            fig = px.histogram(full, x=k, nbins=60, title="Distribution", color_discrete_sequence=[FORECAST])
            chart(fig, 300)
        with c4:
            base = ["aqi", "temperature", "humidity", "precipitation", "uv_index", "wind_speed", "pm2_5", "pm10",
                    "pressure", "dew_point", "cloud_cover"]
            corr = full[base].corr().round(2)
            fig = px.imshow(corr, color_continuous_scale=["#1757ac", "#f0f0f0", "#c0392b"], zmin=-1, zmax=1,
                            text_auto=True, title="Correlation (Pearson)")
            chart(fig, 420)
        st.markdown("##### Data quality")
        q1, q2, q3 = st.columns(3)
        q1.metric("Hours with any imputed value", f"{(full['imputed_count'] > 0).mean():.2%}")
        q2.metric("Pollutants from OpenWeather", f"{full['pollutant_source_ow'].mean():.0%}",
                  help="The rest came from the Open-Meteo fallback")
        acf = [full[k].autocorr(lag) for lag in (1, 6, 12, 24, 48, 168)]
        q3.metric("Autocorrelation at 24h", f"{acf[3]:.2f}", help="High = yesterday is a strong predictor (naive baseline)")
        st.caption("Autocorrelation by lag (h): " + ", ".join(f"{l}h={a:.2f}" for l, a in zip((1, 6, 12, 24, 48, 168), acf)))
        cur = load(pref, CITY, "raw_current", 2)
        if not cur.empty and "aqicn_aqi" in cur:
            j = cur.merge(full[["timestamp", "aqi"]], on="timestamp").dropna(subset=["aqicn_aqi"])
            if len(j):
                st.markdown("##### Source check: our EPA AQI vs the AQICN station")
                fig = go.Figure()
                fig.add_scatter(x=local(j.timestamp), y=j["aqi"], name="computed EPA AQI (model target)", line=dict(color=FORECAST, width=2))
                fig.add_scatter(x=local(j.timestamp), y=j["aqicn_aqi"], name="AQICN station", line=dict(color=SECOND, width=2))
                chart(fig, 280)
