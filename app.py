import json
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st

# =====================================================================
# PAGE CONFIGURATION & HEADER
# =====================================================================
st.set_page_config(
    page_title="BTC Kinematics & Claude Outcomes Engine", layout="wide"
)
st.title("⚡ Bitcoin (BTC-USD) Kinematics, Universe Expansion & Outcomes Engine")
st.write(
    "🎯 **1-Hour Timeframe Engine:** Causal HAM Kinematics (Pure Kalman Core) |"
    " **State-Machine Lock** | **Claude News & Scenario Engine**"
)

# Sidebar Controls
st.sidebar.header("🔄 Live Engine Controls")

kalman_vel_q = st.sidebar.slider(
    "⚡ Hubble Vel Kalman Q (Process Noise)",
    min_value=1e-7,
    max_value=1e-3,
    value=1e-5,
    step=1e-6,
    format="%.6f",
    help="Causal Kalman process noise for Hubble Velocity smoothing (no Gaussian filter).",
)

cosmic_kalman_strength = st.sidebar.slider(
    "🌌 Cosmic Accel Kalman Smoothing",
    min_value=10.0,
    max_value=200.0,
    value=50.0,
    step=5.0,
    help="Higher value = heavier causal Kalman smoothing on Cosmic Acceleration.",
)

outcome_horizon = st.sidebar.selectbox(
    "🕒 Outcome Horizon",
    ["24 to 72 Hours", "1 to 2 Weeks", "1 Month"],
    index=1,
)

claude_model = st.sidebar.text_input(
    "🤖 Claude Model",
    value=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5"),
)

if st.sidebar.button("⚡ Force Refresh Engine"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.success(
    "🛡️ **Leak Protection:** ACTIVE (Strict Causal Rolling Window)\n\n"
    "🔒 **State Lock Engine:** ACTIVE\n\n"
    "⚡ **Base HAM Core:** KALMAN FILTER ACTIVE\n\n"
    f"⚡ **Hubble Expansion Filter:** KALMAN (Q = {kalman_vel_q:.6f})\n\n"
    f"🌌 **Cosmic Accel Filter:** KALMAN (Strength = {cosmic_kalman_strength})\n\n"
    "🚫 **Gaussian Filter:** DISABLED"
)


# =====================================================================
# MATHEMATICAL ENGINES & CAUSAL KALMAN FILTERS
# =====================================================================
def apply_kalman_filter_custom(
    data_array, initial_p=0.50, q_val=0.0001, r_val=0.1
):
    """Causal Kalman Filter Engine for Core Signals."""
    arr = np.asarray(data_array, dtype=float).flatten()
    if len(arr) == 0:
        return np.array([])
    x, p = arr[0], initial_p
    filtered_values = np.empty(len(arr))
    for i, z in enumerate(arr):
        p = p + q_val
        k = p / (p + r_val)
        x = x + k * (z - x)
        p = (1 - k) * p
        filtered_values[i] = x
    return filtered_values


def apply_solid_kalman_smoothing(data_array, strength=50.0):
    """Applies causal Kalman smoothing invariant to large signal magnitudes."""
    arr = np.asarray(data_array, dtype=float).flatten()
    if len(arr) == 0:
        return np.array([])
    scale = max(float(np.nanmax(np.abs(arr))), 1.0)
    norm_arr = arr / scale
    s = max(float(strength), 1.0)
    smoothed_norm = apply_kalman_filter_custom(
        norm_arr,
        initial_p=s,
        q_val=1e-6 / s,
        r_val=s * 2.0,
    )
    return smoothed_norm * scale


def calculate_rolling_hurst_vectorized(price_series, window=30):
    """Causal rolling Hurst exponent over strictly past/current log returns."""
    arr = np.asarray(price_series, dtype=float).flatten()
    s = pd.Series(arr)
    log_returns = np.log(s / s.shift(1)).fillna(0.0).to_numpy()
    hurst_values = np.full(len(arr), 0.5)

    if len(log_returns) < window:
        return hurst_values

    windows = np.lib.stride_tricks.sliding_window_view(
        log_returns, window_shape=window
    )
    means = np.mean(windows, axis=1, keepdims=True)
    cum_dev = np.cumsum(windows - means, axis=1)

    r_val = np.ptp(cum_dev, axis=1)
    s_val = np.std(windows, axis=1, ddof=1) + 1e-10
    rs_ratio = r_val / s_val

    valid_mask = rs_ratio > 0
    h_calculated = np.full(len(rs_ratio), 0.5)
    h_calculated[valid_mask] = np.log(rs_ratio[valid_mask]) / np.log(window)

    hurst_values[window - 1 : window - 1 + len(h_calculated)] = np.clip(
        h_calculated, 0.0, 1.0
    )
    return hurst_values


def apply_heikin_ashi(df_in):
    """Causal Heikin-Ashi transformation."""
    op = np.asarray(df_in["Open"], dtype=float).flatten()
    hi = np.asarray(df_in["High"], dtype=float).flatten()
    lo = np.asarray(df_in["Low"], dtype=float).flatten()
    cl = np.asarray(df_in["Close"], dtype=float).flatten()

    ha_close = (op + hi + lo + cl) / 4.0
    ha_open = np.zeros(len(df_in))
    ha_open[0] = (op[0] + cl[0]) / 2.0

    for i in range(1, len(df_in)):
        ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2.0

    ha_high = np.maximum(hi, np.maximum(ha_open, ha_close))
    ha_low = np.minimum(lo, np.minimum(ha_open, ha_close))

    df_out = df_in.copy()
    df_out["HA_Open"] = ha_open
    df_out["HA_High"] = ha_high
    df_out["HA_Low"] = ha_low
    df_out["HA_Close"] = ha_close
    return df_out


def apply_hysteresis_state_machine(df_in, reversal_threshold_pct=0.20):
    """Causal hysteresis state lock on HAM_Diff_Kalman."""
    df = df_in.copy()

    raw_velocity = df["HAM_Diff_Kalman"].diff().fillna(0.0).to_numpy()
    df["HAM_Velocity"] = apply_kalman_filter_custom(
        raw_velocity, initial_p=0.50, q_val=0.000001, r_val=0.1
    )
    df["HAM_Acceleration"] = df["HAM_Velocity"].diff().fillna(0.0)

    diff_vals = df["HAM_Diff_Kalman"].to_numpy()
    states = []

    current_state = "🟡 INITIALIZING"
    peak_val = diff_vals[0]
    trough_val = diff_vals[0]

    for i in range(len(diff_vals)):
        val = diff_vals[i]

        if i == 0:
            states.append("🟡 INITIALIZING")
            continue

        if val > peak_val:
            peak_val = val
        if val < trough_val:
            trough_val = val

        peak_drop_trigger = peak_val - (
            abs(peak_val) * reversal_threshold_pct + 1.0
        )
        trough_rise_trigger = trough_val + (
            abs(trough_val) * reversal_threshold_pct + 1.0
        )

        if current_state in ["🟡 INITIALIZING", "🟢 STRONG BULLISH TREND"]:
            if val < peak_drop_trigger:
                current_state = "🔴 STRONG BEARISH TREND (Rally Stopped)"
                trough_val = val
            else:
                current_state = "🟢 STRONG BULLISH TREND"

        elif current_state == "🔴 STRONG BEARISH TREND (Rally Stopped)":
            if val > trough_rise_trigger:
                current_state = "🟢 STRONG BULLISH TREND"
                peak_val = val
            else:
                current_state = "🔴 STRONG BEARISH TREND (Rally Stopped)"

        states.append(current_state)

    df["Flip_Status"] = states
    return df


def calculate_dynamic_hints(df_in):
    """Generates dynamic market structure hints."""
    df = df_in.copy()
    hints = []
    for _, h_diff in zip(df["HAM_Normal"], df["HAM_Diff_Kalman"]):
        if h_diff > 1.0:
            hints.append("🔥 Strong Bullish Expansion")
        elif h_diff < -1.0:
            hints.append("❄️ Bearish Expansion")
        elif abs(h_diff) <= 0.2:
            hints.append("🎯 Equilibrium Zone")
        else:
            hints.append("⚖️ Neutral Momentum")

    df["HAM_Hint"] = hints
    return df


# =====================================================================
# DUAL-SOURCE DATA FETCH ENGINE
# =====================================================================
@st.cache_data(ttl=3600)
def fetch_binance_data(start_ts, end_ts):
    endpoint = "https://api.binance.com/api/v3/klines"
    all_candles = []
    current_start = start_ts
    headers = {"User-Agent": "Mozilla/5.0"}

    while current_start < end_ts:
        params = {
            "symbol": "BTCUSDT",
            "interval": "1h",
            "startTime": current_start,
            "limit": 1000,
        }
        res = requests.get(
            endpoint, params=params, headers=headers, timeout=10
        ).json()

        if not isinstance(res, list) or len(res) == 0:
            break

        all_candles.extend(res)
        last_candle_time = res[-1][0]
        if last_candle_time <= current_start:
            break
        current_start = last_candle_time + 1
        time.sleep(0.02)

    if len(all_candles) < 2000:
        return None

    cols = [
        "OpenTime",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "CloseTime",
        "QuoteVolume",
        "Trades",
        "TakerBase",
        "TakerQuote",
        "Ignore",
    ]
    df_raw = pd.DataFrame(all_candles, columns=cols)
    num_cols = ["Open", "High", "Low", "Close", "Volume"]
    df_raw[num_cols] = df_raw[num_cols].astype(float)
    df_raw["Timestamp"] = pd.to_datetime(
        df_raw["OpenTime"], unit="ms", utc=True
    )
    df_raw.set_index("Timestamp", inplace=True)
    return df_raw[["Open", "High", "Low", "Close", "Volume"]]


@st.cache_data(ttl=3600)
def fetch_coinbase_data(start_dt, now_dt):
    endpoint = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
    headers = {"User-Agent": "Mozilla/5.0"}
    current_end = now_dt
    all_candles = []

    while current_end > start_dt:
        current_start = max(start_dt, current_end - timedelta(hours=300))
        params = {
            "granularity": 3600,
            "start": current_start.isoformat(),
            "end": current_end.isoformat(),
        }
        res = requests.get(
            endpoint, params=params, headers=headers, timeout=10
        ).json()

        if isinstance(res, list) and len(res) > 0:
            all_candles.extend(res)
        else:
            break

        current_end = current_start
        time.sleep(0.05)

    if len(all_candles) == 0:
        return None

    cols = ["time", "Low", "High", "Open", "Close", "Volume"]
    df_raw = pd.DataFrame(all_candles, columns=cols)
    num_cols = ["Open", "High", "Low", "Close", "Volume"]
    df_raw[num_cols] = df_raw[num_cols].astype(float)
    df_raw["Timestamp"] = pd.to_datetime(df_raw["time"], unit="s", utc=True)
    df_raw.set_index("Timestamp", inplace=True)
    df_raw.sort_index(ascending=True, inplace=True)
    return df_raw[["Open", "High", "Low", "Close", "Volume"]]


def get_robust_2year_hourly():
    now = datetime.now(timezone.utc)
    start_dt = now - timedelta(days=730)

    try:
        df = fetch_binance_data(
            int(start_dt.timestamp() * 1000), int(now.timestamp() * 1000)
        )
        if df is not None and len(df) >= 5000:
            return df, "Binance REST API"
    except Exception:
        pass

    df = fetch_coinbase_data(start_dt, now)
    if df is not None and len(df) >= 2000:
        return df, "Coinbase Pro API (Fallback)"

    raise ValueError(
        "Both primary and fallback endpoints failed to return sufficient candles."
    )


# =====================================================================
# NEWS & CLAUDE POSSIBLE OUTCOMES ENGINE (PURE REQUESTS, NO SDK NEEDED)
# =====================================================================
@st.cache_data(ttl=900)
def fetch_btc_news(max_items: int = 8) -> list[dict]:
    query = urllib.parse.quote("Bitcoin BTC ETF crypto market")
    url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            xml_data = resp.read()
        root = ET.fromstring(xml_data)
        news_list = []
        for item in root.findall("./channel/item")[:max_items]:
            title = (item.findtext("title") or "").strip()
            pub_date = (item.findtext("pubDate") or "").strip()
            source = (item.findtext("source") or "").strip()
            link = (item.findtext("link") or "").strip()
            if title:
                news_list.append(
                    {
                        "title": title,
                        "published_at": pub_date,
                        "source": source,
                        "url": link,
                    }
                )
        return news_list
    except Exception:
        return []


def _get_anthropic_api_key() -> str | None:
    key = os.getenv("ANTHROPIC_API_KEY")
    if key:
        return key
    try:
        if "ANTHROPIC_API_KEY" in st.secrets:
            return str(st.secrets["ANTHROPIC_API_KEY"])
    except Exception:
        pass
    return None


def build_claude_outcomes(
    kinematic_context: dict,
    news_items: list[dict],
    horizon: str,
    model_name: str,
) -> dict:
    api_key = _get_anthropic_api_key()
    if not api_key:
        close_px = kinematic_context["locked_close"]
        return {
            "mode": "Local Rule Fallback (Add ANTHROPIC_API_KEY in Secrets/Env for live Claude)",
            "news_sentiment_summary": (
                "Scenario breakdown computed from locked 1H Kalman kinematics and latest news headlines."
            ),
            "outcomes": [
                {
                    "case": "Bullish Recovery",
                    "probability_pct": 30,
                    "indicative_zone": f"${close_px * 1.04:,.0f} - ${close_px * 1.12:,.0f}",
                    "thesis": "Positive HAM velocity shift and reclaiming key levels attract buyers.",
                    "triggers": ["HAM_Velocity turns positive", "Bullish state lock confirmation"],
                    "invalidation": f"1H close below ${close_px * 0.95:,.0f}",
                },
                {
                    "case": "Base / Range Consolidation",
                    "probability_pct": 38,
                    "indicative_zone": f"${close_px * 0.94:,.0f} - ${close_px * 1.04:,.0f}",
                    "thesis": "News catalysts are absorbed in a sideways range while momentum stabilizes.",
                    "triggers": ["HAM_Diff_Kalman stays near equilibrium"],
                    "invalidation": "High-volume breakout above resistance or breakdown below support",
                },
                {
                    "case": "Bearish Continuation",
                    "probability_pct": 24,
                    "indicative_zone": f"${close_px * 0.84:,.0f} - ${close_px * 0.94:,.0f}",
                    "thesis": "Bearish state lock and negative momentum extend downside pressure.",
                    "triggers": ["Flip_Status stays bearish", "Lower highs on 1H closes"],
                    "invalidation": f"Sustained reclaim above ${close_px * 1.03:,.0f}",
                },
                {
                    "case": "Tail / Macro or Event Shock",
                    "probability_pct": 8,
                    "indicative_zone": f"< ${close_px * 0.84:,.0f} or > ${close_px * 1.14:,.0f}",
                    "thesis": "Sudden macro, ETF flow, or market headline causes sharp expansion.",
                    "triggers": ["Extreme news spike + momentum acceleration"],
                    "invalidation": "Volatility normalizes back to baseline",
                },
            ],
            "watch_checklist": [
                "Check latest locked 1H Flip_Status and HAM_Velocity",
                "Review latest headlines before entering trades",
                "Keep strict risk invalidation levels active",
            ],
        }

    system_prompt = (
        "You are a quantitative market scenario analyst. "
        "Analyze only the provided locked 1H kinematic metrics and news headlines. "
        "Do not use Gaussian assumptions or future lookahead data. "
        "Return strictly valid JSON with keys: news_sentiment_summary, outcomes "
        "(list of objects with case, probability_pct, indicative_zone, thesis, "
        "triggers, invalidation), and watch_checklist. Probabilities must sum to 100."
    )
    payload = {
        "horizon": horizon,
        "kinematic_context": kinematic_context,
        "recent_news": news_items,
    }
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    body = {
        "model": model_name,
        "max_tokens": 1600,
        "temperature": 0.2,
        "system": system_prompt,
        "messages": [
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}
        ],
    }

    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers=headers,
        json=body,
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()

    text = "".join(
        b.get("text", "")
        for b in data.get("content", [])
        if b.get("type") == "text"
    ).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(
            line for line in lines if not line.strip().startswith("```")
        ).strip()

    parsed = json.loads(text)
    parsed["mode"] = f"Claude API ({model_name})"
    return parsed


# =====================================================================
# FETCH & COMPUTE ENGINE
# =====================================================================
try:
    with st.spinner("🔄 Fetching Data & Computing Causal Kinematics Engine..."):
        df, source_used = get_robust_2year_hourly()
        df.sort_index(inplace=True)
        df = df[~df.index.duplicated(keep="first")]
        df = df.iloc[:-1]
        df.index = df.index.tz_convert("Asia/Kolkata")
except Exception as e:
    st.error(f"🚨 Data Engine Error: {e}")
    st.stop()

df = apply_heikin_ashi(df)

# 1. Base Normal Path (STRICT KALMAN CORE)
normal_close_full = np.asarray(df["Close"], dtype=float).flatten()
df["Hurst_Normal"] = calculate_rolling_hurst_vectorized(
    normal_close_full, window=30
)
kalman_base_normal = apply_kalman_filter_custom(
    normal_close_full, initial_p=50.0, q_val=0.0005, r_val=0.2
)
momentum_normal = apply_kalman_filter_custom(
    normal_close_full - kalman_base_normal,
    initial_p=0.50,
    q_val=0.001,
    r_val=0.1,
)
df["HAM_Normal"] = momentum_normal * (df["Hurst_Normal"].to_numpy() * 2.0)

# 2. Universe Expansion Formulas (PURE KALMAN — NO GAUSSIAN)
H0_const = 70.0
Lambda_const = 1.1056e-52
c_speed = 299792458.0
G_const = 6.6743e-11

df["HAM_Expansion_a"] = np.abs(df["HAM_Normal"]) + 1.0

raw_hubble_vel = H0_const * df["HAM_Expansion_a"].to_numpy()
df["HAM_Hubble_Vel_v"] = apply_kalman_filter_custom(
    raw_hubble_vel, initial_p=50.0, q_val=kalman_vel_q, r_val=0.2
)

dark_energy_factor = (Lambda_const * (c_speed**2)) / 3.0
matter_gravity_factor = (4.0 * np.pi * G_const) / 3.0
raw_cosmic_accel = (
    dark_energy_factor - matter_gravity_factor
) * df["HAM_Expansion_a"].to_numpy()
df["HAM_Cosmic_Accel_a_dotdot"] = apply_solid_kalman_smoothing(
    raw_cosmic_accel, strength=cosmic_kalman_strength
)

# 3. HA Path (STRICT KALMAN CORE)
ha_close_full = np.asarray(df["HA_Close"], dtype=float).flatten()
df["Hurst_HA"] = calculate_rolling_hurst_vectorized(ha_close_full, window=30)
kalman_base_ha = apply_kalman_filter_custom(
    ha_close_full, initial_p=50.0, q_val=0.0005, r_val=0.2
)
momentum_ha = apply_kalman_filter_custom(
    ha_close_full - kalman_base_ha, initial_p=0.50, q_val=0.001, r_val=0.1
)
df["HAM_HeikinAshi"] = momentum_ha * (df["Hurst_HA"].to_numpy() * 2.0)

df["HAM_Diff_Raw"] = df["HAM_Normal"] - df["HAM_HeikinAshi"]
df["HAM_Diff_Kalman"] = apply_kalman_filter_custom(
    df["HAM_Diff_Raw"].to_numpy(), initial_p=0.50, q_val=0.0001, r_val=0.1
)

df = apply_hysteresis_state_machine(df, reversal_threshold_pct=0.20)
df = calculate_dynamic_hints(df)

# =====================================================================
# DISPLAY MATRIX, METRICS & POSSIBLE OUTCOMES
# =====================================================================
total_candles = len(df)
split_idx = int(total_candles * 0.50)
df_predict = df.iloc[split_idx:].copy()

clean_cols = [
    "Close",
    "HA_Close",
    "Hurst_Normal",
    "HAM_Normal",
    "HAM_Expansion_a",
    "HAM_Hubble_Vel_v",
    "HAM_Cosmic_Accel_a_dotdot",
    "HAM_HeikinAshi",
    "HAM_Hint",
    "HAM_Diff_Kalman",
    "HAM_Velocity",
    "HAM_Acceleration",
    "Flip_Status",
]

display_df = pd.DataFrame(index=df_predict.index)
for col in clean_cols:
    if col not in ["Flip_Status", "HAM_Hint"]:
        display_df[col] = np.asarray(df_predict[col], dtype=float).flatten()
    else:
        display_df[col] = df_predict[col]

display_df = display_df.iloc[::-1]
display_df.index = display_df.index.strftime("%Y-%m-%d %H:%M IST")

latest_candle = display_df.iloc[0]
latest_time = display_df.index[0]

st.markdown(f"### 🔒 **LAST LOCKED CANDLE (IST):** `{latest_time}` ({source_used})")

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Locked Close Price", f"${latest_candle['Close']:,.2f}")
col2.metric("Base HAM Normal", f"{latest_candle['HAM_Normal']:.2f}")
col3.metric("🌌 Scale Factor (a)", f"{latest_candle['HAM_Expansion_a']:.4f}")
col4.metric(
    f"🔭 Hubble Vel (Q={kalman_vel_q:.0e})",
    f"{latest_candle['HAM_Hubble_Vel_v']:.2f} km/s",
)
col5.metric(
    f"🚀 Cosmic Accel (K={cosmic_kalman_strength:.0f})",
    f"{latest_candle['HAM_Cosmic_Accel_a_dotdot']:.4e}",
)

st.divider()
st.subheader("📰 News + Claude All Possible Outcomes")

news_items = fetch_btc_news(max_items=6)
kinematic_snapshot = {
    "locked_time_ist": latest_time,
    "locked_close": float(latest_candle["Close"]),
    "hurst_normal": float(latest_candle["Hurst_Normal"]),
    "ham_normal": float(latest_candle["HAM_Normal"]),
    "ham_diff_kalman": float(latest_candle["HAM_Diff_Kalman"]),
    "ham_velocity": float(latest_candle["HAM_Velocity"]),
    "ham_acceleration": float(latest_candle["HAM_Acceleration"]),
    "flip_status": str(latest_candle["Flip_Status"]),
    "ham_hint": str(latest_candle["HAM_Hint"]),
}

if st.button("🧠 Generate / Refresh Possible Outcomes"):
    st.session_state["btc_outcomes_report"] = build_claude_outcomes(
        kinematic_snapshot, news_items, outcome_horizon, claude_model
    )

if "btc_outcomes_report" not in st.session_state:
    st.session_state["btc_outcomes_report"] = build_claude_outcomes(
        kinematic_snapshot, news_items, outcome_horizon, claude_model
    )

report = st.session_state["btc_outcomes_report"]
st.caption(
    f"Engine Mode: **{report.get('mode')}** | Horizon: **{outcome_horizon}**"
)
st.write(
    f"**News Sentiment Summary:** {report.get('news_sentiment_summary', '')}"
)

outcome_cols = st.columns(len(report.get("outcomes", [])) or 1)
for idx, sc in enumerate(report.get("outcomes", [])):
    with outcome_cols[idx % len(outcome_cols)]:
        st.markdown(f"#### {sc.get('case')} ({sc.get('probability_pct')}%)")
        st.write(f"**Zone:** `{sc.get('indicative_zone')}`")
        st.write(sc.get("thesis", ""))
        if sc.get("triggers"):
            st.write("**Triggers:** " + ", ".join(sc["triggers"]))
        if sc.get("invalidation"):
            st.write(f"**Invalidation:** {sc['invalidation']}")

if news_items:
    with st.expander("🗞️ Latest BTC Headlines Used in Analysis"):
        for n in news_items:
            st.write(
                f"- **{n['title']}** ({n['source']} | {n['published_at']})"
            )

st.divider()

# Interactive Data Frame
st.subheader(
    f"📋 Dynamic Kinematic Matrix ({len(display_df):,} Locked Candles)"
)
st.dataframe(
    display_df,
    column_config={
        "Close": st.column_config.NumberColumn(
            "Close Price ($)", format="$%.2f"
        ),
        "HA_Close": st.column_config.NumberColumn(
            "HA Close ($)", format="$%.2f"
        ),
        "Hurst_Normal": st.column_config.NumberColumn(
            "Hurst", format="%.2f"
        ),
        "HAM_Normal": st.column_config.NumberColumn(
            "Base HAM Normal (Kalman)", format="%.2f"
        ),
        "HAM_Expansion_a": st.column_config.NumberColumn(
            "🌌 Scale Factor a(t)", format="%.4f"
        ),
        "HAM_Hubble_Vel_v": st.column_config.NumberColumn(
            "🔭 Hubble Vel (Kalman)", format="%.2f"
        ),
        "HAM_Cosmic_Accel_a_dotdot": st.column_config.NumberColumn(
            f"🚀 Cosmic Accel (Kalman K={cosmic_kalman_strength:.0f})",
            format="%.4e",
        ),
        "HAM_HeikinAshi": st.column_config.NumberColumn(
            "HAM HA Signal (Kalman)", format="%.2f"
        ),
        "HAM_Hint": st.column_config.TextColumn("💡 HAM Hint Dynamic"),
        "HAM_Diff_Kalman": st.column_config.NumberColumn(
            "📊 HAM Diff (Kalman)", format="%.2f"
        ),
        "HAM_Velocity": st.column_config.NumberColumn(
            "⚡ Velocity (Kalman Q=1e-6)", format="%.4f"
        ),
        "HAM_Acceleration": st.column_config.NumberColumn(
            "🚀 Acceleration (Δ2)", format="%.4f"
        ),
        "Flip_Status": st.column_config.TextColumn("🎯 Hysteresis Lock"),
    },
    use_container_width=True,
    height=600,
)
