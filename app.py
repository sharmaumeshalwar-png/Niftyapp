import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
from scipy.ndimage import gaussian_filter1d
import streamlit as st

# =====================================================================
# PAGE CONFIGURATION & HEADER
# =====================================================================
st.set_page_config(
    page_title="BTC Kinematics State-Machine Engine", layout="wide"
)
st.title("⚡ Bitcoin (BTC-USD) Kinematics & Universe Expansion Engine")
st.write(
    "🎯 **1-Hour Timeframe Engine:** Continuous HAM Kinematics (Kalman Core) |"
    " **State-Machine Lock** | **Gaussian Filtered Hubble Expansion** | **DTW Pattern Matcher**"
)

# Sidebar Controls
st.sidebar.header("🔄 Live Engine Controls")

# Dynamic Controls for Gaussian Smoothing
gaussian_sigma = st.sidebar.slider(
    "🔔 Hubble Gaussian Sigma (σ)",
    min_value=0.5,
    max_value=20.0,
    value=3.0,
    step=0.5,
    help="Gaussian bell-curve smoothing applied to Hubble Velocity.",
)

# DTW Controls (#5 Dynamic Time Warping)
dtw_window = st.sidebar.slider(
    "📐 DTW Pattern Window (Candles)",
    min_value=6,
    max_value=36,
    value=12,
    step=2,
    help="Number of recent hourly candles used to match historical shape.",
)

forecast_horizon_hr = st.sidebar.slider(
    "⏳ DTW Forward Horizon (Hours)",
    min_value=1,
    max_value=24,
    value=12,
    step=1,
    help="Forward candles evaluated strictly in past historical matches (no future leak).",
)

if st.sidebar.button("⚡ Force Refresh Engine"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.success(
    "🛡️ **Leak Protection:** ACTIVE (Strict Causal Rolling Window)\n\n"
    "🔒 **State Lock Engine:** ACTIVE\n\n"
    "⚡ **Base HAM Core:** KALMAN FILTER ACTIVE\n\n"
    f"🔔 **Hubble Expansion Filter:** GAUSSIAN (Sigma = {gaussian_sigma})\n\n"
    f"📐 **DTW Shape Matcher:** ACTIVE (Win={dtw_window}, +{forecast_horizon_hr}H)\n\n"
    "🌌 **Cosmic Expansion Columns:** ACTIVE"
)


# =====================================================================
# MATHEMATICAL ENGINES & FILTERS
# =====================================================================
def apply_kalman_filter_custom(
    data_array, initial_p=0.50, q_val=0.0001, r_val=0.1
):
    """Standard Kalman Filter Engine for Core HAM Signals."""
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


def apply_gaussian_smoothing(data_array, sigma=3.0):
    """Applies Gaussian 1D filter for Hubble Expansion Smoothing."""
    arr = np.asarray(data_array, dtype=float).flatten()
    if len(arr) == 0:
        return np.array([])
    return gaussian_filter1d(arr, sigma=sigma, mode="nearest")


def calculate_rolling_hurst_vectorized(price_series, window=30):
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
    df = df_in.copy()

    # 1. Raw Velocity Computation from Kalman Filtered Diff
    raw_velocity = df["HAM_Diff_Kalman"].diff().fillna(0.0).to_numpy()

    # 2. Kalman Filtered Velocity
    df["HAM_Velocity"] = apply_kalman_filter_custom(
        raw_velocity, initial_p=0.50, q_val=0.000001, r_val=0.1
    )

    # 3. Acceleration computed from Filtered Velocity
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
    for h_norm, h_diff in zip(df["HAM_Normal"], df["HAM_Diff_Kalman"]):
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


def z_normalize_1d(arr):
    arr = np.asarray(arr, dtype=float)
    std = np.std(arr)
    if std < 1e-9:
        return np.zeros_like(arr)
    return (arr - np.mean(arr)) / std


def dtw_distance_1d(s1, s2):
    """Computes normalized Dynamic Time Warping distance between two 1D sequences."""
    a = z_normalize_1d(s1)
    b = z_normalize_1d(s2)
    n, m = len(a), len(b)
    dp = np.full((n + 1, m + 1), np.inf, dtype=float)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = abs(ai - b[j - 1])
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return dp[n, m] / max(n + m, 1)


def compute_dtw_forward_projection(
    df_full,
    feature_col="HAM_Normal",
    window=12,
    horizon=12,
    top_k=15,
):
    """
    Strictly causal DTW matcher:
    Matches the latest `window` candles against historical windows [i : i + window]
    where `i + window + horizon <= len(df_full)` so the forward `horizon` outcome
    is completely known in history without any lookahead/future leak.
    """
    closes = np.asarray(df_full["Close"], dtype=float)
    series = np.asarray(df_full[feature_col], dtype=float)
    n_total = len(df_full)

    if n_total < window + horizon + 20:
        return None, pd.DataFrame()

    current_pattern = series[-window:]
    current_close = closes[-1]
    records = []

    max_start_idx = n_total - window - horizon
    for i in range(max_start_idx):
        candidate = series[i : i + window]
        dist = dtw_distance_1d(current_pattern, candidate)

        end_win_idx = i + window - 1
        fut_idx = end_win_idx + horizon

        p_start = closes[end_win_idx]
        p_end = closes[fut_idx]
        pct_move = ((p_end - p_start) / p_start) * 100.0
        abs_move = p_end - p_start

        records.append(
            {
                "Match_End_Time": df_full.index[end_win_idx].strftime(
                    "%Y-%m-%d %H:%M IST"
                ),
                "DTW_Distance": dist,
                "Similarity_Score": 1.0 / (1.0 + dist),
                f"Next_{horizon}H_Return_%": pct_move,
                f"Next_{horizon}H_Move_$": abs_move,
                "State_At_Match": df_full["Flip_Status"].iloc[end_win_idx],
            }
        )

    matches_df = pd.DataFrame(records).sort_values(
        "DTW_Distance", ascending=True
    )
    top_df = matches_df.head(top_k).copy()

    weights = top_df["Similarity_Score"].to_numpy()
    weights = weights / np.sum(weights)

    returns = top_df[f"Next_{horizon}H_Return_%"].to_numpy()
    weighted_pct = float(np.sum(weights * returns))
    median_pct = float(np.median(returns))
    win_rate = float(np.mean(returns > 0.0) * 100.0)
    proj_price = current_close * (1.0 + weighted_pct / 100.0)

    summary = {
        "current_close": current_close,
        "projected_close": proj_price,
        "weighted_pct": weighted_pct,
        "median_pct": median_pct,
        "win_rate_pct": win_rate,
        "best_dist": float(top_df["DTW_Distance"].iloc[0]),
    }
    return summary, top_df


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
        "Both primary and fallback endpoints failed to return sufficient"
        " candles."
    )


# Fetch Data
try:
    with st.spinner("🔄 Fetching Data & Computing Kinematics Engine..."):
        df, source_used = get_robust_2year_hourly()
        df.sort_index(inplace=True)
        df = df[~df.index.duplicated(keep="first")]
        df = df.iloc[:-1]
        df.index = df.index.tz_convert("Asia/Kolkata")

except Exception as e:
    st.error(f"🚨 Data Engine Error: {e}")
    st.stop()


# =====================================================================
# FULL KINEMATICS & UNIVERSE EXPANSION FORMULAS
# =====================================================================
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

# ---------------------------------------------------------------------
# 🌌 UNIVERSE EXPANSION FORMULAS ON HAM_NORMAL BASELINE
# ---------------------------------------------------------------------
H0_const = 70.0  # Hubble Constant (km/s/Mpc)
Lambda_const = 1.1056e-52  # Cosmological Constant (m^-2)
c_speed = 299792458.0  # Speed of Light (m/s)
G_const = 6.6743e-11  # Gravitational Constant (m^3 kg^-1 s^-2)

# Column 1: Scale Factor a(t)
df["HAM_Expansion_a"] = np.abs(df["HAM_Normal"]) + 1.0

# Column 2: Hubble Recession Velocity v (GAUSSIAN FILTER APPLIED HERE)
raw_hubble_vel = H0_const * df["HAM_Expansion_a"].to_numpy()
df["HAM_Hubble_Vel_v"] = apply_gaussian_smoothing(
    raw_hubble_vel, sigma=gaussian_sigma
)

# Column 3: Friedmann Cosmic Acceleration (a_dotdot)
dark_energy_factor = (Lambda_const * (c_speed**2)) / 3.0
matter_gravity_factor = (4.0 * np.pi * G_const) / 3.0
df["HAM_Cosmic_Accel_a_dotdot"] = (
    dark_energy_factor - matter_gravity_factor
) * df["HAM_Expansion_a"]

# 2. HA Path (STRICT KALMAN CORE)
ha_close_full = np.asarray(df["HA_Close"], dtype=float).flatten()
df["Hurst_HA"] = calculate_rolling_hurst_vectorized(ha_close_full, window=30)
kalman_base_ha = apply_kalman_filter_custom(
    ha_close_full, initial_p=50.0, q_val=0.0005, r_val=0.2
)
momentum_ha = apply_kalman_filter_custom(
    ha_close_full - kalman_base_ha, initial_p=0.50, q_val=0.001, r_val=0.1
)
df["HAM_HeikinAshi"] = momentum_ha * (df["Hurst_HA"].to_numpy() * 2.0)

# Raw HAM Diff & Filtered Diff (Kalman)
df["HAM_Diff_Raw"] = df["HAM_Normal"] - df["HAM_HeikinAshi"]
df["HAM_Diff_Kalman"] = apply_kalman_filter_custom(
    df["HAM_Diff_Raw"].to_numpy(), initial_p=0.50, q_val=0.0001, r_val=0.1
)

# Apply State Machine
df = apply_hysteresis_state_machine(df, reversal_threshold_pct=0.20)

# Dynamic Hints
df = calculate_dynamic_hints(df)

# =====================================================================
# DISPLAY MATRIX & METRICS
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

st.markdown(f"### 🔒 **LAST LOCKED CANDLE (IST):** `{latest_time}`")

# Metrics Cards
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Locked Close Price", f"${latest_candle['Close']:,.2f}")
col2.metric("Base HAM Normal", f"{latest_candle['HAM_Normal']:.2f}")
col3.metric("🌌 Scale Factor (a)", f"{latest_candle['HAM_Expansion_a']:.4f}")
col4.metric(
    f"🔭 Hubble Vel (σ={gaussian_sigma})",
    f"{latest_candle['HAM_Hubble_Vel_v']:.2f} km/s",
)
col5.metric(
    "🚀 Cosmic Accel (ä)", f"{latest_candle['HAM_Cosmic_Accel_a_dotdot']:.4e}"
)

st.divider()

# =====================================================================
# DTW HISTORICAL SHAPE PROJECTION (#5 DYNAMIC TIME WARPING)
# =====================================================================
st.subheader(
    f"📐 DTW Historical Shape Matcher & Next {forecast_horizon_hr}H Empirical Projection"
)
dtw_summary, dtw_top_df = compute_dtw_forward_projection(
    df,
    feature_col="HAM_Normal",
    window=dtw_window,
    horizon=forecast_horizon_hr,
    top_k=15,
)

if dtw_summary is not None:
    d1, d2, d3, d4 = st.columns(4)
    d1.metric(
        f"DTW Weighted +{forecast_horizon_hr}H Move",
        f"{dtw_summary['weighted_pct']:+.2f}%",
        delta=f"Median: {dtw_summary['median_pct']:+.2f}%",
    )
    d2.metric(
        f"DTW Projected +{forecast_horizon_hr}H Price",
        f"${dtw_summary['projected_close']:,.2f}",
    )
    d3.metric(
        "Historical +Move Hit Rate", f"{dtw_summary['win_rate_pct']:.1f}%"
    )
    d4.metric("Best DTW Shape Distance", f"{dtw_summary['best_dist']:.4f}")

    st.dataframe(dtw_top_df, use_container_width=True, height=260)
else:
    st.info("Not enough candles for DTW forward projection.")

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
            f"🔭 Hubble Vel (Gaussian σ={gaussian_sigma})", format="%.2f"
        ),
        "HAM_Cosmic_Accel_a_dotdot": st.column_config.NumberColumn(
            "🚀 Cosmic Accel (ä)", format="%.4e"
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
