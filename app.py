import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="BTC Kinematics State-Machine Engine", layout="wide"
)
st.title("⚡ Bitcoin (BTC-USD) Kinematics & Universe Expansion Engine")
st.write(
    "🎯 **1-Hour Timeframe Engine:** Continuous HAM Kinematics (Kalman Core) |"
    " **State-Machine Lock** | **Causal Hubble Expansion (No Gaussian)** | **Per-Candle DTW (+12H Est. Close)**"
)

st.sidebar.header("🔄 Live Engine Controls")

dtw_window = st.sidebar.slider(
    "📐 DTW Pattern Window (Candles)",
    min_value=6,
    max_value=24,
    value=12,
    step=2,
)

forecast_horizon_hr = st.sidebar.slider(
    "⏳ DTW Forward Horizon (Hours)",
    min_value=1,
    max_value=24,
    value=12,
    step=1,
)

if st.sidebar.button("⚡ Force Refresh Engine"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.success(
    "🛡️ **Leak Protection:** STRICT CAUSAL (Zero Future Leak)\n\n"
    "🔒 **State Lock Engine:** ACTIVE\n\n"
    "⚡ **Base HAM Core:** KALMAN FILTER ACTIVE\n\n"
    "🚫 **Gaussian Filter:** REMOVED\n\n"
    f"📐 **Per-Row DTW Matcher:** ACTIVE (Win={dtw_window}, +{forecast_horizon_hr}H)"
)


def apply_kalman_filter_custom(data_array, initial_p=0.50, q_val=0.0001, r_val=0.1):
    arr = np.asarray(data_array, dtype=float).flatten()
    if len(arr) == 0:
        return np.array([])
    x, p = arr[0], initial_p
    out = np.empty(len(arr), dtype=float)
    for i, z in enumerate(arr):
        p = p + q_val
        k = p / (p + r_val)
        x = x + k * (z - x)
        p = (1.0 - k) * p
        out[i] = x
    return out


def calculate_rolling_hurst_vectorized(price_series, window=30):
    arr = np.asarray(price_series, dtype=float).flatten()
    s = pd.Series(arr)
    log_ret = (
        np.log(s / s.shift(1))
        .replace([np.inf, -np.inf], 0.0)
        .fillna(0.0)
        .to_numpy()
    )
    hurst = np.full(len(arr), 0.5, dtype=float)
    if len(log_ret) < window:
        return hurst

    wins = np.lib.stride_tricks.sliding_window_view(log_ret, window_shape=window)
    means = np.mean(wins, axis=1, keepdims=True)
    cum_dev = np.cumsum(wins - means, axis=1)
    r_val = np.ptp(cum_dev, axis=1)
    s_val = np.std(wins, axis=1, ddof=1) + 1e-10
    rs = r_val / s_val
    valid = rs > 0
    h_calc = np.full(len(rs), 0.5, dtype=float)
    h_calc[valid] = np.log(rs[valid]) / np.log(window)
    hurst[window - 1 : window - 1 + len(h_calc)] = np.clip(h_calc, 0.0, 1.0)
    return hurst


def apply_heikin_ashi(df_in):
    op = np.asarray(df_in["Open"], dtype=float).flatten()
    hi = np.asarray(df_in["High"], dtype=float).flatten()
    lo = np.asarray(df_in["Low"], dtype=float).flatten()
    cl = np.asarray(df_in["Close"], dtype=float).flatten()

    ha_close = (op + hi + lo + cl) / 4.0
    ha_open = np.zeros(len(df_in), dtype=float)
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
    raw_vel = df["HAM_Diff_Kalman"].diff().fillna(0.0).to_numpy()
    df["HAM_Velocity"] = apply_kalman_filter_custom(
        raw_vel, initial_p=0.50, q_val=0.000001, r_val=0.1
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

        peak_drop = peak_val - (abs(peak_val) * reversal_threshold_pct + 1.0)
        trough_rise = trough_val + (abs(trough_val) * reversal_threshold_pct + 1.0)

        if current_state in ["🟡 INITIALIZING", "🟢 STRONG BULLISH TREND"]:
            if val < peak_drop:
                current_state = "🔴 STRONG BEARISH TREND (Rally Stopped)"
                trough_val = val
            else:
                current_state = "🟢 STRONG BULLISH TREND"
        else:
            if val > trough_rise:
                current_state = "🟢 STRONG BULLISH TREND"
                peak_val = val
            else:
                current_state = "🔴 STRONG BEARISH TREND (Rally Stopped)"
        states.append(current_state)

    df["Flip_Status"] = states
    return df


def calculate_dynamic_hints(df_in):
    df = df_in.copy()
    hints = []
    for h_diff in df["HAM_Diff_Kalman"]:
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


def z_normalize_rows(mat):
    means = np.mean(mat, axis=1, keepdims=True)
    stds = np.std(mat, axis=1, keepdims=True)
    return np.where(stds < 1e-9, 0.0, (mat - means) / stds)


def dtw_distance_1d(s1, s2):
    n, m = len(s1), len(s2)
    dp = np.full((n + 1, m + 1), np.inf, dtype=float)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        ai = s1[i - 1]
        for j in range(1, m + 1):
            cost = abs(ai - s2[j - 1])
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return dp[n, m] / max(n + m, 1)


@st.cache_data(show_spinner=False)
def compute_fast_causal_dtw(
    closes, ham_norm, ham_vel, start_eval_idx, window=12, horizon=12, lookback_pool=80, top_k=5
):
    closes = np.asarray(closes, dtype=float)
    ham_norm = np.asarray(ham_norm, dtype=float)
    ham_vel = np.asarray(ham_vel, dtype=float)
    n = len(closes)

    est_close = np.full(n, np.nan, dtype=float)
    est_pct = np.full(n, np.nan, dtype=float)

    min_needed = window + horizon + 2
    if n <= min_needed:
        return est_close, est_pct

    norm_c = z_normalize_rows(np.lib.stride_tricks.sliding_window_view(closes, window))
    norm_h = z_normalize_rows(np.lib.stride_tricks.sliding_window_view(ham_norm, window))
    norm_v = z_normalize_rows(np.lib.stride_tricks.sliding_window_view(ham_vel, window))

    begin_idx = max(min_needed, int(start_eval_idx))

    for end_idx in range(begin_idx, n):
        max_valid_end = end_idx - horizon
        min_valid_end = max(window - 1, max_valid_end - lookback_pool)
        if max_valid_end < min_valid_end:
            continue

        cur_k = end_idx - window + 1
        c_slice = norm_c[cur_k]
        h_slice = norm_h[cur_k]
        v_slice = norm_v[cur_k]

        k_start = min_valid_end - window + 1
        k_end = max_valid_end - window + 2

        euc = (
            0.40 * np.mean(np.abs(norm_c[k_start:k_end] - c_slice), axis=1)
            + 0.35 * np.mean(np.abs(norm_h[k_start:k_end] - h_slice), axis=1)
            + 0.25 * np.mean(np.abs(norm_v[k_start:k_end] - v_slice), axis=1)
        )

        shortlist = np.argsort(euc)[: min(12, len(euc))]
        dists = []
        rets = []

        for loc_i in shortlist:
            k_idx = k_start + loc_i
            cand_end = k_idx + window - 1
            fut_idx = cand_end + horizon
            if fut_idx > end_idx:
                continue

            d = (
                0.40 * dtw_distance_1d(c_slice, norm_c[k_idx])
                + 0.35 * dtw_distance_1d(h_slice, norm_h[k_idx])
                + 0.25 * dtw_distance_1d(v_slice, norm_v[k_idx])
            )
            ret_pct = ((closes[fut_idx] - closes[cand_end]) / closes[cand_end]) * 100.0
            dists.append(d)
            rets.append(ret_pct)

        if not dists:
            continue

        d_arr = np.asarray(dists, dtype=float)
        r_arr = np.asarray(rets, dtype=float)
        order = np.argsort(d_arr)[: min(top_k, len(d_arr))]
        w = 1.0 / (1.0 + d_arr[order])
        w = w / np.sum(w)

        w_ret = float(np.sum(w * r_arr[order]))
        est_pct[end_idx] = w_ret
        est_close[end_idx] = closes[end_idx] * (1.0 + w_ret / 100.0)

    return est_close, est_pct


@st.cache_data(ttl=1800)
def fetch_binance_1h(days_back=180):
    now = datetime.now(timezone.utc)
    start_dt = now - timedelta(days=days_back)
    start_ts = int(start_dt.timestamp() * 1000)
    end_ts = int(now.timestamp() * 1000)

    url = "https://api.binance.com/api/v3/klines"
    headers = {"User-Agent": "Mozilla/5.0"}
    candles = []
    cur = start_ts

    while cur < end_ts:
        try:
            r = requests.get(
                url,
                params={"symbol": "BTCUSDT", "interval": "1h", "startTime": cur, "limit": 1000},
                headers=headers,
                timeout=5,
            )
            if r.status_code != 200:
                break
            data = r.json()
            if not isinstance(data, list) or len(data) == 0:
                break
            candles.extend(data)
            nxt = data[-1][0] + 1
            if nxt <= cur:
                break
            cur = nxt
            time.sleep(0.01)
        except Exception:
            break

    if len(candles) < 300:
        return None

    cols = [
        "OpenTime", "Open", "High", "Low", "Close", "Volume",
        "CloseTime", "QuoteVolume", "Trades", "TakerBase", "TakerQuote", "Ignore",
    ]
    df_raw = pd.DataFrame(candles, columns=cols)
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df_raw[c] = df_raw[c].astype(float)
    df_raw["Timestamp"] = pd.to_datetime(df_raw["OpenTime"], unit="ms", utc=True)
    df_raw.set_index("Timestamp", inplace=True)
    return df_raw[["Open", "High", "Low", "Close", "Volume"]]


@st.cache_data(ttl=1800)
def fetch_coinbase_1h(days_back=180):
    now = datetime.now(timezone.utc)
    start_dt = now - timedelta(days=days_back)
    url = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
    headers = {"User-Agent": "Mozilla/5.0"}
    candles = []
    cur_end = now

    while cur_end > start_dt:
        cur_start = max(start_dt, cur_end - timedelta(hours=300))
        try:
            r = requests.get(
                url,
                params={
                    "granularity": 3600,
                    "start": cur_start.isoformat(),
                    "end": cur_end.isoformat(),
                },
                headers=headers,
                timeout=5,
            )
            if r.status_code != 200:
                break
            data = r.json()
            if isinstance(data, list) and len(data) > 0:
                candles.extend(data)
            else:
                break
            cur_end = cur_start
            time.sleep(0.02)
        except Exception:
            break

    if len(candles) < 200:
        return None

    df_raw = pd.DataFrame(candles, columns=["time", "Low", "High", "Open", "Close", "Volume"])
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df_raw[c] = df_raw[c].astype(float)
    df_raw["Timestamp"] = pd.to_datetime(df_raw["time"], unit="s", utc=True)
    df_raw.set_index("Timestamp", inplace=True)
    df_raw.sort_index(ascending=True, inplace=True)
    return df_raw[["Open", "High", "Low", "Close", "Volume"]]


def load_market_data():
    df_b = fetch_binance_1h(days_back=180)
    if df_b is not None:
        return df_b, "Binance REST API"
    df_c = fetch_coinbase_1h(days_back=180)
    if df_c is not None:
        return df_c, "Coinbase API (Fallback)"
    raise RuntimeError("Market APIs reachable nahi hain ya rate-limited hain.")


try:
    with st.spinner("🔄 Loading market data & running causal kinematics..."):
        df, source_used = load_market_data()
        df.sort_index(inplace=True)
        df = df[~df.index.duplicated(keep="first")]
        df = df.iloc[:-1]
        df.index = df.index.tz_convert("Asia/Kolkata")
except Exception as err:
    st.error(f"🚨 Data Load Issue: {err}")
    st.stop()

df = apply_heikin_ashi(df)

normal_close = np.asarray(df["Close"], dtype=float).flatten()
df["Hurst_Normal"] = calculate_rolling_hurst_vectorized(normal_close, window=30)
kalman_base_normal = apply_kalman_filter_custom(
    normal_close, initial_p=50.0, q_val=0.0005, r_val=0.2
)
momentum_normal = apply_kalman_filter_custom(
    normal_close - kalman_base_normal, initial_p=0.50, q_val=0.001, r_val=0.1
)
df["HAM_Normal"] = momentum_normal * (df["Hurst_Normal"].to_numpy() * 2.0)

H0_const = 70.0
Lambda_const = 1.1056e-52
c_speed = 299792458.0
G_const = 6.6743e-11

df["HAM_Expansion_a"] = np.abs(df["HAM_Normal"]) + 1.0
df["HAM_Hubble_Vel_v"] = H0_const * df["HAM_Expansion_a"].to_numpy()
df["HAM_Cosmic_Accel_a_dotdot"] = (
    ((Lambda_const * (c_speed**2)) / 3.0) - ((4.0 * np.pi * G_const) / 3.0)
) * df["HAM_Expansion_a"]

ha_close = np.asarray(df["HA_Close"], dtype=float).flatten()
df["Hurst_HA"] = calculate_rolling_hurst_vectorized(ha_close, window=30)
kalman_base_ha = apply_kalman_filter_custom(
    ha_close, initial_p=50.0, q_val=0.0005, r_val=0.2
)
momentum_ha = apply_kalman_filter_custom(
    ha_close - kalman_base_ha, initial_p=0.50, q_val=0.001, r_val=0.1
)
df["HAM_HeikinAshi"] = momentum_ha * (df["Hurst_HA"].to_numpy() * 2.0)

df["HAM_Diff_Raw"] = df["HAM_Normal"] - df["HAM_HeikinAshi"]
df["HAM_Diff_Kalman"] = apply_kalman_filter_custom(
    df["HAM_Diff_Raw"].to_numpy(), initial_p=0.50, q_val=0.0001, r_val=0.1
)

df = apply_hysteresis_state_machine(df, reversal_threshold_pct=0.20)
df = calculate_dynamic_hints(df)

total_candles = len(df)
split_idx = int(total_candles * 0.50)

est_close_arr, est_pct_arr = compute_fast_causal_dtw(
    tuple(normal_close),
    tuple(np.asarray(df["HAM_Normal"], dtype=float).flatten()),
    tuple(np.asarray(df["HAM_Velocity"], dtype=float).flatten()),
    start_eval_idx=split_idx,
    window=dtw_window,
    horizon=forecast_horizon_hr,
    lookback_pool=80,
    top_k=5,
)
df["DTW_Est_Close_12H"] = est_close_arr
df["DTW_Est_Move_12H_Pct"] = est_pct_arr

df_predict = df.iloc[split_idx:].copy()

clean_cols = [
    "Close",
    "DTW_Est_Close_12H",
    "DTW_Est_Move_12H_Pct",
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
        arr_clean = np.asarray(df_predict[col], dtype=float).flatten()
        arr_clean = np.where(np.isfinite(arr_clean), arr_clean, np.nan)
        display_df[col] = arr_clean
    else:
        display_df[col] = df_predict[col].astype(str)

display_df = display_df.iloc[::-1].copy()
display_df.insert(
    0, "Timestamp_IST", display_df.index.strftime("%Y-%m-%d %H:%M IST")
)
display_df = display_df.reset_index(drop=True)

latest_candle = display_df.iloc[0]
latest_time = latest_candle["Timestamp_IST"]

valid_est = display_df.dropna(subset=["DTW_Est_Close_12H"])
latest_est_val = (
    f"${float(valid_est['DTW_Est_Close_12H'].iloc[0]):,.2f}"
    if len(valid_est) > 0
    else "N/A"
)
latest_est_time = (
    str(valid_est["Timestamp_IST"].iloc[0]) if len(valid_est) > 0 else "N/A"
)

st.markdown(f"### 🔒 **LAST LOCKED CANDLE (IST):** `{latest_time}` ({source_used})")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Locked Close Price", f"${float(latest_candle['Close']):,.2f}")
c2.metric(
    f"📐 DTW Est Close (+{forecast_horizon_hr}H)",
    latest_est_val,
    help=f"Latest strictly causal +{forecast_horizon_hr}H close estimate (at {latest_est_time}).",
)
c3.metric("Base HAM Normal", f"{float(latest_candle['HAM_Normal']):.2f}")
c4.metric("🔭 Hubble Vel (Direct)", f"{float(latest_candle['HAM_Hubble_Vel_v']):.2f} km/s")
c5.metric("🚀 Cosmic Accel (ä)", f"{float(latest_candle['HAM_Cosmic_Accel_a_dotdot']):.4e}")

st.divider()
st.subheader(f"📋 Dynamic Kinematic Matrix ({len(display_df):,} Locked Candles)")

st.dataframe(
    display_df,
    column_config={
        "Timestamp_IST": st.column_config.TextColumn("Timestamp"),
        "Close": st.column_config.NumberColumn("Close Price ($)", format="$%.2f"),
        "DTW_Est_Close_12H": st.column_config.NumberColumn(
            f"DTW Est Close (+{forecast_horizon_hr}H)", format="$%.2f"
        ),
        "DTW_Est_Move_12H_Pct": st.column_config.NumberColumn(
            f"DTW Est Move (+{forecast_horizon_hr}H %)", format="%.2f"
        ),
        "HA_Close": st.column_config.NumberColumn("HA Close ($)", format="$%.2f"),
        "Hurst_Normal": st.column_config.NumberColumn("Hurst", format="%.2f"),
        "HAM_Normal": st.column_config.NumberColumn("Base HAM Normal (Kalman)", format="%.2f"),
        "HAM_Expansion_a": st.column_config.NumberColumn("Scale Factor a(t)", format="%.4f"),
        "HAM_Hubble_Vel_v": st.column_config.NumberColumn("Hubble Vel (No Gaussian)", format="%.2f"),
        "HAM_Cosmic_Accel_a_dotdot": st.column_config.NumberColumn("Cosmic Accel (ä)", format="%.4e"),
        "HAM_HeikinAshi": st.column_config.NumberColumn("HAM HA Signal (Kalman)", format="%.2f"),
        "HAM_Hint": st.column_config.TextColumn("HAM Hint Dynamic"),
        "HAM_Diff_Kalman": st.column_config.NumberColumn("HAM Diff (Kalman)", format="%.2f"),
        "HAM_Velocity": st.column_config.NumberColumn("Velocity (Kalman Q=1e-6)", format="%.4f"),
        "HAM_Acceleration": st.column_config.NumberColumn("Acceleration (Δ2)", format="%.4f"),
        "Flip_Status": st.column_config.TextColumn("Hysteresis Lock"),
    },
    use_container_width=True,
    height=600,
)
