import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="BTC Matrix Profile (Close + HAM Kalman)", layout="wide"
)
st.title("⚡ Bitcoin (BTC-USD) — Matrix Profile (Close + HAM Kalman)")
st.write(
    "🎯 **1-Hour Timeframe:** Matrix Profile Pattern Search on **Close + HAM_Normal (Kalman)** |"
    " **Zero Future Leak** | **No Gaussian**"
)

st.sidebar.header("🔄 Matrix Profile Controls")

mp_window = st.sidebar.slider(
    "📏 Pattern Subsequence Length (m Candles)",
    min_value=6,
    max_value=36,
    value=12,
    step=2,
)

forecast_horizon_hr = st.sidebar.slider(
    "⏳ Forward Horizon (Hours)",
    min_value=1,
    max_value=24,
    value=12,
    step=1,
)

days_history = st.sidebar.slider(
    "🗓️ History Lookback Days (~24H/day)",
    min_value=120,
    max_value=420,
    value=365,
    step=15,
)

if st.sidebar.button("⚡ Force Refresh Engine"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.success(
    "🛡️ **Future Leak:** STRICTLY BLOCKED\n\n"
    "🚫 **Gaussian Filter:** NOT USED\n\n"
    "📌 **Base Signals:** Close + HAM_Normal (Kalman)\n\n"
    f"📏 **Matrix Profile Window:** m={mp_window}\n\n"
    f"⏳ **Target Horizon:** +{forecast_horizon_hr}H"
)


# =====================================================================
# CAUSAL KALMAN & HURST BASELINE (NO GAUSSIAN)
# =====================================================================
def apply_kalman_filter_custom(data_array, initial_p=50.0, q_val=0.0005, r_val=0.2):
    arr = np.asarray(data_array, dtype=float).flatten()
    if len(arr) == 0:
        return np.array([])
    x, p = arr[0], float(initial_p)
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


def compute_ham_normal_kalman(closes):
    c_arr = np.asarray(closes, dtype=float).flatten()
    hurst = calculate_rolling_hurst_vectorized(c_arr, window=30)
    kalman_base = apply_kalman_filter_custom(
        c_arr, initial_p=50.0, q_val=0.0005, r_val=0.2
    )
    momentum = apply_kalman_filter_custom(
        c_arr - kalman_base, initial_p=0.50, q_val=0.001, r_val=0.1
    )
    return momentum * (hurst * 2.0)


# =====================================================================
# MATRIX PROFILE ON (CLOSE + HAM_NORMAL KALMAN) — STRICTLY CAUSAL
# =====================================================================
def compute_z_norm_windows(arr, m):
    x = np.asarray(arr, dtype=float).flatten()
    if len(x) < m:
        return np.empty((0, m), dtype=float), np.array([], dtype=bool)
    wins = np.lib.stride_tricks.sliding_window_view(x, m).astype(float)
    means = np.mean(wins, axis=1, keepdims=True)
    stds = np.std(wins, axis=1, keepdims=True)
    valid = (stds[:, 0] > 1e-9) & np.all(np.isfinite(wins), axis=1)
    z_wins = np.where(
        stds > 1e-9, (wins - means) / np.where(stds > 1e-9, stds, 1.0), 0.0
    )
    return z_wins, valid


def fast_mp_distance_profile(query_z, cand_z_block, m):
    if len(cand_z_block) == 0:
        return np.array([], dtype=float)
    dots = cand_z_block @ query_z
    sq_dist = np.maximum(0.0, 2.0 * m - 2.0 * dots)
    return np.sqrt(sq_dist) / np.sqrt(m)


@st.cache_data(show_spinner=False)
def run_mp_close_ham_kalman(
    closes, ham_kalman, m=12, horizon=12, top_k=5, eval_tail=4500
):
    closes = np.asarray(closes, dtype=float).flatten()
    ham_k = np.asarray(ham_kalman, dtype=float).flatten()
    n = len(closes)

    est_close = np.full(n, np.nan, dtype=float)
    est_pct = np.full(n, np.nan, dtype=float)
    best_dist_arr = np.full(n, np.nan, dtype=float)
    matched_idx_arr = np.full(n, -1, dtype=int)

    min_needed = m + horizon + 2
    if n <= min_needed:
        return est_close, est_pct, best_dist_arr, matched_idx_arr

    z_close, valid_c = compute_z_norm_windows(closes, m)
    z_ham, valid_h = compute_z_norm_windows(ham_k, m)
    valid_both = valid_c & valid_h

    start_end_idx = max(min_needed, n - eval_tail)

    for end_idx in range(start_end_idx, n):
        max_cand_end = end_idx - horizon
        if max_cand_end < m - 1:
            continue

        cur_k = end_idx - m + 1
        if not valid_both[cur_k]:
            continue

        max_cand_k = max_cand_end - m + 1
        cand_indices = np.arange(0, max_cand_k + 1)
        cand_indices = cand_indices[valid_both[cand_indices]]

        if len(cand_indices) == 0:
            continue

        d_c = fast_mp_distance_profile(z_close[cur_k], z_close[cand_indices], m)
        d_h = fast_mp_distance_profile(z_ham[cur_k], z_ham[cand_indices], m)
        dists = 0.50 * d_c + 0.50 * d_h

        cand_base_indices = cand_indices + (m - 1)
        fut_end_indices = cand_base_indices + horizon

        valid_fut = (fut_end_indices <= end_idx) & np.isfinite(dists)
        if not np.any(valid_fut):
            continue

        dists_f = dists[valid_fut]
        base_f = cand_base_indices[valid_fut]
        fut_f = fut_end_indices[valid_fut]

        rets_pct = ((closes[fut_f] - closes[base_f]) / closes[base_f]) * 100.0

        k_use = min(top_k, len(dists_f))
        order = np.argsort(dists_f)[:k_use]
        top_d = dists_f[order]
        top_r = rets_pct[order]

        weights = 1.0 / (1e-4 + top_d)
        weights = weights / np.sum(weights)

        w_ret = float(np.sum(weights * top_r))
        est_pct[end_idx] = w_ret
        est_close[end_idx] = closes[end_idx] * (1.0 + w_ret / 100.0)
        best_dist_arr[end_idx] = float(top_d[0])
        matched_idx_arr[end_idx] = int(base_f[order[0]])

    return est_close, est_pct, best_dist_arr, matched_idx_arr


# =====================================================================
# MARKET DATA FETCH ENGINE
# =====================================================================
@st.cache_data(ttl=1800)
def fetch_binance_1h_large(days_back=365):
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
                params={
                    "symbol": "BTCUSDT",
                    "interval": "1h",
                    "startTime": cur,
                    "limit": 1000,
                },
                headers=headers,
                timeout=6,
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

    if len(candles) < 500:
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
def fetch_coinbase_1h_large(days_back=365):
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
                timeout=6,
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

    if len(candles) < 300:
        return None

    df_raw = pd.DataFrame(
        candles, columns=["time", "Low", "High", "Open", "Close", "Volume"]
    )
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df_raw[c] = df_raw[c].astype(float)
    df_raw["Timestamp"] = pd.to_datetime(df_raw["time"], unit="s", utc=True)
    df_raw.set_index("Timestamp", inplace=True)
    df_raw.sort_index(ascending=True, inplace=True)
    return df_raw[["Open", "High", "Low", "Close", "Volume"]]


def load_large_history(days_back):
    df_b = fetch_binance_1h_large(days_back=days_back)
    if df_b is not None:
        return df_b, "Binance REST API"
    df_c = fetch_coinbase_1h_large(days_back=days_back)
    if df_c is not None:
        return df_c, "Coinbase API (Fallback)"
    raise RuntimeError("Market data load nahi ho saka.")


try:
    with st.spinner("🔄 Loading candles & running Matrix Profile on Close + HAM Kalman..."):
        df, source_used = load_large_history(days_history)
        df.sort_index(inplace=True)
        df = df[~df.index.duplicated(keep="first")]
        df = df.iloc[:-1]
        df.index = df.index.tz_convert("Asia/Kolkata")
except Exception as err:
    st.error(f"🚨 Data Load Issue: {err}")
    st.stop()

closes = np.asarray(df["Close"], dtype=float).flatten()
ham_kalman = compute_ham_normal_kalman(closes)
total_len = len(closes)

est_close, est_pct, best_dist, match_idx = run_mp_close_ham_kalman(
    closes=closes,
    ham_kalman=ham_kalman,
    m=mp_window,
    horizon=forecast_horizon_hr,
    top_k=5,
    eval_tail=min(4500, total_len),
)

ts_strings = df.index.strftime("%Y-%m-%d %H:%M IST").tolist()
matched_ts_col = [
    ts_strings[idx] if idx >= 0 else "—" for idx in match_idx
]

df["HAM_Normal_Kalman"] = ham_kalman
df["MP_Est_Close_12H"] = est_close
df["MP_Est_Move_12H_Pct"] = est_pct
df["MP_Best_Dist"] = best_dist
df["MP_Closest_Hist_Candle"] = matched_ts_col

split_idx = int(total_len * 0.5)
df_view = df.iloc[split_idx:].iloc[::-1].copy()

display_df = pd.DataFrame(
    {
        "Timestamp_IST": df_view.index.strftime("%Y-%m-%d %H:%M IST"),
        "Close": np.asarray(df_view["Close"], dtype=float),
        "HAM_Normal_Kalman": np.asarray(df_view["HAM_Normal_Kalman"], dtype=float),
        "MP_Est_Close_12H": np.asarray(df_view["MP_Est_Close_12H"], dtype=float),
        "MP_Est_Move_12H_Pct": np.asarray(df_view["MP_Est_Move_12H_Pct"], dtype=float),
        "MP_Best_Dist": np.asarray(df_view["MP_Best_Dist"], dtype=float),
        "MP_Closest_Hist_Candle": df_view["MP_Closest_Hist_Candle"].astype(str),
    }
).reset_index(drop=True)

latest = display_df.iloc[0]
valid_est = display_df.dropna(subset=["MP_Est_Close_12H"])
latest_est_str = (
    f"${float(valid_est['MP_Est_Close_12H'].iloc[0]):,.2f}"
    if len(valid_est) > 0
    else "N/A"
)
latest_est_time = (
    str(valid_est["Timestamp_IST"].iloc[0]) if len(valid_est) > 0 else "N/A"
)

st.markdown(
    f"### 🔒 **LAST LOCKED CANDLE (IST):** `{latest['Timestamp_IST']}` | "
    f"**Total Candles:** `{total_len:,}` ({source_used})"
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Locked Close ($)", f"${float(latest['Close']):,.2f}")
m2.metric(
    f"📏 MP Est Close (+{forecast_horizon_hr}H)",
    latest_est_str,
    help=f"Latest causal +{forecast_horizon_hr}H estimate (at {latest_est_time}).",
)
m3.metric("HAM Normal (Kalman)", f"{float(latest['HAM_Normal_Kalman']):.2f}")
m4.metric(
    "Closest Match Candle",
    str(valid_est["MP_Closest_Hist_Candle"].iloc[0])
    if len(valid_est) > 0
    else "—",
)

st.divider()
st.subheader(f"📋 Matrix Profile Table ({len(display_df):,} Rows)")

st.dataframe(
    display_df,
    column_config={
        "Timestamp_IST": st.column_config.TextColumn("Timestamp"),
        "Close": st.column_config.NumberColumn("Close Price ($)", format="$%.2f"),
        "HAM_Normal_Kalman": st.column_config.NumberColumn(
            "HAM Normal (Kalman)", format="%.2f"
        ),
        "MP_Est_Close_12H": st.column_config.NumberColumn(
            f"MP Est Close (+{forecast_horizon_hr}H)", format="$%.2f"
        ),
        "MP_Est_Move_12H_Pct": st.column_config.NumberColumn(
            f"MP Est Move (+{forecast_horizon_hr}H %)", format="%.2f"
        ),
        "MP_Best_Dist": st.column_config.NumberColumn(
            "Shape Distance", format="%.4f"
        ),
        "MP_Closest_Hist_Candle": st.column_config.TextColumn(
            "Matched Past Candle"
        ),
    },
    use_container_width=True,
    height=600,
)
