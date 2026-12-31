import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="HAM Kalman + Fast HAM Diff + EMA7-EMA14",
    layout="wide",
)
st.title("HAM Kalman + Fast HAM Diff + EMA7-EMA14")


def apply_kalman_filter_custom(data_array, initial_p=0.50, q_val=0.0001, r_val=0.1):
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


def calculate_rolling_hurst_vectorized(price_series, window=30):
    arr = np.asarray(price_series, dtype=float).flatten()
    s = pd.Series(arr)
    log_returns = np.log(s / s.shift(1)).fillna(0.0).to_numpy()
    hurst_values = np.full(len(arr), 0.5)

    if len(log_returns) < window:
        return hurst_values

    windows = np.lib.stride_tricks.sliding_window_view(log_returns, window_shape=window)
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
        resp = requests.get(endpoint, params=params, headers=headers, timeout=10)
        resp.raise_for_status()
        res = resp.json()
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
        "OpenTime", "Open", "High", "Low", "Close", "Volume",
        "CloseTime", "QuoteVolume", "Trades", "TakerBase", "TakerQuote", "Ignore",
    ]
    df_raw = pd.DataFrame(all_candles, columns=cols)
    num_cols = ["Open", "High", "Low", "Close", "Volume"]
    df_raw[num_cols] = df_raw[num_cols].astype(float)
    df_raw["Timestamp"] = pd.to_datetime(df_raw["OpenTime"], unit="ms", utc=True)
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
        resp = requests.get(endpoint, params=params, headers=headers, timeout=10)
        resp.raise_for_status()
        res = resp.json()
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
    now_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_dt = now_hour - timedelta(days=730)
    try:
        df = fetch_binance_data(
            int(start_dt.timestamp() * 1000),
            int(now_hour.timestamp() * 1000),
        )
        if df is not None and len(df) >= 5000:
            return df
    except Exception:
        pass
    df = fetch_coinbase_data(start_dt, now_hour)
    if df is not None and len(df) >= 2000:
        return df
    raise ValueError("No candle data returned.")


df = get_robust_2year_hourly()
df.sort_index(inplace=True)
df = df[~df.index.duplicated(keep="first")]
df = df.iloc[:-1]
df.index = df.index.tz_convert("Asia/Kolkata")

close_arr = np.asarray(df["Close"], dtype=float).flatten()
hurst_arr = calculate_rolling_hurst_vectorized(close_arr, window=30)
hurst_fast_arr = calculate_rolling_hurst_vectorized(close_arr, window=15)

# Standard HAM & HAM_Kalman
kalman_base = apply_kalman_filter_custom(close_arr, initial_p=50.0, q_val=0.0005, r_val=0.2)
momentum = apply_kalman_filter_custom(close_arr - kalman_base, initial_p=0.50, q_val=0.001, r_val=0.1)
ham_raw = close_arr - kalman_base
ham_kalman = momentum * (hurst_arr * 2.0)

# 2x Fast HAM & HAM_Kalman_Fast (2x Q/R responsiveness ratio on base & momentum)
kalman_base_fast = apply_kalman_filter_custom(close_arr, initial_p=50.0, q_val=0.001, r_val=0.1)
momentum_fast = apply_kalman_filter_custom(close_arr - kalman_base_fast, initial_p=0.50, q_val=0.002, r_val=0.05)
ham_fast = close_arr - kalman_base_fast
ham_kalman_fast = momentum_fast * (hurst_fast_arr * 2.0)

# Differences (Fast - Standard)
ham_fast_minus_ham = ham_fast - ham_raw
ham_kalman_fast_minus_ham_kalman = ham_kalman_fast - ham_kalman

# EMA 7, EMA 14, and Diff on HAM_Kalman
ham_kalman_series = pd.Series(ham_kalman, index=df.index, dtype=float)
ham_kalman_ema_7 = ham_kalman_series.ewm(span=7, adjust=False).mean()
ham_kalman_ema_14 = ham_kalman_series.ewm(span=14, adjust=False).mean()
ham_kalman_ema7_minus_ema14 = ham_kalman_ema_7 - ham_kalman_ema_14

out_df = pd.DataFrame(index=df.index)
out_df["Close"] = df["Close"]
out_df["Hurst"] = hurst_arr
out_df["HAM"] = ham_raw
out_df["HAM_Fast"] = ham_fast
out_df["HAM_Fast_Minus_HAM"] = ham_fast_minus_ham
out_df["HAM_Kalman"] = ham_kalman
out_df["HAM_Kalman_Fast"] = ham_kalman_fast
out_df["HAM_Kalman_Fast_Minus_HAM_Kalman"] = ham_kalman_fast_minus_ham_kalman
out_df["HAM_Kalman_EMA_7"] = ham_kalman_ema_7
out_df["HAM_Kalman_EMA_14"] = ham_kalman_ema_14
out_df["HAM_Kalman_EMA7_Minus_EMA14"] = ham_kalman_ema7_minus_ema14

out_df = out_df.iloc[::-1]
out_df.index.name = "Time"
out_df.index = out_df.index.strftime("%Y-%m-%d %H:%M IST")

latest = out_df.iloc[0]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Close", f"{latest['Close']:.2f}")
c2.metric("Hurst", f"{latest['Hurst']:.4f}")
c3.metric("HAM", f"{latest['HAM']:.4f}")
c4.metric("HAM_Fast", f"{latest['HAM_Fast']:.4f}")
c5.metric("HAM_Fast_Minus_HAM", f"{latest['HAM_Fast_Minus_HAM']:.4f}")

e1, e2, e3, e4, e5 = st.columns(5)
e1.metric("HAM_Kalman", f"{latest['HAM_Kalman']:.4f}")
e2.metric("HAM_Kalman_Fast", f"{latest['HAM_Kalman_Fast']:.4f}")
e3.metric("HAM_Kalman_Fast_Minus_HAM_Kalman", f"{latest['HAM_Kalman_Fast_Minus_HAM_Kalman']:.4f}")
e4.metric("HAM_Kalman_EMA_7", f"{latest['HAM_Kalman_EMA_7']:.4f}")
e5.metric("HAM_Kalman_EMA7_Minus_EMA14", f"{latest['HAM_Kalman_EMA7_Minus_EMA14']:.4f}")

st.dataframe(out_df, width="stretch", height=650)
