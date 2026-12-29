import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="HAM Kalman + SuperTrend + TRIX + ADX / DI + Plus_DI VIDYA7-VIDYA14",
    layout="wide",
)
st.title("HAM Kalman + SuperTrend + TRIX + ADX / DI + Plus_DI VIDYA7-VIDYA14")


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


def calculate_supertrend_from_ham(
    ham_series: pd.Series, period: int = 10, multiplier: float = 3.0
) -> pd.Series:
    """Causal SuperTrend computed strictly from HAM_Kalman."""
    ham = pd.Series(ham_series, dtype=float).to_numpy()
    n = len(ham)
    if n == 0:
        return pd.Series(dtype=float)

    tr = np.zeros(n, dtype=float)
    tr[1:] = np.abs(np.diff(ham))
    atr = pd.Series(tr).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy()

    basic_upper = ham + multiplier * atr
    basic_lower = ham - multiplier * atr

    final_upper = np.empty(n, dtype=float)
    final_lower = np.empty(n, dtype=float)
    supertrend = np.empty(n, dtype=float)
    is_bull = np.empty(n, dtype=bool)

    final_upper[0] = basic_upper[0]
    final_lower[0] = basic_lower[0]
    is_bull[0] = ham[0] >= 0.0
    supertrend[0] = final_lower[0] if is_bull[0] else final_upper[0]

    for i in range(1, n):
        final_upper[i] = (
            basic_upper[i]
            if (basic_upper[i] < final_upper[i - 1] or ham[i - 1] > final_upper[i - 1])
            else final_upper[i - 1]
        )
        final_lower[i] = (
            basic_lower[i]
            if (basic_lower[i] > final_lower[i - 1] or ham[i - 1] < final_lower[i - 1])
            else final_lower[i - 1]
        )

        if is_bull[i - 1]:
            if ham[i] < final_lower[i]:
                is_bull[i] = False
                supertrend[i] = final_upper[i]
            else:
                is_bull[i] = True
                supertrend[i] = final_lower[i]
        else:
            if ham[i] > final_upper[i]:
                is_bull[i] = True
                supertrend[i] = final_lower[i]
            else:
                is_bull[i] = False
                supertrend[i] = final_upper[i]

    return pd.Series(supertrend, index=ham_series.index, dtype=float)


def calculate_trix_from_ham(ham_series: pd.Series, period: int = 15) -> pd.Series:
    """Causal TRIX computed strictly from HAM_Kalman via triple causal EMA."""
    s = pd.Series(ham_series, dtype=float)
    ema1 = s.ewm(span=period, adjust=False).mean()
    ema2 = ema1.ewm(span=period, adjust=False).mean()
    ema3 = ema2.ewm(span=period, adjust=False).mean()
    prev_ema3 = ema3.shift(1).replace(0.0, np.nan)
    return ((ema3 - prev_ema3) / prev_ema3) * 100.0


def calculate_adx_di_from_ham(ham_series: pd.Series, period: int = 14) -> pd.DataFrame:
    """Causal ADX, Plus_DI, Minus_DI, and DI_Diff computed strictly from HAM_Kalman."""
    s = pd.Series(ham_series, dtype=float)
    diff = s.diff().fillna(0.0)

    plus_dm = diff.where(diff > 0.0, 0.0)
    minus_dm = (-diff).where(diff < 0.0, 0.0)
    tr = diff.abs()

    alpha = 1.0 / period
    atr_smooth = tr.ewm(alpha=alpha, adjust=False).mean().replace(0.0, np.nan)
    plus_di = (100.0 * (plus_dm.ewm(alpha=alpha, adjust=False).mean() / atr_smooth)).fillna(0.0)
    minus_di = (100.0 * (minus_dm.ewm(alpha=alpha, adjust=False).mean() / atr_smooth)).fillna(0.0)
    di_diff = plus_di - minus_di

    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = (100.0 * ((plus_di - minus_di).abs() / di_sum)).fillna(0.0)
    adx = dx.ewm(alpha=alpha, adjust=False).mean().fillna(0.0)

    return pd.DataFrame(
        {
            "ADX": adx,
            "Plus_DI": plus_di,
            "Minus_DI": minus_di,
            "DI_Diff": di_diff,
        },
        index=s.index,
    )


def calculate_vidya_causal(
    series: pd.Series, period: int = 7, cmo_period: int = 9
) -> pd.Series:
    """Strictly causal VIDYA using past-only volatility index (no lookahead)."""
    s = pd.Series(series, dtype=float)
    if len(s) == 0:
        return pd.Series(dtype=float)

    delta = s.diff().fillna(0.0)
    up = delta.clip(lower=0.0).rolling(cmo_period, min_periods=1).sum()
    down = (-delta).clip(lower=0.0).rolling(cmo_period, min_periods=1).sum()
    denom = (up + down).replace(0.0, np.nan)
    vi = ((up - down).abs() / denom).fillna(0.0).clip(0.0, 1.0)

    alpha_base = 2.0 / (period + 1.0)
    vals = s.to_numpy()
    vis = vi.to_numpy()
    out = np.empty(len(vals), dtype=float)
    out[0] = vals[0]

    for i in range(1, len(vals)):
        k = alpha_base * vis[i]
        out[i] = k * vals[i] + (1.0 - k) * out[i - 1]

    return pd.Series(out, index=s.index, dtype=float)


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
        res = requests.get(endpoint, params=params, headers=headers, timeout=10).json()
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
        res = requests.get(endpoint, params=params, headers=headers, timeout=10).json()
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
        df = fetch_binance_data(int(start_dt.timestamp() * 1000), int(now.timestamp() * 1000))
        if df is not None and len(df) >= 5000:
            return df
    except Exception:
        pass
    df = fetch_coinbase_data(start_dt, now)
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
kalman_base = apply_kalman_filter_custom(close_arr, initial_p=50.0, q_val=0.0005, r_val=0.2)
momentum = apply_kalman_filter_custom(close_arr - kalman_base, initial_p=0.50, q_val=0.001, r_val=0.1)
ham_kalman = momentum * (hurst_arr * 2.0)

df["Hurst"] = hurst_arr
df["HAM_Kalman"] = ham_kalman
df["SuperTrend"] = calculate_supertrend_from_ham(
    df["HAM_Kalman"], period=10, multiplier=3.0
)
df["TRIX"] = calculate_trix_from_ham(df["HAM_Kalman"], period=15)

adx_df = calculate_adx_di_from_ham(df["HAM_Kalman"], period=14)
plus_di_kalman_50 = apply_kalman_filter_custom(
    adx_df["Plus_DI"].to_numpy(), initial_p=50.0, q_val=0.0005, r_val=0.2
)

plus_di_series = adx_df["Plus_DI"]
plus_di_vidya_7 = calculate_vidya_causal(plus_di_series, period=7, cmo_period=9)
plus_di_vidya_14 = calculate_vidya_causal(plus_di_series, period=14, cmo_period=9)
plus_di_vidya7_minus_vidya14 = plus_di_vidya_7 - plus_di_vidya_14

out_df = pd.DataFrame(index=df.index)
out_df["Close"] = df["Close"]
out_df["Hurst"] = df["Hurst"]
out_df["HAM_Kalman"] = df["HAM_Kalman"]
out_df["SuperTrend"] = df["SuperTrend"]
out_df["TRIX"] = df["TRIX"]
out_df["ADX"] = adx_df["ADX"]
out_df["Plus_DI"] = plus_di_series
out_df["Plus_DI_Kalman_50"] = plus_di_kalman_50
out_df["Plus_DI_VIDYA_7"] = plus_di_vidya_7
out_df["Plus_DI_VIDYA_14"] = plus_di_vidya_14
out_df["Plus_DI_VIDYA7_Minus_VIDYA14"] = plus_di_vidya7_minus_vidya14
out_df["Minus_DI"] = adx_df["Minus_DI"]
out_df["DI_Diff"] = adx_df["DI_Diff"]

out_df = out_df.iloc[::-1]
out_df.index = out_df.index.strftime("%Y-%m-%d %H:%M IST")

latest = out_df.iloc[0]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Close", f"{latest['Close']:.2f}")
c2.metric("Hurst", f"{latest['Hurst']:.4f}")
c3.metric("HAM_Kalman", f"{latest['HAM_Kalman']:.4f}")
c4.metric("SuperTrend", f"{latest['SuperTrend']:.4f}")
c5.metric("TRIX", f"{latest['TRIX']:.4f}")

d1, d2, d3, d4, d5, d6 = st.columns(6)
d1.metric("ADX", f"{latest['ADX']:.4f}")
d2.metric("Plus_DI", f"{latest['Plus_DI']:.4f}")
d3.metric("Plus_DI_Kalman_50", f"{latest['Plus_DI_Kalman_50']:.4f}")
d4.metric("Plus_DI_VIDYA7_Minus_VIDYA14", f"{latest['Plus_DI_VIDYA7_Minus_VIDYA14']:.4f}")
d5.metric("Minus_DI", f"{latest['Minus_DI']:.4f}")
d6.metric("DI_Diff", f"{latest['DI_Diff']:.4f}")

st.dataframe(out_df, use_container_width=True, height=650)
