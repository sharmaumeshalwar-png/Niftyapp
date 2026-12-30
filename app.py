import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="HAM Kalman + SuperTrend + TRIX + ADX / DI + Solid_Score",
    layout="wide",
)
st.title("HAM Kalman + SuperTrend + TRIX + ADX / DI + Solid_Score")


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


def calculate_solid_score_causal(
    series: pd.Series,
    window: int = 20,
    clip_mult: float = 2.5,
    w_level: float = 0.70,
    w_vel: float = 0.30,
    deadband: float = 0.35,
):
    """Strictly causal MAD spike-clipped EMA7-EMA14 score and dead-band signal."""
    s = pd.Series(series, dtype=float)
    med = s.rolling(window, min_periods=5).median()
    mad = (s - med).abs().rolling(window, min_periods=5).median()
    scale = (1.4826 * mad).replace(0.0, np.nan).ffill().fillna(1.0)

    s_clean = med + np.clip(s - med, -clip_mult * scale, clip_mult * scale)
    s_clean = s_clean.fillna(s)

    ema7 = s_clean.ewm(span=7, adjust=False).mean()
    ema14 = s_clean.ewm(span=14, adjust=False).mean()
    spread_norm = ((ema7 - ema14) / scale).fillna(0.0)
    spread_vel = spread_norm.diff().fillna(0.0)

    solid_score = (w_level * spread_norm + w_vel * spread_vel).fillna(0.0)
    solid_signal = np.where(
        solid_score > deadband, 1, np.where(solid_score < -deadband, -1, 0)
    )
    return solid_score, pd.Series(solid_signal, index=s.index, dtype=int)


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
plus_di_ema_7 = plus_di_series.ewm(span=7, adjust=False).mean()
plus_di_ema_14 = plus_di_series.ewm(span=14, adjust=False).mean()
plus_di_ema7_minus_ema14 = plus_di_ema_7 - plus_di_ema_14
solid_score, solid_signal = calculate_solid_score_causal(plus_di_series)

out_df = pd.DataFrame(index=df.index)
out_df["Close"] = df["Close"]
out_df["Hurst"] = df["Hurst"]
out_df["HAM_Kalman"] = df["HAM_Kalman"]
out_df["SuperTrend"] = df["SuperTrend"]
out_df["TRIX"] = df["TRIX"]
out_df["ADX"] = adx_df["ADX"]
out_df["Plus_DI"] = plus_di_series
out_df["Plus_DI_Kalman_50"] = plus_di_kalman_50
out_df["Plus_DI_EMA_7"] = plus_di_ema_7
out_df["Plus_DI_EMA_14"] = plus_di_ema_14
out_df["Plus_DI_EMA7_Minus_EMA14"] = plus_di_ema7_minus_ema14
out_df["Solid_Score"] = solid_score
out_df["Solid_Signal"] = solid_signal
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

d1, d2, d3, d4, d5, d6, d7, d8 = st.columns(8)
d1.metric("ADX", f"{latest['ADX']:.4f}")
d2.metric("Plus_DI", f"{latest['Plus_DI']:.4f}")
d3.metric("Plus_DI_Kalman_50", f"{latest['Plus_DI_Kalman_50']:.4f}")
d4.metric("Plus_DI_EMA_7", f"{latest['Plus_DI_EMA_7']:.4f}")
d5.metric("Plus_DI_EMA_14", f"{latest['Plus_DI_EMA_14']:.4f}")
d6.metric("Plus_DI_EMA7_Minus_EMA14", f"{latest['Plus_DI_EMA7_Minus_EMA14']:.4f}")
d7.metric("Solid_Score", f"{latest['Solid_Score']:.4f}")
d8.metric("Solid_Signal", f"{int(latest['Solid_Signal'])}")

st.dataframe(out_df, use_container_width=True, height=650)
