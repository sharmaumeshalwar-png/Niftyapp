import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="EMA 7 vs EMA 7 New",
    layout="wide",
)
st.title("EMA 7 vs EMA 7 New")


def compute_ema_7_comparison(close_series: pd.Series, window_bars: int = 200) -> pd.DataFrame:
    """
    EMA_7: standard causal 7-period EMA on all closed bars.
    EMA_7_New: rolling-window 7-period EMA (drops oldest bar outside window on each new candle).
    Diff: EMA_7_New - EMA_7.
    """
    s = pd.Series(close_series, dtype=float)
    ema_7 = s.ewm(span=7, adjust=False).mean()

    ema_7_new = pd.Series(np.nan, index=s.index, dtype=float)
    vals = s.to_numpy()
    for i in range(window_bars - 1, len(vals)):
        chunk = pd.Series(vals[i - window_bars + 1 : i + 1])
        ema_7_new.iloc[i] = chunk.ewm(span=7, adjust=False).mean().iloc[-1]

    diff = ema_7_new - ema_7
    return pd.DataFrame(
        {
            "EMA_7": ema_7,
            "EMA_7_New": ema_7_new,
            "Diff": diff,
        },
        index=s.index,
    )


@st.cache_data(ttl=3600)
def fetch_binance_data(start_ts: int, end_ts: int):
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
    df_raw["Close"] = df_raw["Close"].astype(float)
    df_raw["Close_Time"] = pd.to_datetime(df_raw["CloseTime"], unit="ms", utc=True)
    df_raw.set_index("Close_Time", inplace=True)
    return df_raw[["Close"]]


@st.cache_data(ttl=3600)
def fetch_coinbase_data(start_dt: datetime, now_dt: datetime):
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
    df_raw["Close"] = df_raw["Close"].astype(float)
    df_raw["Close_Time"] = pd.to_datetime(df_raw["time"], unit="s", utc=True) + timedelta(hours=1)
    df_raw.set_index("Close_Time", inplace=True)
    df_raw.sort_index(ascending=True, inplace=True)
    return df_raw[["Close"]]


def get_robust_2year_hourly() -> pd.DataFrame:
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


window_bars = st.sidebar.slider("EMA_7_New Rolling Window (bars)", min_value=50, max_value=1000, value=200, step=50)

df = get_robust_2year_hourly()
df.sort_index(inplace=True)
df = df[~df.index.duplicated(keep="last")]
df = df.iloc[:-1]  # Closed candles only
df.index = df.index.tz_convert("Asia/Kolkata")

out_df = compute_ema_7_comparison(df["Close"], window_bars=window_bars)
out_df = out_df.iloc[::-1].copy()
out_df.index = out_df.index.strftime("%Y-%m-%d %H:%M IST")
out_df.index.name = "Close_Time"

latest = out_df.iloc[0]
c1, c2, c3 = st.columns(3)
c1.metric("EMA_7", f"{latest['EMA_7']:.4f}")
c2.metric("EMA_7_New", f"{latest['EMA_7_New']:.4f}")
c3.metric("Diff (New - Normal)", f"{latest['Diff']:.4f}")

st.dataframe(out_df[["EMA_7", "EMA_7_New", "Diff"]], use_container_width=True, height=650)
