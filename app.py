import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Plus DI - EMA 7 vs EMA 7 New",
    layout="wide",
)
st.title("Plus DI (+DI) - EMA 7 vs EMA 7 New")


def compute_plus_di(df_ohlc: pd.DataFrame, period: int = 14) -> pd.Series:
    """Strictly causal Wilder +DI (+DM / TR)."""
    high = df_ohlc["High"].astype(float)
    low = df_ohlc["Low"].astype(float)
    close = df_ohlc["Close"].astype(float)

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df_ohlc.index,
    )
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    alpha = 1.0 / period
    atr = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_di_smooth = plus_dm.ewm(alpha=alpha, adjust=False).mean()

    plus_di = 100.0 * (plus_di_smooth / atr.replace(0.0, np.nan))
    return plus_di.fillna(0.0)


def compute_ema_7_on_plus_di(plus_di_series: pd.Series) -> pd.DataFrame:
    """
    EMA_7: standard causal 7-period EMA on full closed-bar +DI.
    EMA_7_New: strictly last 7 closed +DI candles ka fresh 7-period EMA.
    Diff: EMA_7_New - EMA_7.
    """
    s = pd.Series(plus_di_series, dtype=float)
    ema_7 = s.ewm(span=7, adjust=False).mean()

    vals = s.to_numpy()
    ema_7_new = np.full(len(vals), np.nan, dtype=float)
    window = 7

    for i in range(window - 1, len(vals)):
        chunk = pd.Series(vals[i - window + 1 : i + 1])
        ema_7_new[i] = chunk.ewm(span=7, adjust=False).mean().iloc[-1]

    ema_7_new_s = pd.Series(ema_7_new, index=s.index)
    diff = ema_7_new_s - ema_7

    return pd.DataFrame(
        {
            "EMA_7": ema_7,
            "EMA_7_New": ema_7_new_s,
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
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df_raw[col] = df_raw[col].astype(float)
    df_raw["Close_Time"] = pd.to_datetime(df_raw["CloseTime"], unit="ms", utc=True)
    df_raw.set_index("Close_Time", inplace=True)
    return df_raw[["Open", "High", "Low", "Close", "Volume"]]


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
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df_raw[col] = df_raw[col].astype(float)
    df_raw["Close_Time"] = pd.to_datetime(df_raw["time"], unit="s", utc=True) + timedelta(hours=1)
    df_raw.set_index("Close_Time", inplace=True)
    df_raw.sort_index(ascending=True, inplace=True)
    return df_raw[["Open", "High", "Low", "Close", "Volume"]]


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


try:
    df = get_robust_2year_hourly()
except Exception as exc:
    st.error(f"Data fetch failed: {exc}")
    if st.button("Retry Fetch"):
        st.cache_data.clear()
        st.rerun()
    st.stop()

df.sort_index(inplace=True)
df = df[~df.index.duplicated(keep="last")]
df = df.iloc[:-1]  # Closed candles only
df.index = df.index.tz_convert("Asia/Kolkata")

plus_di = compute_plus_di(df, period=14)
ema_df = compute_ema_7_on_plus_di(plus_di)

out_df = pd.DataFrame(index=df.index)
out_df["Close"] = df["Close"].astype(float)
out_df["EMA_7"] = ema_df["EMA_7"]
out_df["EMA_7_New"] = ema_df["EMA_7_New"]
out_df["Diff"] = ema_df["Diff"]

out_df = out_df.iloc[::-1].copy()
out_df.index = out_df.index.strftime("%Y-%m-%d %H:%M IST")
out_df.index.name = "Close_Time"

latest = out_df.iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Close", f"{latest['Close']:.2f}")
c2.metric("EMA_7 (+DI)", f"{latest['EMA_7']:.4f}")
c3.metric("EMA_7_New (+DI)", f"{latest['EMA_7_New']:.4f}")
c4.metric("Diff (New - Normal)", f"{latest['Diff']:.4f}")

st.dataframe(out_df[["Close", "EMA_7", "EMA_7_New", "Diff"]], width="stretch", height=650)
