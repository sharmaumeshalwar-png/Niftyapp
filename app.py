import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier
import streamlit as st

st.set_page_config(
    page_title="BTC Sure-Signal Walk-Forward Tree Engine", layout="wide"
)
st.title("⚡ Bitcoin (BTC-USD) — Selective Tree Engine (+12H Est. Close)")
st.write(
    "🎯 **1-Hour Timeframe:** Walk-Forward Tree + Probability Abstention Gate |"
    " **Backtest Summary** | **Zero Future Leak** | **No Gaussian**"
)

# Sidebar Controls
st.sidebar.header("🔄 Engine & Confidence Controls")

forecast_horizon_hr = st.sidebar.slider(
    "⏳ Forward Horizon (Hours)",
    min_value=1,
    max_value=24,
    value=12,
    step=1,
)

move_threshold_pct = st.sidebar.slider(
    "📊 Move Threshold (%)",
    min_value=0.25,
    max_value=3.00,
    value=0.60,
    step=0.05,
    help="Minimum % move over horizon to classify Up/Down vs Flat.",
)

min_prob_threshold = st.sidebar.slider(
    "🔒 Minimum Sure Probability",
    min_value=0.50,
    max_value=0.95,
    value=0.75,
    step=0.05,
    help="Model outputs a signal & estimated close ONLY when probability >= this value.",
)

days_history = st.sidebar.slider(
    "🗓️ History Lookback Days",
    min_value=90,
    max_value=365,
    value=240,
    step=15,
)

if st.sidebar.button("⚡ Force Refresh Engine"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.success(
    "🛡️ **Future Leak:** STRICTLY BLOCKED\n\n"
    "🚫 **Gaussian Filter:** NOT USED\n\n"
    f"🔒 **Sure Gate:** p >= {min_prob_threshold:.2f}\n\n"
    f"⏳ **Horizon:** +{forecast_horizon_hr}H"
)


# =====================================================================
# CAUSAL FEATURES & WALK-FORWARD SELECTIVE TREE (NO GAUSSIAN, NO LEAK)
# =====================================================================
def build_causal_features(closes: np.ndarray) -> pd.DataFrame:
    s = pd.Series(np.asarray(closes, dtype=float).flatten())
    df_f = pd.DataFrame(index=s.index)

    for lag in [1, 2, 3, 6, 12, 24]:
        df_f[f"ret_{lag}h"] = s.pct_change(lag)

    pct1 = s.pct_change()
    df_f["vol_12h"] = pct1.rolling(12).std()
    df_f["vol_24h"] = pct1.rolling(24).std()

    ema12 = s.ewm(span=12, adjust=False).mean()
    ema36 = s.ewm(span=36, adjust=False).mean()
    sma24 = s.rolling(24).mean()

    df_f["ema_spread"] = (ema12 - ema36) / (ema36 + 1e-9)
    df_f["dist_sma24"] = (s - sma24) / (sma24 + 1e-9)

    return df_f.replace([np.inf, -np.inf], np.nan)


@st.cache_data(show_spinner=False)
def run_walk_forward_selective_tree(
    closes_tuple,
    horizon=12,
    move_thresh_pct=0.60,
    min_prob=0.75,
    train_window=600,
    retrain_every=48,
):
    """
    Strictly causal walk-forward tree classifier:
    - At candle `t`, training uses ONLY past indices `k` where `k + horizon <= t - horizon`
      so future candles are never leaked into training or feature generation.
    - Emits signal & 12H estimated close ONLY when max class probability >= `min_prob`.
    - Computes backtest hit rate on past rows where `t + horizon < n` (actual outcome known).
    """
    c = np.asarray(closes_tuple, dtype=float).flatten()
    n = len(c)

    est_close = np.full(n, np.nan, dtype=float)
    est_move_pct = np.full(n, np.nan, dtype=float)
    sure_prob = np.full(n, np.nan, dtype=float)
    signal_arr = ["SILENT (NOT SURE)"] * n
    pred_dir_arr = np.zeros(n, dtype=int)  # 1 = Up, -1 = Down, 0 = Flat / Silent

    min_start = max(250, train_window // 2 + horizon + 20)
    if n <= min_start + 10:
        backtest_stats = {
            "total_sure_signals": 0,
            "verified_signals": 0,
            "hits": 0,
            "hit_rate_pct": np.nan,
            "avg_realized_move_pct": np.nan,
        }
        return est_close, est_move_pct, sure_prob, signal_arr, pred_dir_arr, backtest_stats

    feats = build_causal_features(c)
    feat_cols = list(feats.columns)
    X_all = feats[feat_cols].to_numpy(dtype=float)

    # Realized forward return over `horizon` (known only for index `i` where `i + horizon < n`)
    realized_ret_pct = np.full(n, np.nan, dtype=float)
    realized_ret_pct[: n - horizon] = (
        (c[horizon:] - c[: n - horizon]) / c[: n - horizon]
    ) * 100.0

    labels = np.full(n, np.nan, dtype=float)
    valid_lbl = np.isfinite(realized_ret_pct)
    labels[valid_lbl] = np.where(
        realized_ret_pct[valid_lbl] > move_thresh_pct,
        1.0,
        np.where(realized_ret_pct[valid_lbl] < -move_thresh_pct, -1.0, 0.0),
    )

    model = None
    classes_arr = None

    for t in range(min_start, n):
        # Strictly past rows whose `horizon` outcome is ALREADY known before `t`
        max_train_end = t - horizon
        min_train_start = max(0, max_train_end - train_window)

        if max_train_end - min_train_start < 120:
            continue

        if model is None or ((t - min_start) % retrain_every == 0):
            sub_X = X_all[min_train_start:max_train_end]
            sub_y = labels[min_train_start:max_train_end]
            row_ok = np.all(np.isfinite(sub_X), axis=1) & np.isfinite(sub_y)
            if np.sum(row_ok) >= 120:
                clf = HistGradientBoostingClassifier(
                    max_depth=4,
                    learning_rate=0.05,
                    max_iter=100,
                    min_samples_leaf=20,
                    random_state=42,
                )
                clf.fit(sub_X[row_ok], sub_y[row_ok].astype(int))
                model = clf
                classes_arr = clf.classes_

        x_cur = X_all[t : t + 1]
        if model is None or not np.all(np.isfinite(x_cur)):
            continue

        probs = model.predict_proba(x_cur)[0]
        best_idx = int(np.argmax(probs))
        best_p = float(probs[best_idx])
        best_cls = int(classes_arr[best_idx])

        # Abstain unless sure enough (`best_p >= min_prob`)
        if best_p >= min_prob:
            sure_prob[t] = best_p
            if best_cls == 1:
                signal_arr[t] = f"🟢 SURE UP ({best_p * 100:.1f}%)"
                pred_dir_arr[t] = 1
                est_move_pct[t] = float(move_thresh_pct)
                est_close[t] = c[t] * (1.0 + move_thresh_pct / 100.0)
            elif best_cls == -1:
                signal_arr[t] = f"🔴 SURE DOWN ({best_p * 100:.1f}%)"
                pred_dir_arr[t] = -1
                est_move_pct[t] = float(-move_thresh_pct)
                est_close[t] = c[t] * (1.0 - move_thresh_pct / 100.0)
            else:
                signal_arr[t] = f"🟡 SURE FLAT ({best_p * 100:.1f}%)"
                pred_dir_arr[t] = 0
                est_move_pct[t] = 0.0
                est_close[t] = c[t]

    # Backtest evaluation on rows where `t + horizon < n` (no future leak)
    total_sure = 0
    verified = 0
    hits = 0
    realized_aligned = []

    for t in range(min_start, n):
        if np.isfinite(sure_prob[t]):
            total_sure += 1
            if (t + horizon) < n and np.isfinite(realized_ret_pct[t]):
                verified += 1
                r_ret = float(realized_ret_pct[t])
                d = int(pred_dir_arr[t])
                if d == 1 and r_ret > 0.0:
                    hits += 1
                    realized_aligned.append(r_ret)
                elif d == -1 and r_ret < 0.0:
                    hits += 1
                    realized_aligned.append(-r_ret)
                elif d == 0 and abs(r_ret) <= move_thresh_pct:
                    hits += 1
                    realized_aligned.append(abs(r_ret))
                else:
                    realized_aligned.append(
                        r_ret if d == 1 else (-r_ret if d == -1 else -abs(r_ret))
                    )

    hit_rate = (hits / verified * 100.0) if verified > 0 else np.nan
    avg_realized = (
        float(np.mean(realized_aligned)) if len(realized_aligned) > 0 else np.nan
    )

    backtest_stats = {
        "total_sure_signals": int(total_sure),
        "verified_signals": int(verified),
        "hits": int(hits),
        "hit_rate_pct": hit_rate,
        "avg_realized_move_pct": avg_realized,
    }

    return est_close, est_move_pct, sure_prob, signal_arr, pred_dir_arr, backtest_stats


# =====================================================================
# MARKET DATA FETCH ENGINE
# =====================================================================
@st.cache_data(ttl=1800)
def fetch_binance_1h(days_back=240):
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
def fetch_coinbase_1h(days_back=240):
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

    if len(candles) < 250:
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


def load_data(days_back):
    df_b = fetch_binance_1h(days_back=days_back)
    if df_b is not None:
        return df_b, "Binance REST API"
    df_c = fetch_coinbase_1h(days_back=days_back)
    if df_c is not None:
        return df_c, "Coinbase API (Fallback)"
    raise RuntimeError("Market data load nahi ho saka.")


try:
    with st.spinner("🔄 Running Walk-Forward Selective Tree & Backtest..."):
        df, source_used = load_data(days_history)
        df.sort_index(inplace=True)
        df = df[~df.index.duplicated(keep="first")]
        df = df.iloc[:-1]
        df.index = df.index.tz_convert("Asia/Kolkata")
except Exception as err:
    st.error(f"🚨 Data Load Issue: {err}")
    st.stop()

closes = np.asarray(df["Close"], dtype=float).flatten()
est_close, est_move_pct, sure_prob, signals, _, bt_stats = (
    run_walk_forward_selective_tree(
        closes_tuple=tuple(closes),
        horizon=forecast_horizon_hr,
        move_thresh_pct=move_threshold_pct,
        min_prob=min_prob_threshold,
        train_window=min(600, max(250, len(closes) // 2)),
        retrain_every=48,
    )
)

df["Sure_Signal"] = signals
df["Sure_Prob"] = sure_prob
df["Sure_Est_Close_12H"] = est_close
df["Sure_Est_Move_12H_Pct"] = est_move_pct

split_idx = int(len(df) * 0.5)
df_view = df.iloc[split_idx:].iloc[::-1].copy()

display_df = pd.DataFrame(
    {
        "Timestamp_IST": df_view.index.strftime("%Y-%m-%d %H:%M IST"),
        "Close": np.asarray(df_view["Close"], dtype=float),
        "Sure_Est_Close_12H": np.asarray(
            df_view["Sure_Est_Close_12H"], dtype=float
        ),
        "Sure_Est_Move_12H_Pct": np.asarray(
            df_view["Sure_Est_Move_12H_Pct"], dtype=float
        ),
        "Sure_Prob": np.asarray(df_view["Sure_Prob"], dtype=float),
        "Sure_Signal": df_view["Sure_Signal"].astype(str),
    }
).reset_index(drop=True)

latest = display_df.iloc[0]
latest_sure_val = (
    f"${float(latest['Sure_Est_Close_12H']):,.2f}"
    if np.isfinite(latest["Sure_Est_Close_12H"])
    else "SILENT (Not Sure)"
)

st.markdown(
    f"### 🔒 **LAST LOCKED CANDLE (IST):** `{latest['Timestamp_IST']}` ({source_used})"
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Locked Close ($)", f"${float(latest['Close']):,.2f}")
m2.metric(f"🔒 Sure Est Close (+{forecast_horizon_hr}H)", latest_sure_val)
m3.metric("Latest Signal", str(latest["Sure_Signal"]))
m4.metric(
    "Latest Sure Prob",
    f"{float(latest['Sure_Prob']) * 100:.1f}%"
    if np.isfinite(latest["Sure_Prob"])
    else "—",
)

st.divider()
st.subheader(f"📊 Backtest Summary (Walk-Forward, p >= {min_prob_threshold:.2f})")

b1, b2, b3, b4 = st.columns(4)
b1.metric("Total Sure Signals", f"{bt_stats['total_sure_signals']:,}")
b2.metric("Verified (+12H Known)", f"{bt_stats['verified_signals']:,}")
b3.metric("Backtest Hits", f"{bt_stats['hits']:,}")
b4.metric(
    "Backtest Hit Rate",
    f"{bt_stats['hit_rate_pct']:.1f}%"
    if np.isfinite(bt_stats["hit_rate_pct"])
    else "N/A",
)

st.divider()
st.subheader(f"📋 Per-Candle Signal & Estimated Close Table ({len(display_df):,} Rows)")

st.dataframe(
    display_df,
    column_config={
        "Timestamp_IST": st.column_config.TextColumn("Timestamp"),
        "Close": st.column_config.NumberColumn("Close Price ($)", format="$%.2f"),
        "Sure_Est_Close_12H": st.column_config.NumberColumn(
            f"Sure Est Close (+{forecast_horizon_hr}H)", format="$%.2f"
        ),
        "Sure_Est_Move_12H_Pct": st.column_config.NumberColumn(
            f"Est Move (+{forecast_horizon_hr}H %)", format="%.2f"
        ),
        "Sure_Prob": st.column_config.NumberColumn("Sure Prob", format="%.4f"),
        "Sure_Signal": st.column_config.TextColumn("Signal Status"),
    },
    use_container_width=True,
    height=600,
)
