import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier
import streamlit as st

st.set_page_config(
    page_title="BTC Kalman + Walk-Forward Tree Probabilities", layout="wide"
)
st.title("⚡ Bitcoin (BTC-USD) — Kalman + Walk-Forward Tree Engine")
st.write(
    "🎯 **1-Hour Timeframe:** Causal Kalman Base + Walk-Forward Tree |"
    " **All Probabilities Shown** | **Strict Gate** | **Zero Future Leak** | **No Gaussian**"
)

# Sidebar Controls
st.sidebar.header("🔄 Engine & Probability Controls")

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
    "🔒 Minimum Sure Probability Gate",
    min_value=0.40,
    max_value=0.95,
    value=0.75,
    step=0.05,
    help="Sure signal & estimated close appear ONLY when Max_Prob >= this gate. All probabilities still show on every row.",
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
    "⚡ **Base:** Kalman (HAM_Normal_Kalman + Close)\n\n"
    f"🔒 **Sure Gate:** p >= {min_prob_threshold:.2f}\n\n"
    f"⏳ **Horizon:** +{forecast_horizon_hr}H"
)


# =====================================================================
# STRICTLY CAUSAL KALMAN & HURST BASELINE (NO GAUSSIAN)
# =====================================================================
def apply_kalman_filter_custom(
    data_array, initial_p=50.0, q_val=0.0005, r_val=0.2
):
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


def compute_kalman_base_series(closes):
    c_arr = np.asarray(closes, dtype=float).flatten()
    hurst = calculate_rolling_hurst_vectorized(c_arr, window=30)
    kalman_price = apply_kalman_filter_custom(
        c_arr, initial_p=50.0, q_val=0.0005, r_val=0.2
    )
    kalman_mom = apply_kalman_filter_custom(
        c_arr - kalman_price, initial_p=0.50, q_val=0.001, r_val=0.1
    )
    ham_kalman = kalman_mom * (hurst * 2.0)
    ham_vel_kalman = apply_kalman_filter_custom(
        np.concatenate([[0.0], np.diff(ham_kalman)]),
        initial_p=0.50,
        q_val=0.00001,
        r_val=0.1,
    )
    return kalman_price, ham_kalman, ham_vel_kalman, hurst


def build_causal_kalman_features(closes, kalman_price, ham_kalman, ham_vel):
    c_s = pd.Series(np.asarray(closes, dtype=float).flatten())
    kp_s = pd.Series(np.asarray(kalman_price, dtype=float).flatten())
    hk_s = pd.Series(np.asarray(ham_kalman, dtype=float).flatten())
    hv_s = pd.Series(np.asarray(ham_vel, dtype=float).flatten())

    df_f = pd.DataFrame(index=c_s.index)
    for lag in [1, 2, 3, 6, 12]:
        df_f[f"c_ret_{lag}h"] = c_s.pct_change(lag)
        df_f[f"kp_ret_{lag}h"] = kp_s.pct_change(lag)
        df_f[f"hk_diff_{lag}h"] = hk_s.diff(lag)

    pct1 = c_s.pct_change()
    df_f["vol_12h"] = pct1.rolling(12).std()
    df_f["vol_24h"] = pct1.rolling(24).std()
    df_f["c_vs_kp"] = (c_s - kp_s) / (kp_s.abs() + 1e-9)
    df_f["hk_val"] = hk_s
    df_f["hv_val"] = hv_s
    df_f["hv_acc"] = hv_s.diff()

    return df_f.replace([np.inf, -np.inf], np.nan)


@st.cache_data(show_spinner=False)
def run_walk_forward_kalman_tree(
    closes_tuple,
    horizon=12,
    move_thresh_pct=0.60,
    min_prob=0.75,
    train_window=600,
    retrain_every=48,
):
    c = np.asarray(closes_tuple, dtype=float).flatten()
    n = len(c)

    kp_arr, hk_arr, hv_arr, hurst_arr = compute_kalman_base_series(c)

    prob_up = np.full(n, np.nan, dtype=float)
    prob_down = np.full(n, np.nan, dtype=float)
    prob_flat = np.full(n, np.nan, dtype=float)
    max_prob_arr = np.full(n, np.nan, dtype=float)

    est_close = np.full(n, np.nan, dtype=float)
    est_move_pct = np.full(n, np.nan, dtype=float)
    signal_arr = ["SILENT (NOT SURE)"] * n
    pred_dir_arr = np.zeros(n, dtype=int)

    min_start = max(250, train_window // 2 + horizon + 20)
    if n <= min_start + 10:
        bt_stats = {
            "total_sure_signals": 0,
            "verified_signals": 0,
            "hits": 0,
            "hit_rate_pct": np.nan,
        }
        return (
            kp_arr,
            hk_arr,
            hv_arr,
            hurst_arr,
            prob_up,
            prob_down,
            prob_flat,
            max_prob_arr,
            est_close,
            est_move_pct,
            signal_arr,
            bt_stats,
        )

    feats = build_causal_kalman_features(c, kp_arr, hk_arr, hv_arr)
    X_all = feats.to_numpy(dtype=float)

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
        p_map = {-1: 0.0, 0: 0.0, 1: 0.0}
        for cls_val, p_val in zip(classes_arr, probs):
            p_map[int(cls_val)] = float(p_val)

        p_u = p_map[1]
        p_d = p_map[-1]
        p_f = p_map[0]
        p_m = max(p_u, p_d, p_f)

        # Always store all probabilities on every evaluated row
        prob_up[t] = p_u
        prob_down[t] = p_d
        prob_flat[t] = p_f
        max_prob_arr[t] = p_m

        # Emit signal & estimated close only when max probability crosses threshold
        if p_m >= min_prob:
            if p_u >= p_d and p_u >= p_f:
                signal_arr[t] = f"🟢 SURE UP ({p_u * 100:.1f}%)"
                pred_dir_arr[t] = 1
                est_move_pct[t] = float(move_thresh_pct)
                est_close[t] = c[t] * (1.0 + move_thresh_pct / 100.0)
            elif p_d >= p_u and p_d >= p_f:
                signal_arr[t] = f"🔴 SURE DOWN ({p_d * 100:.1f}%)"
                pred_dir_arr[t] = -1
                est_move_pct[t] = float(-move_thresh_pct)
                est_close[t] = c[t] * (1.0 - move_thresh_pct / 100.0)
            else:
                signal_arr[t] = f"🟡 SURE FLAT ({p_f * 100:.1f}%)"
                pred_dir_arr[t] = 0
                est_move_pct[t] = 0.0
                est_close[t] = c[t]

    total_sure = 0
    verified = 0
    hits = 0

    for t in range(min_start, n):
        if np.isfinite(max_prob_arr[t]) and max_prob_arr[t] >= min_prob:
            total_sure += 1
            if (t + horizon) < n and np.isfinite(realized_ret_pct[t]):
                verified += 1
                r_ret = float(realized_ret_pct[t])
                d = int(pred_dir_arr[t])
                if d == 1 and r_ret > 0.0:
                    hits += 1
                elif d == -1 and r_ret < 0.0:
                    hits += 1
                elif d == 0 and abs(r_ret) <= move_thresh_pct:
                    hits += 1

    hit_rate = (hits / verified * 100.0) if verified > 0 else np.nan
    bt_stats = {
        "total_sure_signals": int(total_sure),
        "verified_signals": int(verified),
        "hits": int(hits),
        "hit_rate_pct": hit_rate,
    }

    return (
        kp_arr,
        hk_arr,
        hv_arr,
        hurst_arr,
        prob_up,
        prob_down,
        prob_flat,
        max_prob_arr,
        est_close,
        est_move_pct,
        signal_arr,
        bt_stats,
    )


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
    with st.spinner("🔄 Running Kalman Base + Walk-Forward Tree..."):
        df, source_used = load_data(days_history)
        df.sort_index(inplace=True)
        df = df[~df.index.duplicated(keep="first")]
        df = df.iloc[:-1]
        df.index = df.index.tz_convert("Asia/Kolkata")
except Exception as err:
    st.error(f"🚨 Data Load Issue: {err}")
    st.stop()

closes = np.asarray(df["Close"], dtype=float).flatten()
(
    kp_arr,
    hk_arr,
    hv_arr,
    hurst_arr,
    prob_up,
    prob_down,
    prob_flat,
    max_prob_arr,
    est_close,
    est_move_pct,
    signals,
    bt_stats,
) = run_walk_forward_kalman_tree(
    closes_tuple=tuple(closes),
    horizon=forecast_horizon_hr,
    move_thresh_pct=move_threshold_pct,
    min_prob=min_prob_threshold,
    train_window=min(600, max(250, len(closes) // 2)),
    retrain_every=48,
)

df["Kalman_Price"] = kp_arr
df["HAM_Normal_Kalman"] = hk_arr
df["HAM_Vel_Kalman"] = hv_arr
df["Hurst"] = hurst_arr
df["Prob_Up"] = prob_up
df["Prob_Down"] = prob_down
df["Prob_Flat"] = prob_flat
df["Max_Prob"] = max_prob_arr
df["Sure_Est_Close_12H"] = est_close
df["Sure_Est_Move_12H_Pct"] = est_move_pct
df["Sure_Signal"] = signals

split_idx = int(len(df) * 0.5)
df_view = df.iloc[split_idx:].iloc[::-1].copy()

display_df = pd.DataFrame(
    {
        "Timestamp_IST": df_view.index.strftime("%Y-%m-%d %H:%M IST"),
        "Close": np.asarray(df_view["Close"], dtype=float),
        "Kalman_Price": np.asarray(df_view["Kalman_Price"], dtype=float),
        "HAM_Normal_Kalman": np.asarray(df_view["HAM_Normal_Kalman"], dtype=float),
        "Prob_Up": np.asarray(df_view["Prob_Up"], dtype=float),
        "Prob_Down": np.asarray(df_view["Prob_Down"], dtype=float),
        "Prob_Flat": np.asarray(df_view["Prob_Flat"], dtype=float),
        "Max_Prob": np.asarray(df_view["Max_Prob"], dtype=float),
        "Sure_Est_Close_12H": np.asarray(
            df_view["Sure_Est_Close_12H"], dtype=float
        ),
        "Sure_Est_Move_12H_Pct": np.asarray(
            df_view["Sure_Est_Move_12H_Pct"], dtype=float
        ),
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
    "Max Prob (Latest)",
    f"{float(latest['Max_Prob']) * 100:.1f}%"
    if np.isfinite(latest["Max_Prob"])
    else "—",
)

st.divider()
st.subheader(
    f"📊 Backtest Summary (Walk-Forward, Kalman Base, Gate >= {min_prob_threshold:.2f})"
)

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
st.subheader(
    f"📋 Per-Candle Kalman, Probabilities & Estimated Close ({len(display_df):,} Rows)"
)

st.dataframe(
    display_df,
    column_config={
        "Timestamp_IST": st.column_config.TextColumn("Timestamp"),
        "Close": st.column_config.NumberColumn("Close Price ($)", format="$%.2f"),
        "Kalman_Price": st.column_config.NumberColumn(
            "Kalman Price ($)", format="$%.2f"
        ),
        "HAM_Normal_Kalman": st.column_config.NumberColumn(
            "HAM Normal (Kalman)", format="%.2f"
        ),
        "Prob_Up": st.column_config.NumberColumn("Prob Up", format="%.4f"),
        "Prob_Down": st.column_config.NumberColumn("Prob Down", format="%.4f"),
        "Prob_Flat": st.column_config.NumberColumn("Prob Flat", format="%.4f"),
        "Max_Prob": st.column_config.NumberColumn("Max Prob", format="%.4f"),
        "Sure_Est_Close_12H": st.column_config.NumberColumn(
            f"Sure Est Close (+{forecast_horizon_hr}H)", format="$%.2f"
        ),
        "Sure_Est_Move_12H_Pct": st.column_config.NumberColumn(
            f"Est Move (+{forecast_horizon_hr}H %)", format="%.2f"
        ),
        "Sure_Signal": st.column_config.TextColumn("Signal Status"),
    },
    use_container_width=True,
    height=600,
)
