import time
from datetime import datetime, timezone, timedelta
import pandas as pd
import requests

PKT = timezone(timedelta(hours=5))


def compute_rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, 1e-12)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def fetch_klines(symbol: str, interval: str, limit: int = 120) -> pd.DataFrame:
    url = "https://api.binance.com/api/v3/klines"
    resp = requests.get(
        url,
        params={"symbol": symbol.upper(), "interval": interval, "limit": limit},
        timeout=10,
    )
    resp.raise_for_status()
    raw = resp.json()

    df = pd.DataFrame(
        raw,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)

    df["rsi"] = compute_rsi(df["close"], length=14)
    return df


def has_clean_support_trendline(df_1h: pd.DataFrame, lookback: int = 25) -> bool:
    """
    Ensures two recent swing lows form a clean rising/supporting slope
    without recent candle bodies piercing sharply below the projected line.
    """
    sub = df_1h.iloc[-(lookback + 1) : -1].reset_index(drop=True)
    if len(sub) < 10:
        return True

    lows = sub["low"].tolist()
    pivots = []
    for i in range(2, len(lows) - 2):
        if lows[i] <= lows[i - 1] and lows[i] <= lows[i - 2] and lows[i] <= lows[i + 1] and lows[i] <= lows[i + 2]:
            pivots.append((i, lows[i]))

    if len(pivots) < 2:
        return True

    (x1, y1), (x2, y2) = pivots[-2], pivots[-1]
    if x2 == x1 or y1 <= 0:
        return False

    slope = (y2 - y1) / (x2 - x1)
    curr_x = len(sub)
    proj_price = y2 + slope * (curr_x - x2)

    curr_body_low = min(float(df_1h["open"].iloc[-1]), float(df_1h["close"].iloc[-1]))
    return curr_body_low >= proj_price * 0.998


def evaluate_live_1h_divergence(symbol: str, min_bounce_pct: float = 0.15) -> dict | None:
    df_1h = fetch_klines(symbol, "1h", limit=120)
    df_30m = fetch_klines(symbol, "30m", limit=120)

    if len(df_1h) < 20 or len(df_30m) < 5:
        return None

    # Live/unclosed current 1H candle is index -1
    live_open = float(df_1h["open"].iloc[-1])
    live_low = float(df_1h["low"].iloc[-1])
    live_close = float(df_1h["close"].iloc[-1])

    rsi_1h_prev = float(df_1h["rsi"].iloc[-2])
    rsi_1h_now = float(df_1h["rsi"].iloc[-1])

    rsi_30m_prev = float(df_30m["rsi"].iloc[-2])
    rsi_30m_now = float(df_30m["rsi"].iloc[-1])

    # 1. 1H RSI strictly between 25 and 40
    if not (25.0 <= rsi_1h_now <= 40.0):
        return None

    # 2. Strict 30m RSI > 1H RSI and both rising
    if not (rsi_30m_now > rsi_1h_now and rsi_30m_now > rsi_30m_prev and rsi_1h_now > rsi_1h_prev):
        return None

    # 3. Current live candle makes a lower low + wick bounce upward
    prev_low = float(df_1h["low"].iloc[-11:-1].min())
    if not (live_low < prev_low):
        return None

    bounce_pct = ((live_close - live_low) / live_low) * 100.0 if live_low > 0 else 0.0
    has_wick = live_low < min(live_open, live_close)
    if not (has_wick and bounce_pct >= min_bounce_pct and live_close > live_low):
        return None

    # 4. Bullish divergence: Price makes lower low while 1H RSI makes higher low
    prev_rsi_low = float(df_1h["rsi"].iloc[-11:-1].min())
    if not (rsi_1h_now > prev_rsi_low):
        return None

    # 5. Clean trendline check
    if not has_clean_support_trendline(df_1h):
        return None

    return {
        "symbol": symbol.upper(),
        "type": "1H_LIVE_BULL_DIV",
        "price": live_close,
        "rsi_1h_prev": round(rsi_1h_prev, 1),
        "rsi_1h_now": round(rsi_1h_now, 1),
        "rsi_30m_now": round(rsi_30m_now, 1),
        "low_prev": prev_low,
        "low_now": live_low,
        "bounce_pct": round(bounce_pct, 2),
        "candle_state": "LIVE_UNCLOSED",
        "detected_pkt": datetime.now(PKT).strftime("%Y-%m-%d %I:%M:%S %p PKT"),
    }


def scan_spot_pairs(symbols: list[str], sleep_sec: float = 0.15) -> list[dict]:
    signals = []
    for sym in symbols:
        try:
            sig = evaluate_live_1h_divergence(sym)
            if sig:
                signals.append(sig)
        except Exception as exc:
            print(f"[WARN] {sym}: {exc}")
        time.sleep(sleep_sec)
    return signals
