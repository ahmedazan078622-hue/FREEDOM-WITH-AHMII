import time
from datetime import datetime, timezone, timedelta
import pandas as pd
import requests

PKT = timezone(timedelta(hours=5))
BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"


def calc_rsi(close_series: pd.Series, period: int = 14) -> pd.Series:
    delta = close_series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, 1e-12)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def get_klines(symbol: str, interval: str, limit: int = 100) -> pd.DataFrame:
    r = requests.get(
        BINANCE_KLINES_URL,
        params={"symbol": symbol.upper(), "interval": interval, "limit": limit},
        timeout=10,
    )
    r.raise_for_status()
    rows = r.json()

    df = pd.DataFrame(
        rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore"
        ],
    )
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)

    df["rsi"] = calc_rsi(df["close"], 14)
    return df


def check_live_signal(symbol: str) -> dict | None:
    df_1h = get_klines(symbol, "1h", limit=100)
    df_30m = get_klines(symbol, "30m", limit=100)

    if len(df_1h) < 15 or len(df_30m) < 5:
        return None

    # Chalti hui (unclosed) 1H candle = index -1
    o_1h = float(df_1h["open"].iloc[-1])
    l_1h = float(df_1h["low"].iloc[-1])
    c_1h = float(df_1h["close"].iloc[-1])

    rsi_1h_prev = float(df_1h["rsi"].iloc[-2])
    rsi_1h_now = float(df_1h["rsi"].iloc[-1])

    rsi_30m_prev = float(df_30m["rsi"].iloc[-2])
    rsi_30m_now = float(df_30m["rsi"].iloc[-1])

    # 1. 1H RSI 25 se 40 ke darmiyan
    rsi_1h_in_range = 25.0 <= rsi_1h_now <= 40.0

    # 2. 30m RSI > 1H RSI aur 30m momentum positive (upar ja raha)
    rsi_30m_strong = (rsi_30m_now > rsi_1h_now) and (rsi_30m_now > rsi_30m_prev)

    # 3. Lower low + neeche se wick bounce upar ki taraf
    prev_low = float(df_1h["low"].iloc[-10:-1].min())
    lower_low_bounce = (l_1h < prev_low) and (c_1h > l_1h) and (l_1h < min(o_1h, c_1h))

    # 4. Bullish RSI divergence support (price lower low, RSI pichle low se upar)
    prev_rsi_low = float(df_1h["rsi"].iloc[-10:-1].min())
    rsi_up = (rsi_1h_now > prev_rsi_low) and (rsi_1h_now >= rsi_1h_prev)

    if rsi_1h_in_range and rsi_30m_strong and lower_low_bounce and rsi_up:
        return {
            "symbol": symbol.upper(),
            "type": "1H LIVE DIV",
            "price": c_1h,
            "rsi_1h": f"{rsi_1h_prev:.1f} -> {rsi_1h_now:.1f}",
            "rsi_30m": f"{rsi_30m_prev:.1f} -> {rsi_30m_now:.1f}",
            "lows": f"{prev_low} -> {l_1h}",
            "status": "LIVE CANDLE",
            "time_pkt": datetime.now(PKT).strftime("%H:%M:%S PKT"),
        }

    return None


def run_scanner(symbols: list[str], delay: float = 0.15) -> list[dict]:
    found = []
    for sym in symbols:
        try:
            res = check_live_signal(sym)
            if res:
                found.append(res)
        except Exception as e:
            print(f"Error on {sym}: {e}")
        time.sleep(delay)
    return found
