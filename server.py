import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

# ==================== CONFIGURATION ====================
MARKET_TYPE = os.getenv("MARKET_TYPE", "SPOT").upper()
BASE_URL = (
    "https://fapi.binance.com"
    if MARKET_TYPE == "FUTURES"
    else "https://data-api.binance.vision"
)
SCAN_INTERVAL_SEC = int(os.getenv("SCAN_INTERVAL_SEC", "5"))
MAX_SYMBOLS = int(os.getenv("MAX_SYMBOLS", "0"))
MIN_QUOTE_VOLUME = float(os.getenv("MIN_QUOTE_VOLUME", "0"))
SCAN_WORKERS = int(os.getenv("SCAN_WORKERS", "4"))
SYMBOL_CACHE_TTL_SEC = int(os.getenv("SYMBOL_CACHE_TTL_SEC", "900"))
ALLOW_STOCK_BUSDT = os.getenv("ALLOW_STOCK_BUSDT", "false").lower() == "true"
PKT_TZ = timezone(timedelta(hours=5))

BLOCKED_BASES = {
    "RLUSD", "USDC", "FDUSD", "DAI", "USDE", "TUSD", "BUSD",
    "PYUSD", "USDP", "EUR", "GBP", "BRL", "AEUR", "EURI",
}
LEVERAGE_SUFFIX_RE = re.compile(r"(UP|DOWN|BULL|BEAR|\d+[LS])$", re.IGNORECASE)

app = FastAPI(title="Freedom With Ahmii - Triple Spot USDT Scanners")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_stop_div = threading.Event()
_stop_v1 = threading.Event()
_stop_pa = threading.Event()

_thread_div: Optional[threading.Thread] = None
_thread_v1: Optional[threading.Thread] = None
_thread_pa: Optional[threading.Thread] = None

_control_lock = threading.Lock()
_state_lock = threading.Lock()
_symbol_cache_lock = threading.Lock()

_cached_symbols: List[str] = []
_cached_symbols_ts: float = 0.0

_div_signals_map: Dict[str, Dict[str, Any]] = {}
_v1_signals_map: Dict[str, Dict[str, Any]] = {}
_pa_signals_map: Dict[str, Dict[str, Any]] = {}

_div_status: Dict[str, Any] = {
    "is_running": False,
    "last_scan_pkt": "Stopped (Click 'Start Divergence')",
    "scanned_pairs": 0,
    "total_pairs": 0,
    "total_signals": 0,
    "market": MARKET_TYPE,
}

_v1_status: Dict[str, Any] = {
    "is_running": False,
    "last_scan_pkt": "Stopped (Click 'Start Scanner V1')",
    "scanned_pairs": 0,
    "total_pairs": 0,
    "total_signals": 0,
    "market": MARKET_TYPE,
}

_pa_status: Dict[str, Any] = {
    "is_running": False,
    "last_scan_pkt": "Stopped (Click 'Start Price Action')",
    "scanned_pairs": 0,
    "total_pairs": 0,
    "total_signals": 0,
    "market": MARKET_TYPE,
}


def is_allowed_spot_usdt_symbol(symbol: str) -> bool:
    if not symbol or not symbol.endswith("USDT"):
        return False
    base = symbol[:-4].upper()
    if not base or base in BLOCKED_BASES:
        return False
    if LEVERAGE_SUFFIX_RE.search(base):
        return False
    if not ALLOW_STOCK_BUSDT and len(base) > 2 and base.endswith("B"):
        return False
    return True


def format_pkt_time(dt: datetime) -> str:
    return dt.astimezone(PKT_TZ).strftime("%Y-%m-%d %I:%M:%S %p PKT")


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def calculate_smoothed_heikin_ashi(df: pd.DataFrame, smooth_len: int = 6) -> pd.DataFrame:
    s_open = df["open"].ewm(span=smooth_len, adjust=False).mean()
    s_high = df["high"].ewm(span=smooth_len, adjust=False).mean()
    s_low = df["low"].ewm(span=smooth_len, adjust=False).mean()
    s_close = df["close"].ewm(span=smooth_len, adjust=False).mean()

    ha_close = (s_open + s_high + s_low + s_close) / 4.0

    o_arr = s_open.to_numpy(dtype=float)
    c_arr = ha_close.to_numpy(dtype=float)
    n = len(df)
    ha_open = np.zeros(n, dtype=float)
    if n > 0:
        ha_open[0] = (o_arr[0] + c_arr[0]) / 2.0
        for i in range(1, n):
            ha_open[i] = (ha_open[i - 1] + c_arr[i - 1]) / 2.0

    ha_open_s = pd.Series(ha_open, index=df.index)
    ha_close_s = pd.Series(c_arr, index=df.index)
    ha_high_s = pd.concat([s_high, ha_open_s, ha_close_s], axis=1).max(axis=1)
    ha_low_s = pd.concat([s_low, ha_open_s, ha_close_s], axis=1).min(axis=1)

    return pd.DataFrame(
        {
            "ha_open": ha_open_s,
            "ha_high": ha_high_s,
            "ha_low": ha_low_s,
            "ha_close": ha_close_s,
            "is_green": ha_close_s > ha_open_s,
        },
        index=df.index,
    )


def fetch_klines(
    session: requests.Session,
    symbol: str,
    interval: str,
    base_url: str,
    limit: int = 250,
) -> pd.DataFrame:
    endpoint = "/fapi/v1/klines" if "fapi." in base_url else "/api/v3/klines"
    url = f"{base_url}{endpoint}"
    resp = session.get(
        url,
        params={"symbol": symbol, "interval": interval, "limit": limit},
        timeout=12,
    )
    resp.raise_for_status()
    raw = resp.json()
    if not raw:
        return pd.DataFrame()

    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore"
    ]
    df = pd.DataFrame(raw, columns=cols)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def get_all_spot_usdt_symbols(session: requests.Session, base_url: str) -> List[str]:
    global _cached_symbols, _cached_symbols_ts
    now_ts = time.time()

    with _symbol_cache_lock:
        if _cached_symbols and (now_ts - _cached_symbols_ts) < SYMBOL_CACHE_TTL_SEC:
            return list(_cached_symbols)

    if "fapi." not in base_url:
        ex_resp = session.get(f"{base_url}/api/v3/exchangeInfo", timeout=20)
        ex_resp.raise_for_status()
        ex_data = ex_resp.json()
        symbols: List[str] = []
        for item in ex_data.get("symbols", []):
            sym = item.get("symbol", "")
            quote = item.get("quoteAsset", "")
            status = item.get("status", "")
            if status != "TRADING":
                continue
            if quote != "USDT" or not is_allowed_spot_usdt_symbol(sym):
                continue
            symbols.append(sym)

        symbols = sorted(set(symbols))
        if MAX_SYMBOLS > 0:
            symbols = symbols[:MAX_SYMBOLS]

        with _symbol_cache_lock:
            if symbols:
                _cached_symbols = list(symbols)
                _cached_symbols_ts = now_ts
        return symbols

    endpoint = "/fapi/v1/ticker/24hr"
    resp = session.get(f"{base_url}{endpoint}", timeout=15)
    resp.raise_for_status()
    tickers = resp.json()
    valid = []
    for t in tickers:
        sym = t.get("symbol", "")
        if not is_allowed_spot_usdt_symbol(sym):
            continue
        try:
            q_vol = float(t.get("quoteVolume", 0.0))
        except (ValueError, TypeError):
            q_vol = 0.0
        if q_vol >= MIN_QUOTE_VOLUME:
            valid.append((sym, q_vol))
    valid.sort(key=lambda x: x[1], reverse=True)
    names = [s[0] for s in valid]
    final_names = names[:MAX_SYMBOLS] if MAX_SYMBOLS > 0 else names

    with _symbol_cache_lock:
        if final_names:
            _cached_symbols = list(final_names)
            _cached_symbols_ts = now_ts
    return final_names


def _find_1h_divergence(
    df_1h: pd.DataFrame,
    df_30m: pd.DataFrame,
    min_bars: int = 3,
    max_bars: int = 60,
    rsi_min: float = 15.0,
    rsi_max: float = 40.0,
) -> Optional[Dict[str, Any]]:
    if df_1h is None or df_1h.empty or len(df_1h) < 210:
        return None
    if df_30m is None or df_30m.empty or len(df_30m) < 25:
        return None

    rsi_1h_s = calculate_rsi(df_1h["close"], 14)
    rsi_30m_s = calculate_rsi(df_30m["close"], 14)
    ema_200_s = df_1h["close"].ewm(span=200, adjust=False).mean()

    opens = df_1h["open"].to_numpy(dtype=float)
    lows = df_1h["low"].to_numpy(dtype=float)
    highs = df_1h["high"].to_numpy(dtype=float)
    closes = df_1h["close"].to_numpy(dtype=float)
    rsis = rsi_1h_s.to_numpy(dtype=float)
    ema200 = ema_200_s.to_numpy(dtype=float)

    # Current running (live) 1H candle
    live_idx = len(df_1h) - 1
    prev_bar_idx = len(df_1h) - 2

    live_rsi_1h = float(rsis[live_idx])
    prev_bar_rsi = float(rsis[prev_bar_idx])

    rsi_30m_now = float(rsi_30m_s.iloc[-1])
    rsi_30m_prev = float(rsi_30m_s.iloc[-2])

    if (
        np.isnan(live_rsi_1h)
        or np.isnan(prev_bar_rsi)
        or np.isnan(rsi_30m_now)
        or np.isnan(rsi_30m_prev)
    ):
        return None

    # 1H RSI range (15 - 40) aur current candle par RSI upar mud raha ho
    if not (rsi_min <= live_rsi_1h <= rsi_max):
        return None
    if not (live_rsi_1h > prev_bar_rsi):
        return None

    # 30m RSI confirmation: 30m RSI > 1H RSI aur upar ja raha ho
    if not (
        rsi_30m_now > live_rsi_1h
        and rsi_30m_prev > prev_bar_rsi
        and rsi_30m_now >= rsi_30m_prev
    ):
        return None

    curr_open = float(opens[live_idx])
    curr_low = float(lows[live_idx])
    curr_high = float(highs[live_idx])
    curr_close = float(closes[live_idx])
    curr_rsi = live_rsi_1h

    # Current candle wick bounce check:
    # Price ne low laga kar upar bounce kiya ho (lower wick bani ho aur close low se upar ho)
    candle_span = curr_high - curr_low
    lower_wick = min(curr_open, curr_close) - curr_low
    if candle_span <= 0 or curr_close <= curr_low:
        return None
    if lower_wick <= 0 or (lower_wick / candle_span) < 0.15:
        return None

    is_uptrend = curr_close > ema200[live_idx]
    start_idx = max(2, live_idx - max_bars)
    end_idx = live_idx - min_bars

    for prev_idx in range(end_idx, start_idx - 1, -1):
        if np.isnan(rsis[prev_idx]):
            continue

        # Pichla swing low pivot check
        if not (
            lows[prev_idx] <= lows[prev_idx - 1]
            and lows[prev_idx] <= lows[prev_idx - 2]
            and lows[prev_idx] < lows[prev_idx + 1]
            and lows[prev_idx] < lows[prev_idx + 2]
        ):
            continue

        prev_low = float(lows[prev_idx])
        prev_rsi = float(rsis[prev_idx])

        between_lows = lows[prev_idx + 1 : live_idx]
        between_rsis = rsis[prev_idx + 1 : live_idx]
        if len(between_lows) == 0:
            continue

        bar_diff = int(live_idx - prev_idx)

        # 1) REGULAR BULLISH DIVERGENCE (Live Current Candle):
        # Current candle ne Lower Low banaya + wick de kar upar ja rahi hai + RSI Higher Low bana kar upar ja raha hai
        price_drop_pct = (prev_low - curr_low) / prev_low
        rsi_gain = curr_rsi - prev_rsi
        clean_price_reg = float(np.min(between_lows)) > curr_low
        clean_rsi_reg = float(np.min(between_rsis)) >= (prev_rsi - 0.3)

        if clean_price_reg and clean_rsi_reg and price_drop_pct >= 0.002 and rsi_gain >= 1.5:
            return {
                "type": "REGULAR_BULLISH",
                "timeframe": "60",
                "price": f"{curr_close:.8f}".rstrip("0").rstrip("."),
                "rsi_now": f"{live_rsi_1h:.1f}",
                "rsi_bottom": f"{curr_rsi:.1f}",
                "rsi_prev": f"{prev_rsi:.1f}",
                "rsi_30m": f"{rsi_30m_now:.1f}",
                "low_now": f"{curr_low:.8f}".rstrip("0").rstrip("."),
                "low_prev": f"{prev_low:.8f}".rstrip("0").rstrip("."),
                "candles": bar_diff,
            }

        # 2) HIDDEN BULLISH DIVERGENCE (Live Current Candle in Uptrend):
        # Current candle ne Higher Low + wick bounce banaya aur RSI Lower Low bana kar upar mud gaya
        if is_uptrend and (25.0 <= curr_rsi <= rsi_max):
            price_higher_pct = (curr_low - prev_low) / prev_low
            rsi_drop = prev_rsi - curr_rsi
            clean_price_hid = float(np.min(between_lows)) >= prev_low
            clean_rsi_hid = float(np.max(between_rsis)) <= (prev_rsi + 0.3)

            if clean_price_hid and clean_rsi_hid and price_higher_pct >= 0.002 and rsi_drop >= 1.5:
                return {
                    "type": "HIDDEN_BULLISH",
                    "timeframe": "60",
                    "price": f"{curr_close:.8f}".rstrip("0").rstrip("."),
                    "rsi_now": f"{live_rsi_1h:.1f}",
                    "rsi_bottom": f"{curr_rsi:.1f}",
                    "rsi_prev": f"{prev_rsi:.1f}",
                    "rsi_30m": f"{rsi_30m_now:.1f}",
                    "low_now": f"{curr_low:.8f}".rstrip("0").rstrip("."),
                    "low_prev": f"{prev_low:.8f}".rstrip("0").rstrip("."),
                    "candles": bar_diff,
                }

    return None


def _find_scanner_v1(
    df_1d: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_30m: pd.DataFrame,
) -> Optional[Dict[str, Any]]:
    if df_1d is None or df_1d.empty or len(df_1d) < 210:
        return None
    if df_1h is None or df_1h.empty or len(df_1h) < 210:
        return None
    if df_30m is None or df_30m.empty or len(df_30m) < 25:
        return None

    # 1) Mazboot 1D Uptrend: Price > EMA 50 >= EMA 200 aur EMA 50 upar ja rahi ho
    ema_1d_50 = df_1d["close"].ewm(span=50, adjust=False).mean()
    ema_1d_200 = df_1d["close"].ewm(span=200, adjust=False).mean()

    close_1d = float(df_1d["close"].iloc[-1])
    ema50_1d_now = float(ema_1d_50.iloc[-1])
    ema50_1d_prev = float(ema_1d_50.iloc[-2])
    ema200_1d_now = float(ema_1d_200.iloc[-1])

    if ema50_1d_now <= 0 or ema200_1d_now <= 0:
        return None
    if not (
        close_1d > ema50_1d_now
        and ema50_1d_now >= ema200_1d_now
        and ema50_1d_now > ema50_1d_prev
    ):
        return None

    # 2) Mazboot 1H Uptrend: Price > EMA 50 >= EMA 200, EMA 50 ka slope upar, aur over-extended na ho
    ema_1h_50 = df_1h["close"].ewm(span=50, adjust=False).mean()
    ema_1h_200 = df_1h["close"].ewm(span=200, adjust=False).mean()

    close_1h = float(df_1h["close"].iloc[-1])
    ema50_1h_now = float(ema_1h_50.iloc[-1])
    ema50_1h_prev = float(ema_1h_50.iloc[-2])
    ema200_1h_now = float(ema_1h_200.iloc[-1])

    if ema50_1h_now <= 0 or ema200_1h_now <= 0:
        return None
    if not (
        close_1h > ema50_1h_now
        and ema50_1h_now >= ema200_1h_now
        and ema50_1h_now >= ema50_1h_prev
    ):
        return None

    dist_from_ema50_pct = (close_1h - ema50_1h_now) / ema50_1h_now
    if dist_from_ema50_pct > 0.12:
        return None

    # 3) 1H RSI (54 - 56) aur 1H Smoothed HA Green
    rsi_1h_s = calculate_rsi(df_1h["close"], 14)
    rsi_1h_now = float(rsi_1h_s.iloc[-1])
    rsi_1h_prev = float(rsi_1h_s.iloc[-2])

    if not (54.0 <= rsi_1h_now <= 56.0):
        return None

    ha_1h = calculate_smoothed_heikin_ashi(df_1h, smooth_len=6)
    ha_1h_green = bool(ha_1h["is_green"].iloc[-1])
    if not ha_1h_green:
        return None

    # 4) 30m RSI > 1H RSI aur 30m Smoothed HA Green
    rsi_30m_s = calculate_rsi(df_30m["close"], 14)
    rsi_30m_now = float(rsi_30m_s.iloc[-1])
    ha_30m = calculate_smoothed_heikin_ashi(df_30m, smooth_len=6)
    ha_30m_green = bool(ha_30m["is_green"].iloc[-1])

    if np.isnan(rsi_1h_now) or np.isnan(rsi_30m_now):
        return None

    if not (rsi_30m_now > rsi_1h_now and ha_30m_green):
        return None

    low_prev_1h = float(df_1h["low"].iloc[-2])
    low_now_1h = float(df_1h["low"].iloc[-1])

    return {
        "type": "SCANNER_V1",
        "timeframe": "60",
        "price": f"{close_1h:.8f}".rstrip("0").rstrip("."),
        "rsi_now": f"{rsi_1h_now:.1f}",
        "rsi_bottom": f"{rsi_1h_now:.1f}",
        "rsi_prev": f"{rsi_1h_prev:.1f}",
        "rsi_30m": f"{rsi_30m_now:.1f}",
        "low_now": f"{low_now_1h:.8f}".rstrip("0").rstrip("."),
        "low_prev": f"{low_prev_1h:.8f}".rstrip("0").rstrip("."),
        "candles": 1,
    }


def _find_price_action(
    df_1h: pd.DataFrame,
    df_30m: pd.DataFrame,
) -> Optional[Dict[str, Any]]:
    if df_1h is None or df_1h.empty or len(df_1h) < 60:
        return None
    if df_30m is None or df_30m.empty or len(df_30m) < 25:
        return None

    rsi_1h_s = calculate_rsi(df_1h["close"], 14)
    rsi_30m_s = calculate_rsi(df_30m["close"], 14)
    ema50_1h_s = df_1h["close"].ewm(span=50, adjust=False).mean()

    rsi_1h_now = float(rsi_1h_s.iloc[-1])
    rsi_1h_prev = float(rsi_1h_s.iloc[-2])
    rsi_30m_now = float(rsi_30m_s.iloc[-1])
    rsi_30m_prev = float(rsi_30m_s.iloc[-2])

    if (
        np.isnan(rsi_1h_now)
        or np.isnan(rsi_1h_prev)
        or np.isnan(rsi_30m_now)
        or np.isnan(rsi_30m_prev)
    ):
        return None

    if not (
        rsi_30m_now > rsi_1h_now
        and rsi_30m_prev > rsi_1h_prev
        and rsi_30m_now >= rsi_30m_prev
    ):
        return None

    if not (rsi_1h_now > rsi_1h_prev):
        return None

    low_now = float(df_1h["low"].iloc[-1])
    close_now = float(df_1h["close"].iloc[-1])
    low_prev = float(df_1h["low"].iloc[-2])
    ema50_now = float(ema50_1h_s.iloc[-1])
    ema50_prev = float(ema50_1h_s.iloc[-2])

    if not (close_now > low_now) or ema50_now <= 0:
        return None

    recent_highs = df_1h["high"].iloc[-21:-1].to_numpy(dtype=float)
    recent_lows = df_1h["low"].iloc[-21:-1].to_numpy(dtype=float)
    range_pct = (float(np.max(recent_highs)) - float(np.min(recent_lows))) / max(close_now, 1e-9)
    ema_dist_pct = abs(close_now - ema50_now) / ema50_now
    is_sideways = (range_pct <= 0.08) and (ema_dist_pct <= 0.035)
    is_uptrend = (close_now > ema50_now) and (ema50_now >= ema50_prev)

    signal_type: Optional[str] = None
    if is_sideways and (25.0 <= rsi_1h_now <= 40.0):
        signal_type = "PA_SIDEWAYS"
    elif is_uptrend and (30.0 <= rsi_1h_now <= 40.0):
        signal_type = "PA_UPTREND"

    if not signal_type:
        return None

    return {
        "type": signal_type,
        "timeframe": "60",
        "price": f"{close_now:.8f}".rstrip("0").rstrip("."),
        "rsi_now": f"{rsi_1h_now:.1f}",
        "rsi_bottom": f"{rsi_1h_now:.1f}",
        "rsi_prev": f"{rsi_1h_prev:.1f}",
        "rsi_30m": f"{rsi_30m_now:.1f}",
        "low_now": f"{low_now:.8f}".rstrip("0").rstrip("."),
        "low_prev": f"{low_prev:.8f}".rstrip("0").rstrip("."),
        "candles": 1,
    }


def _scan_div_one_symbol(symbol: str, base_url: str) -> Optional[Dict[str, Any]]:
    if _stop_div.is_set() or not is_allowed_spot_usdt_symbol(symbol):
        return None
    session = requests.Session()
    session.headers.update({"User-Agent": "FreedomWithAhmiiScanner/1.0"})
    try:
        df_1h = fetch_klines(session, symbol, "1h", base_url, limit=250)
        time.sleep(0.05)
        df_30m = fetch_klines(session, symbol, "30m", base_url, limit=100)
        sig = _find_1h_divergence(df_1h, df_30m)
        if not sig:
            return None
        now_dt = datetime.now(timezone.utc)
        sig["symbol"] = symbol
        sig["market"] = MARKET_TYPE
        sig["detected_at"] = format_pkt_time(now_dt)
        sig["created_ts"] = now_dt.timestamp()
        return sig
    except Exception:
        return None
    finally:
        session.close()


def _scan_v1_one_symbol(symbol: str, base_url: str) -> Optional[Dict[str, Any]]:
    if _stop_v1.is_set() or not is_allowed_spot_usdt_symbol(symbol):
        return None
    session = requests.Session()
    session.headers.update({"User-Agent": "FreedomWithAhmiiScanner/1.0"})
    try:
        df_1d = fetch_klines(session, symbol, "1d", base_url, limit=250)
        time.sleep(0.05)
        df_1h = fetch_klines(session, symbol, "1h", base_url, limit=250)
        time.sleep(0.05)
        df_30m = fetch_klines(session, symbol, "30m", base_url, limit=100)
        sig = _find_scanner_v1(df_1d, df_1h, df_30m)
        if not sig:
            return None
        now_dt = datetime.now(timezone.utc)
        sig["symbol"] = symbol
        sig["market"] = MARKET_TYPE
        sig["detected_at"] = format_pkt_time(now_dt)
        sig["created_ts"] = now_dt.timestamp()
        return sig
    except Exception:
        return None
    finally:
        session.close()


def _scan_pa_one_symbol(symbol: str, base_url: str) -> Optional[Dict[str, Any]]:
    if _stop_pa.is_set() or not is_allowed_spot_usdt_symbol(symbol):
        return None
    session = requests.Session()
    session.headers.update({"User-Agent": "FreedomWithAhmiiScanner/1.0"})
    try:
        df_1h = fetch_klines(session, symbol, "1h", base_url, limit=100)
        time.sleep(0.05)
        df_30m = fetch_klines(session, symbol, "30m", base_url, limit=100)
        sig = _find_price_action(df_1h, df_30m)
        if not sig:
            return None
        now_dt = datetime.now(timezone.utc)
        sig["symbol"] = symbol
        sig["market"] = MARKET_TYPE
        sig["detected_at"] = format_pkt_time(now_dt)
        sig["created_ts"] = now_dt.timestamp()
        return sig
    except Exception:
        return None
    finally:
        session.close()


def _div_loop() -> None:
    setup_session = requests.Session()
    setup_session.headers.update({"User-Agent": "FreedomWithAhmiiScanner/1.0"})

    while not _stop_div.is_set():
        try:
            symbols = get_all_spot_usdt_symbols(setup_session, BASE_URL)
            with _state_lock:
                _div_status["total_pairs"] = len(symbols)
                _div_status["scanned_pairs"] = 0
                _div_status["last_scan_pkt"] = f"Scanning {len(symbols)} Spot USDT pairs..."

            completed_count = 0
            with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as executor:
                futures = {
                    executor.submit(_scan_div_one_symbol, sym, BASE_URL): sym
                    for sym in symbols
                }
                for fut in as_completed(futures):
                    if _stop_div.is_set():
                        break
                    res = fut.result()
                    if res:
                        key = f"{res['symbol']}:{res['type']}"
                        with _state_lock:
                            _div_signals_map[key] = res
                            _div_status["total_signals"] = len(_div_signals_map)
                    completed_count += 1
                    if completed_count % 10 == 0 or completed_count == len(symbols):
                        with _state_lock:
                            _div_status["scanned_pairs"] = completed_count
                            _div_status["total_signals"] = len(_div_signals_map)
                    time.sleep(0.08)

            if not _stop_div.is_set():
                now_pkt = format_pkt_time(datetime.now(timezone.utc))
                with _state_lock:
                    _div_status["last_scan_pkt"] = f"Cycle done ({now_pkt}) — waiting {SCAN_INTERVAL_SEC}s..."
                    _div_status["scanned_pairs"] = len(symbols)
                    _div_status["total_pairs"] = len(symbols)
                    _div_status["total_signals"] = len(_div_signals_map)

        except Exception as exc:
            with _state_lock:
                _div_status["last_scan_pkt"] = f"Error: {exc}"

        if SCAN_INTERVAL_SEC > 0 and not _stop_div.is_set():
            _stop_div.wait(SCAN_INTERVAL_SEC)

    setup_session.close()
    with _state_lock:
        _div_status["is_running"] = False
        _div_status["last_scan_pkt"] = "Stopped"


def _v1_loop() -> None:
    setup_session = requests.Session()
    setup_session.headers.update({"User-Agent": "FreedomWithAhmiiScanner/1.0"})

    while not _stop_v1.is_set():
        try:
            symbols = get_all_spot_usdt_symbols(setup_session, BASE_URL)
            with _state_lock:
                _v1_status["total_pairs"] = len(symbols)
                _v1_status["scanned_pairs"] = 0
                _v1_status["last_scan_pkt"] = f"Scanning {len(symbols)} Spot USDT pairs..."

            completed_count = 0
            with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as executor:
                futures = {
                    executor.submit(_scan_v1_one_symbol, sym, BASE_URL): sym
                    for sym in symbols
                }
                for fut in as_completed(futures):
                    if _stop_v1.is_set():
                        break
                    res = fut.result()
                    if res:
                        key = f"{res['symbol']}:{res['type']}"
                        with _state_lock:
                            _v1_signals_map[key] = res
                            _v1_status["total_signals"] = len(_v1_signals_map)
                    completed_count += 1
                    if completed_count % 10 == 0 or completed_count == len(symbols):
                        with _state_lock:
                            _v1_status["scanned_pairs"] = completed_count
                            _v1_status["total_signals"] = len(_v1_signals_map)
                    time.sleep(0.08)

            if not _stop_v1.is_set():
                now_pkt = format_pkt_time(datetime.now(timezone.utc))
                with _state_lock:
                    _v1_status["last_scan_pkt"] = f"Cycle done ({now_pkt}) — waiting {SCAN_INTERVAL_SEC}s..."
                    _v1_status["scanned_pairs"] = len(symbols)
                    _v1_status["total_pairs"] = len(symbols)
                    _v1_status["total_signals"] = len(_v1_signals_map)

        except Exception as exc:
            with _state_lock:
                _v1_status["last_scan_pkt"] = f"Error: {exc}"

        if SCAN_INTERVAL_SEC > 0 and not _stop_v1.is_set():
            _stop_v1.wait(SCAN_INTERVAL_SEC)

    setup_session.close()
    with _state_lock:
        _v1_status["is_running"] = False
        _v1_status["last_scan_pkt"] = "Stopped"


def _pa_loop() -> None:
    setup_session = requests.Session()
    setup_session.headers.update({"User-Agent": "FreedomWithAhmiiScanner/1.0"})

    while not _stop_pa.is_set():
        try:
            symbols = get_all_spot_usdt_symbols(setup_session, BASE_URL)
            with _state_lock:
                _pa_status["total_pairs"] = len(symbols)
                _pa_status["scanned_pairs"] = 0
                _pa_status["last_scan_pkt"] = f"Scanning {len(symbols)} Spot USDT pairs..."

            completed_count = 0
            with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as executor:
                futures = {
                    executor.submit(_scan_pa_one_symbol, sym, BASE_URL): sym
                    for sym in symbols
                }
                for fut in as_completed(futures):
                    if _stop_pa.is_set():
                        break
                    res = fut.result()
                    if res:
                        key = f"{res['symbol']}:{res['type']}"
                        with _state_lock:
                            _pa_signals_map[key] = res
                            _pa_status["total_signals"] = len(_pa_signals_map)
                    completed_count += 1
                    if completed_count % 10 == 0 or completed_count == len(symbols):
                        with _state_lock:
                            _pa_status["scanned_pairs"] = completed_count
                            _pa_status["total_signals"] = len(_pa_signals_map)
                    time.sleep(0.08)

            if not _stop_pa.is_set():
                now_pkt = format_pkt_time(datetime.now(timezone.utc))
                with _state_lock:
                    _pa_status["last_scan_pkt"] = f"Cycle done ({now_pkt}) — waiting {SCAN_INTERVAL_SEC}s..."
                    _pa_status["scanned_pairs"] = len(symbols)
                    _pa_status["total_pairs"] = len(symbols)
                    _pa_status["total_signals"] = len(_pa_signals_map)

        except Exception as exc:
            with _state_lock:
                _pa_status["last_scan_pkt"] = f"Error: {exc}"

        if SCAN_INTERVAL_SEC > 0 and not _stop_pa.is_set():
            _stop_pa.wait(SCAN_INTERVAL_SEC)

    setup_session.close()
    with _state_lock:
        _pa_status["is_running"] = False
        _pa_status["last_scan_pkt"] = "Stopped"


@app.on_event("shutdown")
def on_shutdown() -> None:
    _stop_div.set()
    _stop_v1.set()
    _stop_pa.set()


@app.post("/api/div/start")
def start_div() -> JSONResponse:
    global _thread_div
    with _control_lock:
        if _thread_div is not None and _thread_div.is_alive():
            return JSONResponse({"ok": True, "message": "Divergence scanner already running"})
        _stop_div.clear()
        with _state_lock:
            _div_status["is_running"] = True
            _div_status["scanned_pairs"] = 0
            _div_status["total_pairs"] = 0
            _div_status["last_scan_pkt"] = "Starting Divergence scan..."
        _thread_div = threading.Thread(target=_div_loop, daemon=True)
        _thread_div.start()
    return JSONResponse({"ok": True, "message": "Divergence scanner started"})


@app.post("/api/div/stop")
def stop_div() -> JSONResponse:
    with _control_lock:
        _stop_div.set()
        with _state_lock:
            _div_status["is_running"] = False
            _div_status["last_scan_pkt"] = "Stopping..."
    return JSONResponse({"ok": True, "message": "Divergence scanner stopped"})


@app.post("/api/div/clear")
def clear_div() -> JSONResponse:
    with _state_lock:
        _div_signals_map.clear()
        _div_status["total_signals"] = 0
    return JSONResponse({"ok": True, "message": "Divergence signals cleared"})


@app.post("/api/v1/start")
def start_v1() -> JSONResponse:
    global _thread_v1
    with _control_lock:
        if _thread_v1 is not None and _thread_v1.is_alive():
            return JSONResponse({"ok": True, "message": "Scanner V1 already running"})
        _stop_v1.clear()
        with _state_lock:
            _v1_status["is_running"] = True
            _v1_status["scanned_pairs"] = 0
            _v1_status["total_pairs"] = 0
            _v1_status["last_scan_pkt"] = "Starting Scanner V1..."
        _thread_v1 = threading.Thread(target=_v1_loop, daemon=True)
        _thread_v1.start()
    return JSONResponse({"ok": True, "message": "Scanner V1 started"})


@app.post("/api/v1/stop")
def stop_v1() -> JSONResponse:
    with _control_lock:
        _stop_v1.set()
        with _state_lock:
            _v1_status["is_running"] = False
            _v1_status["last_scan_pkt"] = "Stopping..."
    return JSONResponse({"ok": True, "message": "Scanner V1 stopped"})


@app.post("/api/v1/clear")
def clear_v1() -> JSONResponse:
    with _state_lock:
        _v1_signals_map.clear()
        _v1_status["total_signals"] = 0
    return JSONResponse({"ok": True, "message": "Scanner V1 signals cleared"})


@app.post("/api/pa/start")
def start_pa() -> JSONResponse:
    global _thread_pa
    with _control_lock:
        if _thread_pa is not None and _thread_pa.is_alive():
            return JSONResponse({"ok": True, "message": "Price Action scanner already running"})
        _stop_pa.clear()
        with _state_lock:
            _pa_status["is_running"] = True
            _pa_status["scanned_pairs"] = 0
            _pa_status["total_pairs"] = 0
            _pa_status["last_scan_pkt"] = "Starting Price Action scan..."
        _thread_pa = threading.Thread(target=_pa_loop, daemon=True)
        _thread_pa.start()
    return JSONResponse({"ok": True, "message": "Price Action scanner started"})


@app.post("/api/pa/stop")
def stop_pa() -> JSONResponse:
    with _control_lock:
        _stop_pa.set()
        with _state_lock:
            _pa_status["is_running"] = False
            _pa_status["last_scan_pkt"] = "Stopping..."
    return JSONResponse({"ok": True, "message": "Price Action scanner stopped"})


@app.post("/api/pa/clear")
def clear_pa() -> JSONResponse:
    with _state_lock:
        _pa_signals_map.clear()
        _pa_status["total_signals"] = 0
    return JSONResponse({"ok": True, "message": "Price Action signals cleared"})


@app.get("/health")
def health() -> Dict[str, Any]:
    with _state_lock:
        return {
            "ok": True,
            "divergence": dict(_div_status),
            "v1": dict(_v1_status),
            "price_action": dict(_pa_status),
        }


@app.get("/api/signals")
def api_signals() -> JSONResponse:
    with _state_lock:
        div_list = sorted(
            _div_signals_map.values(),
            key=lambda x: x.get("created_ts", 0.0),
            reverse=True,
        )
        v1_list = sorted(
            _v1_signals_map.values(),
            key=lambda x: x.get("created_ts", 0.0),
            reverse=True,
        )
        pa_list = sorted(
            _pa_signals_map.values(),
            key=lambda x: x.get("created_ts", 0.0),
            reverse=True,
        )
        return JSONResponse(
            content={
                "divergence": {"status": dict(_div_status), "signals": div_list},
                "v1": {"status": dict(_v1_status), "signals": v1_list},
                "price_action": {"status": dict(_pa_status), "signals": pa_list},
            }
        )


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Freedom With Ahmii — Triple Spot USDT Scanners</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0b0f19; color: #e5e7eb; margin: 0; padding: 18px; }
    .wrap { max-width: 1200px; margin: 0 auto; display: flex; flex-direction: column; gap: 24px; }
    .box { background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 16px; }
    .box-header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }
    h2 { font-size: 1.12rem; margin: 0; }
    .title-div { color: #38bdf8; }
    .title-v1 { color: #fbbf24; }
    .title-pa { color: #34d399; }
    .controls { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    button { border: none; padding: 8px 14px; border-radius: 8px; font-weight: 700; cursor: pointer; font-size: 0.84rem; transition: 0.2s; }
    .btn-start { background: #10b981; color: #052e16; }
    .btn-start:hover { background: #34d399; }
    .btn-start:disabled { background: #064e3b; color: #6ee7b7; opacity: 0.55; cursor: not-allowed; }
    .btn-stop { background: #ef4444; color: #fff; }
    .btn-stop:hover { background: #f87171; }
    .btn-stop:disabled { background: #7f1d1d; opacity: 0.45; cursor: not-allowed; }
    .btn-clear { background: #374151; color: #f9fafb; }
    .btn-clear:hover { background: #4b5563; }
    .meta { font-size: 0.82rem; color: #9ca3af; background: #0b0f19; padding: 8px 12px; border-radius: 8px; border: 1px solid #1f2937; margin-bottom: 12px; }
    table { width: 100%; border-collapse: collapse; background: #0b0f19; border-radius: 8px; overflow: hidden; }
    th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid #1f2937; font-size: 0.86rem; }
    th { background: #1f2937; color: #93c5fd; font-weight: 600; }
    .badge { padding: 3px 7px; border-radius: 6px; font-size: 0.75rem; font-weight: 700; }
    .reg { background: #064e3b; color: #6ee7b7; }
    .hid { background: #1e3a8a; color: #93c5fd; }
    .v1 { background: #78350f; color: #fde68a; }
    .pa-side { background: #1e3a8a; color: #bae6fd; }
    .pa-up { background: #065f46; color: #a7f3d0; }
    .candles-pill { background: #1f2937; color: #fbbf24; padding: 2px 7px; border-radius: 6px; font-weight: 600; font-size: 0.78rem; }
    .sym-link { color: #f8fafc; text-decoration: none; font-weight: 700; }
    .sym-link:hover { color: #38bdf8; text-decoration: underline; }
    .empty { text-align: center; padding: 24px; color: #9ca3af; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="box">
      <div class="box-header">
        <h2 class="title-div">Dabba 1: 1H Bullish Divergence (1H RSI &le; 40 &bull; Strict 30m RSI &gt; 1H RSI &amp; Rising)</h2>
        <div class="controls">
          <button id="btnDivStart" class="btn-start" onclick="controlBox('div', 'start')">Start Divergence</button>
          <button id="btnDivStop" class="btn-stop" onclick="controlBox('div', 'stop')" disabled>Stop Divergence</button>
          <button id="btnDivClear" class="btn-clear" onclick="clearBox('div')">Clear Divergence</button>
        </div>
      </div>
      <div class="meta" id="divStatus">Loading Divergence scanner status...</div>
      <table>
        <thead>
          <tr>
            <th>Symbol</th><th>Type</th><th>Price</th><th>1H RSI (Prev &rarr; Now)</th>
            <th>30m RSI</th><th>Lows (Prev &rarr; Now)</th><th>Candles</th><th>Detected (PKT)</th>
          </tr>
        </thead>
        <tbody id="divRows">
          <tr><td colspan="8" class="empty">Click "Start Divergence" to scan all Spot USDT coins.</td></tr>
        </tbody>
      </table>
    </div>

    <div class="box">
      <div class="box-header">
        <h2 class="title-v1">Dabba 2: SCANNER V1 (1D &amp; 1H Trend UP &bull; 1H &amp; 30m Smoothed HA Green &bull; 1H RSI 54–56 &bull; 30m RSI &gt; 1H RSI)</h2>
        <div class="controls">
          <button id="btnV1Start" class="btn-start" onclick="controlBox('v1', 'start')">Start Scanner V1</button>
          <button id="btnV1Stop" class="btn-stop" onclick="controlBox('v1', 'stop')" disabled>Stop Scanner V1</button>
          <button id="btnV1Clear" class="btn-clear" onclick="clearBox('v1')">Clear Scanner V1</button>
        </div>
      </div>
      <div class="meta" id="v1Status">Loading Scanner V1 status...</div>
      <table>
        <thead>
          <tr>
            <th>Symbol</th><th>Type</th><th>Price</th><th>1H RSI (Prev &rarr; Now)</th>
            <th>30m RSI</th><th>Lows (Prev &rarr; Now)</th><th>Candles</th><th>Detected (PKT)</th>
          </tr>
        </thead>
        <tbody id="v1Rows">
          <tr><td colspan="8" class="empty">Click "Start Scanner V1" to scan all Spot USDT coins.</td></tr>
        </tbody>
      </table>
    </div>

    <div class="box">
      <div class="box-header">
        <h2 class="title-pa">Dabba 3: PRICE ACTION (Sideways 1H RSI 25–40 &bull; Uptrend 1H RSI 30–40 &bull; Strict 30m RSI &gt; 1H RSI)</h2>
        <div class="controls">
          <button id="btnPaStart" class="btn-start" onclick="controlBox('pa', 'start')">Start Price Action</button>
          <button id="btnPaStop" class="btn-stop" onclick="controlBox('pa', 'stop')" disabled>Stop Price Action</button>
          <button id="btnPaClear" class="btn-clear" onclick="clearBox('pa')">Clear Price Action</button>
        </div>
      </div>
      <div class="meta" id="paStatus">Loading Price Action scanner status...</div>
      <table>
        <thead>
          <tr>
            <th>Symbol</th><th>Type</th><th>Price</th><th>1H RSI (Prev &rarr; Now)</th>
            <th>30m RSI</th><th>Lows (Prev &rarr; Now)</th><th>Candles</th><th>Detected (PKT)</th>
          </tr>
        </thead>
        <tbody id="paRows">
          <tr><td colspan="8" class="empty">Click "Start Price Action" to scan all Spot USDT coins.</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <script>
    async function controlBox(boxKey, action) {
      ['btnDivStart','btnDivStop','btnV1Start','btnV1Stop','btnPaStart','btnPaStop'].forEach(id => {
        document.getElementById(id).disabled = true;
      });
      try {
        await fetch(`/api/${boxKey}/${action}`, { method: 'POST' });
        await loadAll();
      } catch (e) {
        alert('Action failed: ' + e);
      }
    }

    async function clearBox(boxKey) {
      try {
        await fetch(`/api/${boxKey}/clear`, { method: 'POST' });
        await loadAll();
      } catch (e) {
        alert('Clear failed: ' + e);
      }
    }

    function renderSection(sec, stEl, rowsEl, startBtn, stopBtn, emptyRunningMsg, emptyStoppedMsg) {
      const st = (sec && sec.status) || {};
      const signals = (sec && sec.signals) || [];
      const running = Boolean(st.is_running);

      startBtn.disabled = running;
      stopBtn.disabled = !running;

      const pairText = st.total_pairs ? `${st.scanned_pairs || 0}/${st.total_pairs}` : `${st.scanned_pairs || 0}`;
      stEl.textContent =
        `Status: ${running ? 'RUNNING (Continuous)' : 'STOPPED'} | Market: ${st.market || 'SPOT'} | Pairs: ${pairText} | Signals: ${st.total_signals || 0} | Info: ${st.last_scan_pkt || ''}`;

      if (!signals.length) {
        rowsEl.innerHTML = `<tr><td colspan="8" class="empty">${running ? emptyRunningMsg : emptyStoppedMsg}</td></tr>`;
        return;
      }

      rowsEl.innerHTML = signals.map(s => {
        let cls = 'reg';
        if (s.type === 'SCANNER_V1') cls = 'v1';
        else if (s.type === 'PA_SIDEWAYS') cls = 'pa-side';
        else if (s.type === 'PA_UPTREND') cls = 'pa-up';
        else if (s.type === 'HIDDEN_BULLISH') cls = 'hid';
        const chartUrl = `https://gocharting.com/terminal?ticker=BINANCE:${s.symbol}`;
        return `<tr>
          <td><a class="sym-link" href="${chartUrl}" target="_blank" rel="noopener">${s.symbol} &#8599;</a></td>
          <td><span class="badge ${cls}">${s.type}</span></td>
          <td>$${s.price}</td>
          <td>${s.rsi_prev} &rarr; <strong>${s.rsi_now}</strong></td>
          <td><strong>${s.rsi_30m}</strong></td>
          <td>${s.low_prev} &rarr; ${s.low_now}</td>
          <td><span class="candles-pill">${s.candles} candles</span></td>
          <td>${s.detected_at}</td>
        </tr>`;
      }).join('');
    }

    async function loadAll() {
      try {
        const res = await fetch('/api/signals');
        const data = await res.json();
        renderSection(
          data.divergence,
          document.getElementById('divStatus'),
          document.getElementById('divRows'),
          document.getElementById('btnDivStart'),
          document.getElementById('btnDivStop'),
          'Scanning all Spot USDT coins for 1H Bullish Divergence (Strict 30m RSI > 1H RSI)...',
          'Divergence scanner stopped. Click "Start Divergence" to start.'
        );
        renderSection(
          data.v1,
          document.getElementById('v1Status'),
          document.getElementById('v1Rows'),
          document.getElementById('btnV1Start'),
          document.getElementById('btnV1Stop'),
          'Scanning all Spot USDT coins for SCANNER V1...',
          'Scanner V1 stopped. Click "Start Scanner V1" to start.'
        );
        renderSection(
          data.price_action,
          document.getElementById('paStatus'),
          document.getElementById('paRows'),
          document.getElementById('btnPaStart'),
          document.getElementById('btnPaStop'),
          'Scanning all Spot USDT coins for PRICE ACTION (Sideways 25-40 & Uptrend 30-40)...',
          'Price Action scanner stopped. Click "Start Price Action" to start.'
        );
      } catch (e) {
        ['divStatus','v1Status','paStatus'].forEach(id => {
          document.getElementById(id).textContent = 'Connection error, retrying...';
        });
      }
    }

    loadAll();
    setInterval(loadAll, 5000);
  </script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port)
