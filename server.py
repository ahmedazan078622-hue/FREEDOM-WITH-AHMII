import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response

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
MIN_COIN_AGE_DAYS = int(os.getenv("MIN_COIN_AGE_DAYS", "75"))
MIN_ACTIVE_PAIRS = int(os.getenv("MIN_ACTIVE_PAIRS", "3"))
PKT_TZ = timezone(timedelta(hours=5))

BLOCKED_BASES = {
    "RLUSD", "USDC", "FDUSD", "DAI", "USDE", "TUSD", "BUSD",
    "PYUSD", "USDP", "EUR", "GBP", "BRL", "AEUR", "EURI",
}
LEVERAGE_SUFFIX_RE = re.compile(r"(UP|DOWN|BULL|BEAR|\d+[LS])$", re.IGNORECASE)

# --- Divergence Control & State ---
_stop_div = threading.Event()
_thread_div: Optional[threading.Thread] = None
_div_signals_map: Dict[str, Dict[str, Any]] = {}
_div_status: Dict[str, Any] = {
    "is_running": False,
    "last_scan_pkt": "Stopped (Click 'Start Divergence')",
    "scanned_pairs": 0,
    "total_pairs": 0,
    "total_signals": 0,
    "market": MARKET_TYPE,
}

# --- Gainers Control & State ---
_stop_gain = threading.Event()
_thread_gain: Optional[threading.Thread] = None
_gain_signals_map: Dict[str, Dict[str, Any]] = {}
_gain_status: Dict[str, Any] = {
    "is_running": False,
    "last_scan_pkt": "Stopped (Click 'Start Gainers')",
    "scanned_pairs": 0,
    "total_pairs": 0,
    "total_signals": 0,
    "market": "SPOT",
}

_control_lock = threading.Lock()
_state_lock = threading.Lock()
_symbol_cache_lock = threading.Lock()

_cached_symbols: List[str] = []
_cached_symbols_ts: float = 0.0

_meta_cache_lock = threading.Lock()
_cached_eligible_gainer_bases: Dict[str, int] = {}
_cached_meta_ts: float = 0.0
_verified_old_symbols: Set[str] = set()
_too_new_symbols: Set[str] = set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    _stop_div.set()
    _stop_gain.set()


app = FastAPI(
    title="Freedom With Ahmii - Divergence & Gainers Scanner",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sanitize_for_json(obj: Any) -> Any:
    """Prevents 500 Internal Server Error caused by NaN or Inf floats in JSONResponse."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 0.0
        return obj
    if isinstance(obj, (np.floating, np.integer)):
        val = obj.item()
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return 0.0
        return val
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def safe_json_response(content: Any, status_code: int = 200) -> Response:
    cleaned = _sanitize_for_json(content)
    return Response(
        content=json.dumps(cleaned, ensure_ascii=False),
        media_type="application/json",
        status_code=status_code,
    )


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
    if not raw or not isinstance(raw, list):
        return pd.DataFrame()

    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore"
    ]
    df = pd.DataFrame(raw, columns=cols)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(subset=["open", "high", "low", "close"], inplace=True)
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
        if math.isfinite(q_vol) and q_vol >= MIN_QUOTE_VOLUME:
            valid.append((sym, q_vol))
    valid.sort(key=lambda x: x[1], reverse=True)
    names = [s[0] for s in valid]
    final_names = names[:MAX_SYMBOLS] if MAX_SYMBOLS > 0 else names

    with _symbol_cache_lock:
        if final_names:
            _cached_symbols = list(final_names)
            _cached_symbols_ts = now_ts
    return final_names


# ==================== DIVERGENCE LOGIC ====================
def _segments_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> bool:
    def orient(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)

    return (o1 * o2 < 0) and (o3 * o4 < 0)


def _is_clean_price_trendline(
    opens: np.ndarray,
    closes: np.ndarray,
    lows: np.ndarray,
    idx1: int,
    idx2: int,
    y1: float,
    y2: float,
) -> bool:
    if idx2 - idx1 < 2:
        return True

    span = float(idx2 - idx1)
    for i in range(idx1 + 1, idx2):
        t = (i - idx1) / span
        if lows[i] < y2:
            return False

        line_price_i = y1 + (y2 - y1) * t
        body_bot_i = min(opens[i], closes[i])
        body_top_i = max(opens[i], closes[i])

        if body_bot_i <= line_price_i <= body_top_i:
            return False
        if _segments_intersect(
            (float(i - 1), float(closes[i - 1])),
            (float(i), float(closes[i])),
            (float(idx1), y1),
            (float(idx2), y2),
        ):
            return False

    return True


def _is_clean_rsi_trendline(
    rsi_series: np.ndarray,
    idx1: int,
    idx2: int,
    r1: float,
    r2: float,
) -> bool:
    if idx2 - idx1 < 2:
        return True

    span = float(idx2 - idx1)
    for i in range(idx1 + 1, idx2):
        t = (i - idx1) / span
        line_rsi_i = r1 + (r2 - r1) * t
        if np.isnan(rsi_series[i]) or rsi_series[i] < (line_rsi_i - 0.3):
            return False
        if _segments_intersect(
            (float(i - 1), float(rsi_series[i - 1])),
            (float(i), float(rsi_series[i])),
            (float(idx1), r1),
            (float(idx2), r2),
        ):
            return False

    return True


def _find_1h_divergence(
    df_1h: pd.DataFrame,
    df_30m: pd.DataFrame,
    min_bars: int = 3,
    max_bars: int = 200,
    rsi_min: float = 25.0,
    rsi_max: float = 40.0,
) -> Optional[Dict[str, Any]]:
    if df_1h is None or df_1h.empty or len(df_1h) < 30:
        return None
    if df_30m is None or df_30m.empty or len(df_30m) < 20:
        return None

    rsi_1h_s = calculate_rsi(df_1h["close"], 14)
    rsi_30m_s = calculate_rsi(df_30m["close"], 14)

    opens = df_1h["open"].to_numpy(dtype=float)
    lows = df_1h["low"].to_numpy(dtype=float)
    closes = df_1h["close"].to_numpy(dtype=float)
    rsis = rsi_1h_s.to_numpy(dtype=float)

    live_idx = len(df_1h) - 1
    rsi_30m_now = float(rsi_30m_s.iloc[-1])

    curr_low = float(lows[live_idx])
    curr_close = float(closes[live_idx])
    curr_rsi = float(rsis[live_idx])

    if not all(math.isfinite(v) for v in (curr_low, curr_close, curr_rsi, rsi_30m_now)):
        return None

    if not (rsi_min <= curr_rsi <= rsi_max):
        return None
    if not (rsi_30m_now > curr_rsi):
        return None

    start_idx = max(1, live_idx - max_bars)
    end_idx = live_idx - min_bars

    for prev_idx in range(end_idx, start_idx - 1, -1):
        if np.isnan(rsis[prev_idx]):
            continue

        prev_low = float(lows[prev_idx])
        prev_rsi = float(rsis[prev_idx])

        left_ok = prev_idx == 0 or prev_low <= lows[prev_idx - 1]
        right_ok = prev_low <= lows[prev_idx + 1]
        if not (left_ok and right_ok):
            continue

        if not (curr_low < prev_low and curr_rsi > prev_rsi):
            continue

        if not _is_clean_price_trendline(opens, closes, lows, prev_idx, live_idx, prev_low, curr_low):
            continue
        if not _is_clean_rsi_trendline(rsis, prev_idx, live_idx, prev_rsi, curr_rsi):
            continue

        return {
            "type": "REGULAR_BULLISH",
            "timeframe": "60",
            "price": f"{curr_close:.8f}".rstrip("0").rstrip("."),
            "rsi_now": f"{curr_rsi:.1f}",
            "rsi_bottom": f"{curr_rsi:.1f}",
            "rsi_prev": f"{prev_rsi:.1f}",
            "rsi_30m": f"{rsi_30m_now:.1f}",
            "low_now": f"{curr_low:.8f}".rstrip("0").rstrip("."),
            "low_prev": f"{prev_low:.8f}".rstrip("0").rstrip("."),
            "candles": int(live_idx - prev_idx),
        }

    return None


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
        sig["created_ts"] = float(now_dt.timestamp())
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
                _div_status["last_scan_pkt"] = f"Error: {str(exc)}"

        if SCAN_INTERVAL_SEC > 0 and not _stop_div.is_set():
            _stop_div.wait(SCAN_INTERVAL_SEC)

    setup_session.close()
    with _state_lock:
        _div_status["is_running"] = False
        _div_status["last_scan_pkt"] = "Stopped"


# ==================== GAINERS SCANNER LOGIC ====================
def _get_eligible_gainer_bases(session: requests.Session, spot_url: str) -> Dict[str, int]:
    global _cached_eligible_gainer_bases, _cached_meta_ts
    now_ts = time.time()

    with _meta_cache_lock:
        if _cached_eligible_gainer_bases and (now_ts - _cached_meta_ts) < SYMBOL_CACHE_TTL_SEC:
            return dict(_cached_eligible_gainer_bases)

    ex_resp = session.get(f"{spot_url}/api/v3/exchangeInfo", timeout=20)
    ex_resp.raise_for_status()
    ex_data = ex_resp.json()

    base_pair_counts: Dict[str, int] = {}
    usdt_tradable_bases: Set[str] = set()

    for item in ex_data.get("symbols", []):
        sym = item.get("symbol", "")
        base = item.get("baseAsset", "").upper()
        quote = item.get("quoteAsset", "").upper()
        status = item.get("status", "")
        is_spot_allowed = item.get("isSpotTradingAllowed", True)

        if status != "TRADING" or not is_spot_allowed:
            continue

        base_pair_counts[base] = base_pair_counts.get(base, 0) + 1
        if quote == "USDT" and is_allowed_spot_usdt_symbol(sym):
            usdt_tradable_bases.add(base)

    eligible: Dict[str, int] = {}
    for base in usdt_tradable_bases:
        cnt = base_pair_counts.get(base, 0)
        if cnt >= MIN_ACTIVE_PAIRS:
            eligible[base] = cnt

    with _meta_cache_lock:
        if eligible:
            _cached_eligible_gainer_bases = dict(eligible)
            _cached_meta_ts = now_ts

    return eligible


def _get_all_usdt_gainers(session: requests.Session, spot_url: str) -> List[Dict[str, Any]]:
    eligible_bases = _get_eligible_gainer_bases(session, spot_url)

    resp = session.get(f"{spot_url}/api/v3/ticker/24hr", timeout=20)
    resp.raise_for_status()
    tickers = resp.json()

    gainers: List[Dict[str, Any]] = []
    for t in tickers:
        sym = t.get("symbol", "")
        if not is_allowed_spot_usdt_symbol(sym):
            continue
        base = sym[:-4].upper()
        if base not in eligible_bases:
            continue

        try:
            pct_change = float(t.get("priceChangePercent", 0.0))
            last_price = float(t.get("lastPrice", 0.0))
            q_vol = float(t.get("quoteVolume", 0.0))
        except (ValueError, TypeError):
            continue

        if not all(math.isfinite(v) for v in (pct_change, last_price, q_vol)):
            continue
        if pct_change <= 0.0 or last_price <= 0.0:
            continue
        if q_vol < MIN_QUOTE_VOLUME:
            continue

        gainers.append({
            "symbol": sym,
            "base": base,
            "pct_change": pct_change,
            "pair_count": eligible_bases[base],
        })

    gainers.sort(key=lambda x: x["pct_change"], reverse=True)
    if MAX_SYMBOLS > 0:
        gainers = gainers[:MAX_SYMBOLS]
    return gainers


def _check_coin_age_and_1d_trend(
    session: requests.Session,
    symbol: str,
    spot_url: str,
) -> Tuple[bool, bool, float]:
    df_1d = fetch_klines(session, symbol, "1d", spot_url, limit=100)
    if df_1d is None or df_1d.empty or len(df_1d) < MIN_COIN_AGE_DAYS:
        with _meta_cache_lock:
            _too_new_symbols.add(symbol)
        return False, False, 0.0

    with _meta_cache_lock:
        _verified_old_symbols.add(symbol)

    close_1d = df_1d["close"]
    ema20_1d = float(close_1d.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50_1d = float(close_1d.ewm(span=50, adjust=False).mean().iloc[-1])
    curr_close_1d = float(close_1d.iloc[-1])
    rsi_1d = float(calculate_rsi(close_1d, 14).iloc[-1])

    if not all(math.isfinite(v) for v in (ema20_1d, ema50_1d, curr_close_1d, rsi_1d)):
        return True, False, 0.0

    is_1d_up = (curr_close_1d > ema20_1d > ema50_1d) and (rsi_1d > 50.0)
    return True, is_1d_up, rsi_1d


def _scan_gainer_one_symbol(item: Dict[str, Any], spot_url: str) -> Optional[Dict[str, Any]]:
    symbol = item["symbol"]
    if _stop_gain.is_set():
        return None

    with _meta_cache_lock:
        if symbol in _too_new_symbols:
            return None

    session = requests.Session()
    session.headers.update({"User-Agent": "FreedomWithAhmiiScanner/1.0"})
    try:
        is_old, is_1d_up, rsi_1d = _check_coin_age_and_1d_trend(session, symbol, spot_url)
        if not is_old or not is_1d_up:
            return None

        time.sleep(0.04)

        df_1h = fetch_klines(session, symbol, "1h", spot_url, limit=120)
        time.sleep(0.04)
        df_30m = fetch_klines(session, symbol, "30m", spot_url, limit=100)

        if df_1h is None or df_1h.empty or len(df_1h) < 55:
            return None
        if df_30m is None or df_30m.empty or len(df_30m) < 20:
            return None

        close_1h = df_1h["close"]
        ema20_1h = float(close_1h.ewm(span=20, adjust=False).mean().iloc[-1])
        ema50_1h = float(close_1h.ewm(span=50, adjust=False).mean().iloc[-1])
        curr_close = float(close_1h.iloc[-1])

        if not (curr_close > ema20_1h > ema50_1h):
            return None

        rsi_1h_s = calculate_rsi(close_1h, 14)
        rsi_30m_s = calculate_rsi(df_30m["close"], 14)

        curr_rsi_1h = float(rsi_1h_s.iloc[-1])
        prev_rsi_1h = float(rsi_1h_s.iloc[-2])
        curr_rsi_30m = float(rsi_30m_s.iloc[-1])

        if not all(math.isfinite(v) for v in (curr_rsi_1h, prev_rsi_1h, curr_rsi_30m, curr_close)):
            return None

        if not (53.0 <= curr_rsi_1h <= 56.0):
            return None
        if not (curr_rsi_1h > prev_rsi_1h):
            return None
        if not (curr_rsi_30m > curr_rsi_1h):
            return None

        now_dt = datetime.now(timezone.utc)
        return {
            "symbol": symbol,
            "price": f"{curr_close:.8f}".rstrip("0").rstrip("."),
            "change_24h": f"+{item['pct_change']:.2f}%",
            "rsi_1d": f"{rsi_1d:.1f}",
            "rsi_1h_prev": f"{prev_rsi_1h:.1f}",
            "rsi_1h_now": f"{curr_rsi_1h:.1f}",
            "rsi_30m": f"{curr_rsi_30m:.1f}",
            "pairs_count": int(item["pair_count"]),
            "detected_at": format_pkt_time(now_dt),
            "created_ts": float(now_dt.timestamp()),
        }
    except Exception:
        return None
    finally:
        session.close()


def _gainers_loop() -> None:
    spot_url = "https://data-api.binance.vision"
    setup_session = requests.Session()
    setup_session.headers.update({"User-Agent": "FreedomWithAhmiiScanner/1.0"})

    while not _stop_gain.is_set():
        try:
            gainers = _get_all_usdt_gainers(setup_session, spot_url)
            with _state_lock:
                _gain_status["total_pairs"] = len(gainers)
                _gain_status["scanned_pairs"] = 0
                _gain_status["last_scan_pkt"] = f"Scanning {len(gainers)} USDT Gainers..."

            completed_count = 0
            with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as executor:
                futures = {
                    executor.submit(_scan_gainer_one_symbol, item, spot_url): item["symbol"]
                    for item in gainers
                }
                for fut in as_completed(futures):
                    if _stop_gain.is_set():
                        break
                    res = fut.result()
                    if res:
                        with _state_lock:
                            _gain_signals_map[res["symbol"]] = res
                            _gain_status["total_signals"] = len(_gain_signals_map)
                    completed_count += 1
                    if completed_count % 10 == 0 or completed_count == len(gainers):
                        with _state_lock:
                            _gain_status["scanned_pairs"] = completed_count
                            _gain_status["total_signals"] = len(_gain_signals_map)
                    time.sleep(0.06)

            if not _stop_gain.is_set():
                now_pkt = format_pkt_time(datetime.now(timezone.utc))
                with _state_lock:
                    _gain_status["last_scan_pkt"] = f"Cycle done ({now_pkt}) — waiting {SCAN_INTERVAL_SEC}s..."
                    _gain_status["scanned_pairs"] = len(gainers)
                    _gain_status["total_pairs"] = len(gainers)
                    _gain_status["total_signals"] = len(_gain_signals_map)

        except Exception as exc:
            with _state_lock:
                _gain_status["last_scan_pkt"] = f"Error: {str(exc)}"

        if SCAN_INTERVAL_SEC > 0 and not _stop_gain.is_set():
            _stop_gain.wait(SCAN_INTERVAL_SEC)

    setup_session.close()
    with _state_lock:
        _gain_status["is_running"] = False
        _gain_status["last_scan_pkt"] = "Stopped"


# ==================== FASTAPI ENDPOINTS ====================
@app.post("/api/div/start")
def start_div() -> Response:
    global _thread_div
    try:
        with _control_lock:
            if _thread_div is not None and _thread_div.is_alive():
                return safe_json_response({"ok": True, "message": "Divergence scanner already running"})
            _stop_div.clear()
            with _state_lock:
                _div_status["is_running"] = True
                _div_status["scanned_pairs"] = 0
                _div_status["total_pairs"] = 0
                _div_status["last_scan_pkt"] = "Starting Divergence scan..."
            _thread_div = threading.Thread(target=_div_loop, daemon=True)
            _thread_div.start()
        return safe_json_response({"ok": True, "message": "Divergence scanner started"})
    except Exception as exc:
        return safe_json_response({"ok": False, "error": str(exc)}, status_code=500)


@app.post("/api/div/stop")
def stop_div() -> Response:
    try:
        with _control_lock:
            _stop_div.set()
            with _state_lock:
                _div_status["is_running"] = False
                _div_status["last_scan_pkt"] = "Stopping..."
        return safe_json_response({"ok": True, "message": "Divergence scanner stopped"})
    except Exception as exc:
        return safe_json_response({"ok": False, "error": str(exc)}, status_code=500)


@app.post("/api/div/clear")
def clear_div() -> Response:
    try:
        with _state_lock:
            _div_signals_map.clear()
            _div_status["total_signals"] = 0
        return safe_json_response({"ok": True, "message": "Divergence signals cleared"})
    except Exception as exc:
        return safe_json_response({"ok": False, "error": str(exc)}, status_code=500)


@app.post("/api/gain/start")
def start_gain() -> Response:
    global _thread_gain
    try:
        with _control_lock:
            if _thread_gain is not None and _thread_gain.is_alive():
                return safe_json_response({"ok": True, "message": "Gainers scanner already running"})
            _stop_gain.clear()
            with _state_lock:
                _gain_status["is_running"] = True
                _gain_status["scanned_pairs"] = 0
                _gain_status["total_pairs"] = 0
                _gain_status["last_scan_pkt"] = "Starting Gainers scan..."
            _thread_gain = threading.Thread(target=_gainers_loop, daemon=True)
            _thread_gain.start()
        return safe_json_response({"ok": True, "message": "Gainers scanner started"})
    except Exception as exc:
        return safe_json_response({"ok": False, "error": str(exc)}, status_code=500)


@app.post("/api/gain/stop")
def stop_gain() -> Response:
    try:
        with _control_lock:
            _stop_gain.set()
            with _state_lock:
                _gain_status["is_running"] = False
                _gain_status["last_scan_pkt"] = "Stopping..."
        return safe_json_response({"ok": True, "message": "Gainers scanner stopped"})
    except Exception as exc:
        return safe_json_response({"ok": False, "error": str(exc)}, status_code=500)


@app.post("/api/gain/clear")
def clear_gain() -> Response:
    try:
        with _state_lock:
            _gain_signals_map.clear()
            _gain_status["total_signals"] = 0
        return safe_json_response({"ok": True, "message": "Gainers signals cleared"})
    except Exception as exc:
        return safe_json_response({"ok": False, "error": str(exc)}, status_code=500)


@app.get("/health")
def health() -> Response:
    try:
        with _state_lock:
            payload = {
                "ok": True,
                "divergence": dict(_div_status),
                "gainers": dict(_gain_status),
            }
        return safe_json_response(payload)
    except Exception as exc:
        return safe_json_response({"ok": False, "error": str(exc)}, status_code=500)


@app.get("/api/signals")
def api_signals() -> Response:
    try:
        with _state_lock:
            div_values = list(_div_signals_map.values())
            gain_values = list(_gain_signals_map.values())
            div_st = dict(_div_status)
            gain_st = dict(_gain_status)

        div_list = sorted(
            div_values,
            key=lambda x: float(x.get("created_ts") or 0.0),
            reverse=True,
        )
        gain_list = sorted(
            gain_values,
            key=lambda x: float(x.get("created_ts") or 0.0),
            reverse=True,
        )
        return safe_json_response(
            {
                "divergence": {"status": div_st, "signals": div_list},
                "gainers": {"status": gain_st, "signals": gain_list},
            }
        )
    except Exception as exc:
        return safe_json_response({"ok": False, "error": str(exc)}, status_code=500)


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Freedom With Ahmii — Divergence &amp; Gainers Scanner</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0b0f19; color: #e5e7eb; margin: 0; padding: 18px; }
    .wrap { max-width: 1200px; margin: 0 auto; display: flex; flex-direction: column; gap: 24px; }
    .box { background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 16px; }
    .box-header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }
    h2 { font-size: 1.12rem; margin: 0; }
    .title-div { color: #38bdf8; }
    .title-gain { color: #34d399; }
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
    .gain-badge { background: #065f46; color: #a7f3d0; }
    .trend-badge { background: #1e3a8a; color: #93c5fd; }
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
        <h2 class="title-div">1H Bullish Divergence (Clean Price &amp; RSI Trendlines &bull; 1H RSI 25–40 &bull; 30m RSI &gt; 1H RSI)</h2>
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
        <h2 class="title-gain">Binance USDT Gainers (1D &amp; 1H Trend UP &bull; 1H RSI 53–56 Rising &bull; 30m RSI &gt; 1H RSI &bull; &ge;3 Pairs &bull; Old Coins)</h2>
        <div class="controls">
          <button id="btnGainStart" class="btn-start" onclick="controlBox('gain', 'start')">Start Gainers</button>
          <button id="btnGainStop" class="btn-stop" onclick="controlBox('gain', 'stop')" disabled>Stop Gainers</button>
          <button id="btnGainClear" class="btn-clear" onclick="clearBox('gain')">Clear Gainers</button>
        </div>
      </div>
      <div class="meta" id="gainStatus">Loading Gainers scanner status...</div>
      <table>
        <thead>
          <tr>
            <th>Symbol</th><th>24h Gain</th><th>Price</th><th>Trend</th><th>1D RSI</th>
            <th>1H RSI (Prev &rarr; Now)</th><th>30m RSI</th><th>Active Pairs</th><th>Detected (PKT)</th>
          </tr>
        </thead>
        <tbody id="gainRows">
          <tr><td colspan="9" class="empty">Click "Start Gainers" to scan all Binance Spot USDT Gainers.</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <script>
    async function controlBox(boxKey, action) {
      if (boxKey === 'div') {
        document.getElementById('btnDivStart').disabled = true;
        document.getElementById('btnDivStop').disabled = true;
      } else {
        document.getElementById('btnGainStart').disabled = true;
        document.getElementById('btnGainStop').disabled = true;
      }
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

    function renderDivSection(sec) {
      const st = (sec && sec.status) || {};
      const signals = (sec && sec.signals) || [];
      const running = Boolean(st.is_running);

      document.getElementById('btnDivStart').disabled = running;
      document.getElementById('btnDivStop').disabled = !running;

      const pairText = st.total_pairs ? `${st.scanned_pairs || 0}/${st.total_pairs}` : `${st.scanned_pairs || 0}`;
      document.getElementById('divStatus').textContent =
        `Status: ${running ? 'RUNNING (Continuous)' : 'STOPPED'} | Market: ${st.market || 'SPOT'} | Pairs: ${pairText} | Signals: ${st.total_signals || 0} | Info: ${st.last_scan_pkt || ''}`;

      const rowsEl = document.getElementById('divRows');
      if (!signals.length) {
        rowsEl.innerHTML = `<tr><td colspan="8" class="empty">${
          running
            ? 'Scanning all Spot USDT coins for 1H Bullish Divergence (Clean Trendlines • 1H RSI 25–40 • 30m RSI > 1H RSI)...'
            : 'Divergence scanner stopped. Click "Start Divergence" to start.'
        }</td></tr>`;
        return;
      }

      rowsEl.innerHTML = signals.map(s => {
        const chartUrl = `https://gocharting.com/terminal?ticker=BINANCE:${s.symbol}`;
        return `<tr>
          <td><a class="sym-link" href="${chartUrl}" target="_blank" rel="noopener">${s.symbol} &#8599;</a></td>
          <td><span class="badge reg">${s.type}</span></td>
          <td>$${s.price}</td>
          <td>${s.rsi_prev} &rarr; <strong>${s.rsi_now}</strong></td>
          <td><strong>${s.rsi_30m}</strong></td>
          <td>${s.low_prev} &rarr; ${s.low_now}</td>
          <td><span class="candles-pill">${s.candles} candles</span></td>
          <td>${s.detected_at}</td>
        </tr>`;
      }).join('');
    }

    function renderGainSection(sec) {
      const st = (sec && sec.status) || {};
      const signals = (sec && sec.signals) || [];
      const running = Boolean(st.is_running);

      document.getElementById('btnGainStart').disabled = running;
      document.getElementById('btnGainStop').disabled = !running;

      const pairText = st.total_pairs ? `${st.scanned_pairs || 0}/${st.total_pairs}` : `${st.scanned_pairs || 0}`;
      document.getElementById('gainStatus').textContent =
        `Status: ${running ? 'RUNNING (Continuous)' : 'STOPPED'} | Market: SPOT GAINERS | Coins: ${pairText} | Signals: ${st.total_signals || 0} | Info: ${st.last_scan_pkt || ''}`;

      const rowsEl = document.getElementById('gainRows');
      if (!signals.length) {
        rowsEl.innerHTML = `<tr><td colspan="9" class="empty">${
          running
            ? 'Scanning all Binance Spot USDT Gainers (1D & 1H Trend UP • 1H RSI 53–56 Rising • 30m RSI > 1H RSI • ≥3 Pairs • Old Coins)...'
            : 'Gainers scanner stopped. Click "Start Gainers" to start.'
        }</td></tr>`;
        return;
      }

      rowsEl.innerHTML = signals.map(s => {
        const chartUrl = `https://gocharting.com/terminal?ticker=BINANCE:${s.symbol}`;
        return `<tr>
          <td><a class="sym-link" href="${chartUrl}" target="_blank" rel="noopener">${s.symbol} &#8599;</a></td>
          <td><span class="badge gain-badge">${s.change_24h}</span></td>
          <td>$${s.price}</td>
          <td><span class="badge trend-badge">1D &amp; 1H UP</span></td>
          <td><strong>${s.rsi_1d || '-'}</strong></td>
          <td>${s.rsi_1h_prev} &rarr; <strong>${s.rsi_1h_now}</strong></td>
          <td><strong>${s.rsi_30m}</strong></td>
          <td><span class="candles-pill">${s.pairs_count} Pairs</span></td>
          <td>${s.detected_at}</td>
        </tr>`;
      }).join('');
    }

    async function loadAll() {
      try {
        const res = await fetch('/api/signals');
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || `HTTP ${res.status}`);
        }
        renderDivSection(data.divergence);
        renderGainSection(data.gainers);
      } catch (e) {
        document.getElementById('divStatus').textContent = 'Connection error: ' + e.message;
        document.getElementById('gainStatus').textContent = 'Connection error: ' + e.message;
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
    uvicorn.run(app, host="0.0.0.0", port=port)
