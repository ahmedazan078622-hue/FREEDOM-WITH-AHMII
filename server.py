from contextlib import asynccontextmanager
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

# ==================== CONFIGURATION ====================
SPOT_APIS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
]
SCAN_INTERVAL_SEC = int(os.getenv("SCAN_INTERVAL_SEC", "15"))
MAX_SYMBOLS = int(os.getenv("MAX_SYMBOLS", "0"))  # 0 = All Spot USDT pairs
SCAN_WORKERS = int(os.getenv("SCAN_WORKERS", "4"))  # Safe worker count to avoid Binance 429 ban
SYMBOL_CACHE_TTL_SEC = int(os.getenv("SYMBOL_CACHE_TTL_SEC", "900"))
ALLOW_STOCK_BUSDT = os.getenv("ALLOW_STOCK_BUSDT", "false").lower() == "true"
MIN_COIN_AGE_DAYS = 75
HA_SMOOTH_LEN = 10
PKT_TZ = timezone(timedelta(hours=5))

BLOCKED_BASES = {
    "U", "RLUSD", "USDC", "FDUSD", "DAI", "USDE", "TUSD", "BUSD",
    "PYUSD", "USDP", "EUR", "GBP", "BRL", "AEUR", "EURI",
}
LEVERAGE_SUFFIX_RE = re.compile(r"(UP|DOWN|BULL|BEAR|\d+[LS])$", re.IGNORECASE)

# ==================== HTTP SESSION POOL ====================
def create_http_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(
        total=2,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(pool_connections=20, pool_maxsize=20, max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "FreedomWithAhmiiScanner/2.0"})
    return session


_shared_session = create_http_session()

# ==================== SHARED STATE & LOCKS ====================
_symbol_cache_lock = threading.Lock()
_cached_symbols: List[str] = []
_cached_symbols_ts: float = 0.0

_meta_cache_lock = threading.Lock()
_verified_old_symbols: Set[str] = set()
_too_new_symbols: Set[str] = set()

# Scanner 1: 1D & 1H Trend + Smoothed HA
_stop_trend = threading.Event()
_thread_trend: Optional[threading.Thread] = None
_trend_signals_map: Dict[str, Dict[str, Any]] = {}
_trend_status: Dict[str, Any] = {
    "is_running": False,
    "last_scan_pkt": "Stopped (Click 'Start Trend Scanner')",
    "scanned_pairs": 0,
    "total_pairs": 0,
    "total_signals": 0,
}

# Scanner 2: 1H Bullish Divergence
_stop_div = threading.Event()
_thread_div: Optional[threading.Thread] = None
_div_signals_map: Dict[str, Dict[str, Any]] = {}
_div_status: Dict[str, Any] = {
    "is_running": False,
    "last_scan_pkt": "Stopped (Click 'Start Div Scanner')",
    "scanned_pairs": 0,
    "total_pairs": 0,
    "total_signals": 0,
}

_state_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        yield
    finally:
        _stop_trend.set()
        _stop_div.set()
        _shared_session.close()


app = FastAPI(
    title="Freedom With Ahmii - Separate Trend+HA & 1H Divergence Scanners",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== HELPER FUNCTIONS ====================
def _fmt_num(val: float) -> str:
    return f"{val:.8f}".rstrip("0").rstrip(".")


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
    if series is None or series.empty or len(series) < 2:
        return pd.Series(dtype=float)
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def is_smoothed_heikin_ashi_green(df: pd.DataFrame, smooth_len: int = HA_SMOOTH_LEN) -> bool:
    if df is None or df.empty or len(df) < (smooth_len * 2 + 5):
        return False

    o = df["open"].ewm(span=smooth_len, adjust=False).mean().to_numpy(dtype=float)
    h = df["high"].ewm(span=smooth_len, adjust=False).mean().to_numpy(dtype=float)
    l = df["low"].ewm(span=smooth_len, adjust=False).mean().to_numpy(dtype=float)
    c = df["close"].ewm(span=smooth_len, adjust=False).mean().to_numpy(dtype=float)

    n = len(df)
    ha_close = (o + h + l + c) / 4.0
    ha_open = np.empty(n, dtype=float)
    ha_open[0] = (o[0] + c[0]) / 2.0
    for i in range(1, n):
        ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2.0

    ha_open_smooth = float(pd.Series(ha_open).ewm(span=smooth_len, adjust=False).mean().iloc[-1])
    ha_close_smooth = float(pd.Series(ha_close).ewm(span=smooth_len, adjust=False).mean().iloc[-1])

    if not (math.isfinite(ha_open_smooth) and math.isfinite(ha_close_smooth)):
        return False
    return bool(ha_close_smooth >= ha_open_smooth)


def _spot_get(
    path: str,
    params: Optional[Dict[str, Any]] = None,
    timeout: int = 12,
) -> Any:
    last_err: Optional[Exception] = None
    for base_url in SPOT_APIS:
        try:
            resp = _shared_session.get(f"{base_url}{path}", params=params, timeout=timeout)
            if resp.status_code == 429:
                time.sleep(1.5)
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_err = exc
            continue
    if last_err:
        raise last_err
    return None


def fetch_klines(
    symbol: str,
    interval: str,
    limit: int = 250,
) -> pd.DataFrame:
    raw = _spot_get(
        "/api/v3/klines",
        params={"symbol": symbol, "interval": interval, "limit": limit},
        timeout=12,
    )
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


def get_all_spot_usdt_symbols() -> List[str]:
    global _cached_symbols, _cached_symbols_ts
    now_ts = time.time()

    with _symbol_cache_lock:
        if _cached_symbols and (now_ts - _cached_symbols_ts) < SYMBOL_CACHE_TTL_SEC:
            return list(_cached_symbols)

    ex_data = _spot_get("/api/v3/exchangeInfo", timeout=20)
    symbols: List[str] = []
    for item in (ex_data or {}).get("symbols", []):
        sym = item.get("symbol", "")
        quote = item.get("quoteAsset", "")
        status = item.get("status", "")
        is_spot_allowed = item.get("isSpotTradingAllowed", True)
        if status != "TRADING" or not is_spot_allowed:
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


def _check_coin_age_and_1d_trend(symbol: str) -> Tuple[bool, bool, float]:
    df_1d = fetch_klines(symbol, "1d", limit=150)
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

    is_1d_up = curr_close_1d > ema20_1d > ema50_1d
    return True, is_1d_up, rsi_1d


# ==================== SCANNER 1: 1D & 1H TREND + SMOOTHED HA ====================
def scan_trend_symbol(symbol: str) -> None:
    if _stop_trend.is_set():
        return

    with _meta_cache_lock:
        if symbol in _too_new_symbols:
            with _state_lock:
                if not _stop_trend.is_set():
                    _trend_status["scanned_pairs"] += 1
            return

    try:
        is_old, is_1d_up, rsi_1d = _check_coin_age_and_1d_trend(symbol)
        if not is_old or not is_1d_up or _stop_trend.is_set():
            return

        time.sleep(0.05)
        df_1h = fetch_klines(symbol, "1h", limit=150)
        if df_1h is None or df_1h.empty or len(df_1h) < 55:
            return

        close_1h = df_1h["close"]
        ema20_1h = float(close_1h.ewm(span=20, adjust=False).mean().iloc[-1])
        ema50_1h = float(close_1h.ewm(span=50, adjust=False).mean().iloc[-1])
        curr_close = float(close_1h.iloc[-1])

        if not (curr_close > ema20_1h > ema50_1h):
            return

        rsi_1h = float(calculate_rsi(close_1h, 14).iloc[-1])
        if not math.isfinite(rsi_1h) or not (53.0 <= rsi_1h <= 56.0):
            return

        if not is_smoothed_heikin_ashi_green(df_1h, HA_SMOOTH_LEN):
            return

        time.sleep(0.05)
        df_30m = fetch_klines(symbol, "30m", limit=120)
        if df_30m is None or df_30m.empty or len(df_30m) < 30:
            return

        rsi_30m = float(calculate_rsi(df_30m["close"], 14).iloc[-1])
        if not math.isfinite(rsi_30m) or not (rsi_30m > rsi_1h):
            return

        if not is_smoothed_heikin_ashi_green(df_30m, HA_SMOOTH_LEN):
            return

        now_dt = datetime.now(timezone.utc)
        sig = {
            "symbol": symbol,
            "price": _fmt_num(curr_close),
            "trend_status": "1D & 1H UP",
            "rsi_1d": f"{rsi_1d:.1f}",
            "rsi_1h": f"{rsi_1h:.1f}",
            "rsi_30m": f"{rsi_30m:.1f}",
            "ha_status": "1H & 30m GREEN",
            "detected_at": format_pkt_time(now_dt),
            "created_ts": float(now_dt.timestamp()),
        }

        with _state_lock:
            _trend_signals_map[symbol] = sig
            _trend_status["total_signals"] = len(_trend_signals_map)
    except Exception:
        pass
    finally:
        with _state_lock:
            if not _stop_trend.is_set():
                _trend_status["scanned_pairs"] += 1


def trend_scanner_loop() -> None:
    try:
        while not _stop_trend.is_set():
            symbols = get_all_spot_usdt_symbols()
            total = len(symbols)
            with _state_lock:
                _trend_status["total_pairs"] = total
                _trend_status["scanned_pairs"] = 0
                _trend_status["last_scan_pkt"] = f"Scanning {total} Spot USDT pairs..."

            with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as executor:
                futures = [executor.submit(scan_trend_symbol, sym) for sym in symbols]
                for _ in as_completed(futures):
                    if _stop_trend.is_set():
                        break

            if not _stop_trend.is_set():
                now_pkt = format_pkt_time(datetime.now(timezone.utc))
                with _state_lock:
                    _trend_status["scanned_pairs"] = total
                    _trend_status["last_scan_pkt"] = f"Cycle done ({now_pkt}) — waiting {SCAN_INTERVAL_SEC}s"

            if SCAN_INTERVAL_SEC > 0 and not _stop_trend.is_set():
                _stop_trend.wait(SCAN_INTERVAL_SEC)
    except Exception as exc:
        with _state_lock:
            _trend_status["last_scan_pkt"] = f"Error: {exc}"
    finally:
        with _state_lock:
            _trend_status["is_running"] = False
            if not _trend_status["last_scan_pkt"].startswith("Error:"):
                _trend_status["last_scan_pkt"] = "Stopped"


# ==================== SCANNER 2: 1H BULLISH DIVERGENCE ====================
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
    return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)


def _is_clean_price_trendline(
    opens: np.ndarray,
    closes: np.ndarray,
    lows: np.ndarray,
    idx1: int,
    idx2: int,
    y1: float,
    y2: float,
) -> bool:
    span = idx2 - idx1
    if span < 2:
        return True

    span_f = float(span)
    for i in range(idx1 + 1, idx2):
        t = (i - idx1) / span_f
        if lows[i] < y2:
            return False

        line_price_i = y1 + (y2 - y1) * t
        body_bot_i = min(opens[i], closes[i])
        body_top_i = max(opens[i], closes[i])

        if body_bot_i <= line_price_i <= body_top_i:
            return False
        if i - 1 >= 0 and _segments_intersect(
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
    span = idx2 - idx1
    if span < 2:
        return True

    span_f = float(span)
    for i in range(idx1 + 1, idx2):
        t = (i - idx1) / span_f
        line_rsi_i = r1 + (r2 - r1) * t
        if not np.isfinite(rsi_series[i]) or rsi_series[i] < (line_rsi_i - 0.3):
            return False
        if i - 1 >= 0 and np.isfinite(rsi_series[i - 1]) and _segments_intersect(
            (float(i - 1), float(rsi_series[i - 1])),
            (float(i), float(rsi_series[i])),
            (float(idx1), r1),
            (float(idx2), r2),
        ):
            return False
    return True


def _find_1h_bullish_divergence(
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
    if rsi_1h_s.empty or rsi_30m_s.empty:
        return None

    opens = df_1h["open"].to_numpy(dtype=float)
    lows = df_1h["low"].to_numpy(dtype=float)
    closes = df_1h["close"].to_numpy(dtype=float)
    rsis = rsi_1h_s.to_numpy(dtype=float)

    live_idx = len(df_1h) - 1
    if live_idx - min_bars < 1:
        return None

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
        if not np.isfinite(rsis[prev_idx]):
            continue

        prev_low = float(lows[prev_idx])
        prev_rsi = float(rsis[prev_idx])

        left_ok = prev_low <= lows[prev_idx - 1]
        right_ok = (prev_idx + 1 < len(lows)) and (prev_low <= lows[prev_idx + 1])
        if not (left_ok and right_ok):
            continue

        if not (curr_low < prev_low and curr_rsi > prev_rsi):
            continue

        if not _is_clean_price_trendline(opens, closes, lows, prev_idx, live_idx, prev_low, curr_low):
            continue
        if not _is_clean_rsi_trendline(rsis, prev_idx, live_idx, prev_rsi, curr_rsi):
            continue

        return {
            "type": "BULLISH_DIV",
            "price": _fmt_num(curr_close),
            "rsi_prev": f"{prev_rsi:.1f}",
            "rsi_now": f"{curr_rsi:.1f}",
            "rsi_30m": f"{rsi_30m_now:.1f}",
            "low_prev": _fmt_num(prev_low),
            "low_now": _fmt_num(curr_low),
            "candles": int(live_idx - prev_idx),
        }

    return None


def scan_div_symbol(symbol: str) -> None:
    if _stop_div.is_set():
        return

    try:
        df_1h = fetch_klines(symbol, "1h", limit=250)
        if df_1h is None or df_1h.empty or len(df_1h) < 30 or _stop_div.is_set():
            return

        # Quick pre-filter on 1H RSI before fetching 30m klines (saves 80%+ API calls)
        rsi_1h_last = float(calculate_rsi(df_1h["close"], 14).iloc[-1])
        if not math.isfinite(rsi_1h_last) or not (25.0 <= rsi_1h_last <= 40.0):
            return

        time.sleep(0.05)
        df_30m = fetch_klines(symbol, "30m", limit=100)

        sig = _find_1h_bullish_divergence(df_1h, df_30m)
        if not sig:
            return

        now_dt = datetime.now(timezone.utc)
        sig["symbol"] = symbol
        sig["detected_at"] = format_pkt_time(now_dt)
        sig["created_ts"] = float(now_dt.timestamp())

        with _state_lock:
            _div_signals_map[symbol] = sig
            _div_status["total_signals"] = len(_div_signals_map)
    except Exception:
        pass
    finally:
        with _state_lock:
            if not _stop_div.is_set():
                _div_status["scanned_pairs"] += 1


def div_scanner_loop() -> None:
    try:
        while not _stop_div.is_set():
            symbols = get_all_spot_usdt_symbols()
            total = len(symbols)
            with _state_lock:
                _div_status["total_pairs"] = total
                _div_status["scanned_pairs"] = 0
                _div_status["last_scan_pkt"] = f"Scanning {total} Spot USDT pairs..."

            with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as executor:
                futures = [executor.submit(scan_div_symbol, sym) for sym in symbols]
                for _ in as_completed(futures):
                    if _stop_div.is_set():
                        break

            if not _stop_div.is_set():
                now_pkt = format_pkt_time(datetime.now(timezone.utc))
                with _state_lock:
                    _div_status["scanned_pairs"] = total
                    _div_status["last_scan_pkt"] = f"Cycle done ({now_pkt}) — waiting {SCAN_INTERVAL_SEC}s"

            if SCAN_INTERVAL_SEC > 0 and not _stop_div.is_set():
                _stop_div.wait(SCAN_INTERVAL_SEC)
    except Exception as exc:
        with _state_lock:
            _div_status["last_scan_pkt"] = f"Error: {exc}"
    finally:
        with _state_lock:
            _div_status["is_running"] = False
            if not _div_status["last_scan_pkt"].startswith("Error:"):
                _div_status["last_scan_pkt"] = "Stopped"


# ==================== API ENDPOINTS ====================
@app.post("/api/trend/start")
def start_trend() -> JSONResponse:
    global _thread_trend
    with _state_lock:
        if _thread_trend is not None and _thread_trend.is_alive():
            return JSONResponse({"ok": True, "message": "Trend scanner already running"})
        _stop_trend.clear()
        _trend_status["is_running"] = True
        _trend_status["scanned_pairs"] = 0
        _trend_status["last_scan_pkt"] = "Starting 1D & 1H Trend + Smoothed HA scan..."
        _thread_trend = threading.Thread(target=trend_scanner_loop, daemon=True)
        _thread_trend.start()
    return JSONResponse({"ok": True, "message": "Trend scanner started"})


@app.post("/api/trend/stop")
def stop_trend() -> JSONResponse:
    with _state_lock:
        _stop_trend.set()
        _trend_status["is_running"] = False
        _trend_status["last_scan_pkt"] = "Stopping..."
    return JSONResponse({"ok": True, "message": "Trend scanner stopped"})


@app.post("/api/trend/clear")
def clear_trend() -> JSONResponse:
    with _state_lock:
        _trend_signals_map.clear()
        _trend_status["total_signals"] = 0
    return JSONResponse({"ok": True, "message": "Trend signals cleared"})


@app.post("/api/div/start")
def start_div() -> JSONResponse:
    global _thread_div
    with _state_lock:
        if _thread_div is not None and _thread_div.is_alive():
            return JSONResponse({"ok": True, "message": "Div scanner already running"})
        _stop_div.clear()
        _div_status["is_running"] = True
        _div_status["scanned_pairs"] = 0
        _div_status["last_scan_pkt"] = "Starting 1H Bullish Divergence scan..."
        _thread_div = threading.Thread(target=div_scanner_loop, daemon=True)
        _thread_div.start()
    return JSONResponse({"ok": True, "message": "Div scanner started"})


@app.post("/api/div/stop")
def stop_div() -> JSONResponse:
    with _state_lock:
        _stop_div.set()
        _div_status["is_running"] = False
        _div_status["last_scan_pkt"] = "Stopping..."
    return JSONResponse({"ok": True, "message": "Div scanner stopped"})


@app.post("/api/div/clear")
def clear_div() -> JSONResponse:
    with _state_lock:
        _div_signals_map.clear()
        _div_status["total_signals"] = 0
    return JSONResponse({"ok": True, "message": "Div signals cleared"})


@app.get("/api/scan/signals")
def get_all_signals() -> JSONResponse:
    with _state_lock:
        trend_signals = sorted(
            _trend_signals_map.values(),
            key=lambda x: x.get("created_ts", 0.0),
            reverse=True,
        )
        div_signals = sorted(
            _div_signals_map.values(),
            key=lambda x: x.get("created_ts", 0.0),
            reverse=True,
        )
        return JSONResponse({
            "trend_status": dict(_trend_status),
            "trend_signals": trend_signals,
            "div_status": dict(_div_status),
            "div_signals": div_signals,
        })


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"ok": True})


# ==================== WEB DASHBOARD ====================
@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Freedom With Ahmii — Separate Trend+HA &amp; 1H Divergence Scanners</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0b0f19; color: #e5e7eb; margin: 0; padding: 18px; min-height: 100vh; }
    .wrap { max-width: 1360px; margin: 0 auto; }
    .top-bar-global { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; flex-wrap: wrap; gap: 10px; }
    .brand { font-size: 1.15rem; font-weight: 800; color: #38bdf8; }
    .box { background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 16px; margin-bottom: 24px; }
    .box-header { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }
    h2.trend-title { font-size: 1.03rem; margin: 0; color: #34d399; }
    h2.div-title { font-size: 1.03rem; margin: 0; color: #38bdf8; }
    .controls { display: flex; gap: 8px; flex-wrap: wrap; }
    button { border: none; padding: 8px 14px; border-radius: 8px; font-weight: 700; cursor: pointer; font-size: 0.84rem; }
    .btn-start { background: #10b981; color: #052e16; }
    .btn-stop { background: #ef4444; color: #fff; }
    .btn-clear { background: #374151; color: #f9fafb; }
    .btn-sound { background: #f59e0b; color: #111827; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .meta { font-size: 0.84rem; color: #9ca3af; background: #0b0f19; padding: 10px 12px; border-radius: 8px; border: 1px solid #1f2937; margin-bottom: 12px; }
    table { width: 100%; border-collapse: collapse; background: #0b0f19; border-radius: 8px; overflow: hidden; }
    th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid #1f2937; font-size: 0.85rem; }
    th { background: #1f2937; color: #e5e7eb; }
    .sym-green { color: #34d399; text-decoration: none; font-weight: 700; }
    .sym-blue { color: #38bdf8; text-decoration: none; font-weight: 700; }
    .sym-green:hover, .sym-blue:hover { text-decoration: underline; }
    .empty { text-align: center; padding: 24px; color: #9ca3af; }
    .toast {
      position: fixed; bottom: 20px; right: 20px; background: #10b981; color: #052e16;
      padding: 14px 20px; border-radius: 10px; font-weight: 700; font-size: 0.95rem;
      box-shadow: 0 10px 25px rgba(0,0,0,0.6); display: none; z-index: 9999;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="top-bar-global">
      <div class="brand">FREEDOM WITH AHMII — SEPARATE SCANNERS DASHBOARD</div>
      <button id="btnSound" class="btn-sound" onclick="enableSound()">Enable Sound Alert</button>
    </div>

    <!-- BOX 1: 1D & 1H TREND + SMOOTHED HA -->
    <div class="box">
      <div class="box-header">
        <h2 class="trend-title">1. Spot USDT Trend + Smoothed HA (1D &amp; 1H UP Trend • 1H RSI 53–56 • 30m RSI &gt; 1H RSI • Smoothed HA Green)</h2>
        <div class="controls">
          <button id="btnTrendStart" class="btn-start" onclick="controlScanner('trend', 'start')">Start Trend Scanner</button>
          <button id="btnTrendStop" class="btn-stop" onclick="controlScanner('trend', 'stop')" disabled>Stop Trend Scanner</button>
          <button id="btnTrendClear" class="btn-clear" onclick="clearScanner('trend')">Clear</button>
        </div>
      </div>
      <div class="meta" id="trendStatusBox">Loading status...</div>
      <table>
        <thead>
          <tr>
            <th>Symbol</th>
            <th>Price ($)</th>
            <th>Trend</th>
            <th>1D RSI</th>
            <th>1H RSI</th>
            <th>30m RSI</th>
            <th>Smoothed HA</th>
            <th>Detected (PKT)</th>
          </tr>
        </thead>
        <tbody id="trendRows">
          <tr><td colspan="8" class="empty">Click "Start Trend Scanner" to begin scanning.</td></tr>
        </tbody>
      </table>
    </div>

    <!-- BOX 2: 1H BULLISH DIVERGENCE -->
    <div class="box">
      <div class="box-header">
        <h2 class="div-title">2. 1H Bullish Divergence Scanner (Clean Price &amp; 1H RSI Trendlines • 1H RSI 25–40 • 30m RSI &gt; 1H RSI)</h2>
        <div class="controls">
          <button id="btnDivStart" class="btn-start" onclick="controlScanner('div', 'start')">Start Div Scanner</button>
          <button id="btnDivStop" class="btn-stop" onclick="controlScanner('div', 'stop')" disabled>Stop Div Scanner</button>
          <button id="btnDivClear" class="btn-clear" onclick="clearScanner('div')">Clear</button>
        </div>
      </div>
      <div class="meta" id="divStatusBox">Loading status...</div>
      <table>
        <thead>
          <tr>
            <th>Symbol</th>
            <th>Type</th>
            <th>Price ($)</th>
            <th>1H RSI (Prev &rarr; Now)</th>
            <th>30m RSI</th>
            <th>Lows (Prev &rarr; Now)</th>
            <th>Candles</th>
            <th>Detected (PKT)</th>
          </tr>
        </thead>
        <tbody id="divRows">
          <tr><td colspan="8" class="empty">Click "Start Div Scanner" to begin scanning.</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <div id="toast" class="toast"></div>

  <script>
    let knownTrend = new Set();
    let knownDiv = new Set();
    let isFirstLoad = true;
    let audioCtx = null;

    function playBeep() {
      try {
        if (!audioCtx) {
          audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        }
        if (audioCtx.state === 'suspended') {
          audioCtx.resume();
        }
        [0, 0.22].forEach(delay => {
          const osc = audioCtx.createOscillator();
          const gain = audioCtx.createGain();
          osc.type = 'sine';
          osc.frequency.setValueAtTime(880, audioCtx.currentTime + delay);
          gain.gain.setValueAtTime(0.3, audioCtx.currentTime + delay);
          gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + delay + 0.18);
          osc.connect(gain);
          gain.connect(audioCtx.destination);
          osc.start(audioCtx.currentTime + delay);
          osc.stop(audioCtx.currentTime + delay + 0.18);
        });
      } catch (e) {}
    }

    function enableSound() {
      playBeep();
      if ("Notification" in window && Notification.permission !== "granted") {
        Notification.requestPermission();
      }
      const btn = document.getElementById('btnSound');
      btn.textContent = "Alert Sound Active";
      btn.style.background = "#34d399";
    }

    function showAlert(msg) {
      playBeep();
      const toast = document.getElementById('toast');
      toast.textContent = msg;
      toast.style.display = 'block';
      setTimeout(() => { toast.style.display = 'none'; }, 7000);

      if ("Notification" in window && Notification.permission === "granted") {
        new Notification("Freedom With Ahmii Alert", { body: msg });
      }
    }

    async function controlScanner(scanner, action) {
      enableSound();
      if (scanner === 'trend') {
        document.getElementById('btnTrendStart').disabled = true;
        document.getElementById('btnTrendStop').disabled = true;
      } else {
        document.getElementById('btnDivStart').disabled = true;
        document.getElementById('btnDivStop').disabled = true;
      }
      await fetch(`/api/${scanner}/${action}`, { method: 'POST' });
      await updateUI();
    }

    async function clearScanner(scanner) {
      await fetch(`/api/${scanner}/clear`, { method: 'POST' });
      if (scanner === 'trend') knownTrend.clear();
      else knownDiv.clear();
      await updateUI();
    }

    async function updateUI() {
      try {
        const res = await fetch('/api/scan/signals');
        const data = await res.json();

        // 1) Trend + HA
        const tSt = data.trend_status || {};
        const tSigs = data.trend_signals || [];
        const tRunning = Boolean(tSt.is_running);
        document.getElementById('btnTrendStart').disabled = tRunning;
        document.getElementById('btnTrendStop').disabled = !tRunning;
        document.getElementById('trendStatusBox').textContent =
          `Status: ${tRunning ? 'SCANNING' : 'STOPPED'} | Pairs: ${tSt.scanned_pairs || 0}/${tSt.total_pairs || 0} | Signals: ${tSt.total_signals || 0} | ${tSt.last_scan_pkt || ''}`;

        tSigs.forEach(s => {
          const key = `T_${s.symbol}_${s.detected_at}`;
          if (!knownTrend.has(key)) {
            knownTrend.add(key);
            if (!isFirstLoad) showAlert(`TREND+HA: ${s.symbol} @ $${s.price} (1H RSI: ${s.rsi_1h})`);
          }
        });

        const tBody = document.getElementById('trendRows');
        if (!tSigs.length) {
          tBody.innerHTML = `<tr><td colspan="8" class="empty">${tRunning ? 'Scanning Spot USDT pairs for 1D & 1H UP Trend + Smoothed HA Green...' : 'Stopped.'}</td></tr>`;
        } else {
          tBody.innerHTML = tSigs.map(s => `
            <tr>
              <td><a class="sym-green" href="https://www.tradingview.com/chart/?symbol=BINANCE:${s.symbol}" target="_blank">${s.symbol} &#8599;</a></td>
              <td>$${s.price}</td>
              <td><strong>${s.trend_status}</strong></td>
              <td>${s.rsi_1d}</td>
              <td><strong>${s.rsi_1h}</strong></td>
              <td><strong>${s.rsi_30m}</strong></td>
              <td>${s.ha_status}</td>
              <td>${s.detected_at}</td>
            </tr>
          `).join('');
        }

        // 2) 1H Divergence
        const dSt = data.div_status || {};
        const dSigs = data.div_signals || [];
        const dRunning = Boolean(dSt.is_running);
        document.getElementById('btnDivStart').disabled = dRunning;
        document.getElementById('btnDivStop').disabled = !dRunning;
        document.getElementById('divStatusBox').textContent =
          `Status: ${dRunning ? 'SCANNING' : 'STOPPED'} | Pairs: ${dSt.scanned_pairs || 0}/${dSt.total_pairs || 0} | Signals: ${dSt.total_signals || 0} | ${dSt.last_scan_pkt || ''}`;

        dSigs.forEach(s => {
          const key = `D_${s.symbol}_${s.detected_at}`;
          if (!knownDiv.has(key)) {
            knownDiv.add(key);
            if (!isFirstLoad) showAlert(`1H DIV: ${s.symbol} @ $${s.price} (1H RSI: ${s.rsi_prev} -> ${s.rsi_now})`);
          }
        });

        const dBody = document.getElementById('divRows');
        if (!dSigs.length) {
          dBody.innerHTML = `<tr><td colspan="8" class="empty">${dRunning ? 'Scanning Spot USDT pairs for 1H Bullish Divergence...' : 'Stopped.'}</td></tr>`;
        } else {
          dBody.innerHTML = dSigs.map(s => `
            <tr>
              <td><a class="sym-blue" href="https://www.tradingview.com/chart/?symbol=BINANCE:${s.symbol}" target="_blank">${s.symbol} &#8599;</a></td>
              <td><strong>${s.type}</strong></td>
              <td>$${s.price}</td>
              <td>${s.rsi_prev} &rarr; <strong>${s.rsi_now}</strong></td>
              <td><strong>${s.rsi_30m}</strong></td>
              <td>${s.low_prev} &rarr; ${s.low_now}</td>
              <td>${s.candles} candles</td>
              <td>${s.detected_at}</td>
            </tr>
          `).join('');
        }

        isFirstLoad = false;
      } catch (e) {
        document.getElementById('trendStatusBox').textContent = 'Error connecting to server.';
        document.getElementById('divStatusBox').textContent = 'Error connecting to server.';
      }
    }

    updateUI();
    setInterval(updateUI, 4000);
  </script>
</body>
</html>"""


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port, workers=1)
