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
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

# ==================== CONFIGURATION ====================
SPOT_APIS = [
    "https://api.binance.com",
    "https://data-api.binance.vision",
]
SCAN_INTERVAL_SEC = int(os.getenv("SCAN_INTERVAL_SEC", "10"))
MAX_SYMBOLS = int(os.getenv("MAX_SYMBOLS", "0"))  # 0 = All Spot USDT pairs
SCAN_WORKERS = int(os.getenv("SCAN_WORKERS", "6"))
SYMBOL_CACHE_TTL_SEC = int(os.getenv("SYMBOL_CACHE_TTL_SEC", "900"))
ALLOW_STOCK_BUSDT = os.getenv("ALLOW_STOCK_BUSDT", "false").lower() == "true"
MIN_COIN_AGE_DAYS = 75
HA_SMOOTH_LEN = 10
PKT_TZ = timezone(timedelta(hours=5))

BLOCKED_BASES = {
    "RLUSD", "USDC", "FDUSD", "DAI", "USDE", "TUSD", "BUSD",
    "PYUSD", "USDP", "EUR", "GBP", "BRL", "AEUR", "EURI",
}
LEVERAGE_SUFFIX_RE = re.compile(r"(UP|DOWN|BULL|BEAR|\d+[LS])$", re.IGNORECASE)

# --- Shared State & Locks ---
_symbol_cache_lock = threading.Lock()
_cached_symbols: List[str] = []
_cached_symbols_ts: float = 0.0

_meta_cache_lock = threading.Lock()
_verified_old_symbols: Set[str] = set()
_too_new_symbols: Set[str] = set()

_stop_scanner = threading.Event()
_thread_scanner: Optional[threading.Thread] = None
_signals_map: Dict[str, Dict[str, Any]] = {}
_scanner_status: Dict[str, Any] = {
    "is_running": False,
    "last_scan_pkt": "Stopped (Click 'Start Scanner')",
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
        _stop_scanner.set()


app = FastAPI(
    title="Freedom With Ahmii - 1D & 1H Trend + Smoothed HA + 1H Div Scanner",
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


# ==================== 1H BULLISH DIVERGENCE LOGIC ====================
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
    min_bars: int = 3,
    max_bars: int = 200,
) -> Optional[Dict[str, Any]]:
    if df_1h is None or df_1h.empty or len(df_1h) < 30:
        return None

    rsi_1h_s = calculate_rsi(df_1h["close"], 14)
    if rsi_1h_s.empty:
        return None

    opens = df_1h["open"].to_numpy(dtype=float)
    lows = df_1h["low"].to_numpy(dtype=float)
    closes = df_1h["close"].to_numpy(dtype=float)
    rsis = rsi_1h_s.to_numpy(dtype=float)

    live_idx = len(df_1h) - 1
    if live_idx - min_bars < 1:
        return None

    curr_low = float(lows[live_idx])
    curr_rsi = float(rsis[live_idx])

    if not (math.isfinite(curr_low) and math.isfinite(curr_rsi)):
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

        # Bullish Divergence: Lower Low in price + Higher Low in RSI
        if not (curr_low < prev_low and curr_rsi > prev_rsi):
            continue

        if not _is_clean_price_trendline(opens, closes, lows, prev_idx, live_idx, prev_low, curr_low):
            continue
        if not _is_clean_rsi_trendline(rsis, prev_idx, live_idx, prev_rsi, curr_rsi):
            continue

        return {
            "div_label": f"BULLISH_DIV ({int(live_idx - prev_idx)}c)",
            "div_rsi_prev": f"{prev_rsi:.1f}",
            "div_low_prev": _fmt_num(prev_low),
        }

    return None


def _spot_get(
    session: requests.Session,
    path: str,
    params: Optional[Dict[str, Any]] = None,
    timeout: int = 15,
) -> Any:
    last_err: Optional[Exception] = None
    for base_url in SPOT_APIS:
        try:
            resp = session.get(f"{base_url}{path}", params=params, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_err = exc
            continue
    if last_err:
        raise last_err
    return None


def fetch_klines(
    session: requests.Session,
    symbol: str,
    interval: str,
    limit: int = 250,
) -> pd.DataFrame:
    raw = _spot_get(
        session,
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


def get_all_spot_usdt_symbols(session: requests.Session) -> List[str]:
    global _cached_symbols, _cached_symbols_ts
    now_ts = time.time()

    with _symbol_cache_lock:
        if _cached_symbols and (now_ts - _cached_symbols_ts) < SYMBOL_CACHE_TTL_SEC:
            return list(_cached_symbols)

    ex_data = _spot_get(session, "/api/v3/exchangeInfo", timeout=20)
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


# ==================== SCANNER LOGIC ====================
def _check_coin_age_and_1d_trend(
    session: requests.Session,
    symbol: str,
) -> Tuple[bool, bool, float]:
    df_1d = fetch_klines(session, symbol, "1d", limit=150)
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

    # 1D Up Trend: Price > EMA20 > EMA50
    is_1d_up = curr_close_1d > ema20_1d > ema50_1d
    return True, is_1d_up, rsi_1d


def scan_and_report_symbol(symbol: str) -> None:
    if _stop_scanner.is_set():
        return

    with _meta_cache_lock:
        if symbol in _too_new_symbols:
            return

    try:
        with requests.Session() as session:
            session.headers.update({"User-Agent": "FreedomWithAhmiiWeb/1D_1H_TREND_HA_DIV"})

            # 1) Coin age & 1D Up Trend
            is_old, is_1d_up, rsi_1d = _check_coin_age_and_1d_trend(session, symbol)
            if not is_old or not is_1d_up:
                return

            time.sleep(0.04)

            # 2) Fetch 1H (250 candles for clean divergence trendlines) and 30m klines
            df_1h = fetch_klines(session, symbol, "1h", limit=250)
            time.sleep(0.04)
            df_30m = fetch_klines(session, symbol, "30m", limit=120)

            if df_1h is None or df_1h.empty or len(df_1h) < 55:
                return
            if df_30m is None or df_30m.empty or len(df_30m) < 30:
                return

            # 3) 1H Up Trend: Price > EMA20 > EMA50
            close_1h = df_1h["close"]
            ema20_1h = float(close_1h.ewm(span=20, adjust=False).mean().iloc[-1])
            ema50_1h = float(close_1h.ewm(span=50, adjust=False).mean().iloc[-1])
            curr_close = float(close_1h.iloc[-1])

            if not (curr_close > ema20_1h > ema50_1h):
                return

            # 4) RSI: 1H RSI between 53 and 56, 30m RSI > 1H RSI
            rsi_1h = float(calculate_rsi(close_1h, 14).iloc[-1])
            rsi_30m = float(calculate_rsi(df_30m["close"], 14).iloc[-1])

            if not all(math.isfinite(v) for v in (rsi_1h, rsi_30m, curr_close)):
                return

            if not (53.0 <= rsi_1h <= 56.0):
                return
            if not (rsi_30m > rsi_1h):
                return

            # 5) Smoothed Heikin Ashi GREEN on 1H and 30m
            if not is_smoothed_heikin_ashi_green(df_1h, HA_SMOOTH_LEN):
                return
            if not is_smoothed_heikin_ashi_green(df_30m, HA_SMOOTH_LEN):
                return

            # 6) 1H Bullish Divergence check
            div_info = _find_1h_bullish_divergence(df_1h)
            if not div_info:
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
                "div_status": div_info["div_label"],
                "detected_at": format_pkt_time(now_dt),
                "created_ts": float(now_dt.timestamp()),
            }

            with _state_lock:
                _signals_map[symbol] = sig
                _scanner_status["total_signals"] = len(_signals_map)
    except Exception:
        pass
    finally:
        with _state_lock:
            if not _stop_scanner.is_set():
                _scanner_status["scanned_pairs"] += 1


def scanner_loop() -> None:
    try:
        while not _stop_scanner.is_set():
            with requests.Session() as session:
                session.headers.update({"User-Agent": "FreedomWithAhmiiWeb/1D_1H_TREND_HA_DIV"})
                symbols = get_all_spot_usdt_symbols(session)

            total = len(symbols)
            with _state_lock:
                _scanner_status["total_pairs"] = total
                _scanner_status["scanned_pairs"] = 0
                _scanner_status["last_scan_pkt"] = f"Scanning {total} Spot USDT pairs..."

            with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as executor:
                futures = {executor.submit(scan_and_report_symbol, sym): sym for sym in symbols}
                for fut in as_completed(futures):
                    if _stop_scanner.is_set():
                        break

            if not _stop_scanner.is_set():
                now_pkt = format_pkt_time(datetime.now(timezone.utc))
                with _state_lock:
                    _scanner_status["scanned_pairs"] = total
                    _scanner_status["last_scan_pkt"] = f"Cycle done ({now_pkt}) — waiting {SCAN_INTERVAL_SEC}s"

            if SCAN_INTERVAL_SEC > 0 and not _stop_scanner.is_set():
                _stop_scanner.wait(SCAN_INTERVAL_SEC)
    except Exception as exc:
        with _state_lock:
            _scanner_status["last_scan_pkt"] = f"Error: {exc}"
    finally:
        with _state_lock:
            _scanner_status["is_running"] = False
            if not _scanner_status["last_scan_pkt"].startswith("Error:"):
                _scanner_status["last_scan_pkt"] = "Stopped"


# ==================== API ENDPOINTS ====================
@app.post("/api/scan/start")
def start_scan() -> JSONResponse:
    global _thread_scanner
    with _state_lock:
        if _thread_scanner is not None and _thread_scanner.is_alive():
            return JSONResponse({"ok": True, "message": "Scanner already running"})
        _stop_scanner.clear()
        _scanner_status["is_running"] = True
        _scanner_status["scanned_pairs"] = 0
        _scanner_status["last_scan_pkt"] = "Starting 1D & 1H Trend + Smoothed HA + 1H Div scan..."
        _thread_scanner = threading.Thread(target=scanner_loop, daemon=True)
        _thread_scanner.start()
    return JSONResponse({"ok": True, "message": "Scanner started"})


@app.post("/api/scan/stop")
def stop_scan() -> JSONResponse:
    with _state_lock:
        _stop_scanner.set()
        _scanner_status["is_running"] = False
        _scanner_status["last_scan_pkt"] = "Stopping..."
    return JSONResponse({"ok": True, "message": "Scanner stopped"})


@app.post("/api/scan/clear")
def clear_signals() -> JSONResponse:
    with _state_lock:
        _signals_map.clear()
        _scanner_status["total_signals"] = 0
    return JSONResponse({"ok": True, "message": "Signals cleared"})


@app.get("/api/scan/signals")
def get_signals() -> JSONResponse:
    with _state_lock:
        signals = sorted(
            _signals_map.values(),
            key=lambda x: x.get("created_ts", 0.0),
            reverse=True,
        )
        return JSONResponse({
            "status": dict(_scanner_status),
            "signals": signals,
        })


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"ok": True})


# ==================== WEB DASHBOARD WITH LIVE ALERT ====================
@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Freedom With Ahmii — 1D &amp; 1H Trend + Smoothed HA + 1H Div Scanner</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0b0f19; color: #e5e7eb; margin: 0; padding: 18px; min-height: 100vh; }
    .wrap { max-width: 1360px; margin: 0 auto; }
    .box { background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 16px; margin-bottom: 24px; }
    .box-header { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }
    h2 { font-size: 1.05rem; margin: 0; color: #34d399; }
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
    th { background: #1f2937; color: #34d399; }
    .sym-link { color: #34d399; text-decoration: none; font-weight: 700; }
    .sym-link:hover { text-decoration: underline; }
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
    <div class="box">
      <div class="box-header">
        <h2>Spot USDT Scanner (1D &amp; 1H UP Trend • 1H RSI 53–56 • 30m RSI &gt; 1H RSI • Smoothed HA Green • 1H Bullish Div)</h2>
        <div class="controls">
          <button id="btnSound" class="btn-sound" onclick="enableSound()">Enable Sound Alert</button>
          <button id="btnStart" class="btn-start" onclick="control('start')">Start Scanner</button>
          <button id="btnStop" class="btn-stop" onclick="control('stop')" disabled>Stop Scanner</button>
          <button id="btnClear" class="btn-clear" onclick="clearSignals()">Clear</button>
        </div>
      </div>
      <div class="meta" id="statusBox">Loading status...</div>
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
            <th>1H Div</th>
            <th>Detected (PKT)</th>
          </tr>
        </thead>
        <tbody id="rows">
          <tr><td colspan="9" class="empty">Click "Start Scanner" to begin scanning.</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <div id="toast" class="toast"></div>

  <script>
    let knownSignals = new Set();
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

    function showAlert(signal) {
      playBeep();
      const msg = `SIGNAL DETECTED: ${signal.symbol} @ $${signal.price} (1H RSI: ${signal.rsi_1h})`;
      const toast = document.getElementById('toast');
      toast.textContent = msg;
      toast.style.display = 'block';
      setTimeout(() => { toast.style.display = 'none'; }, 7000);

      if ("Notification" in window && Notification.permission === "granted") {
        new Notification("Freedom With Ahmii Alert", { body: msg });
      }
    }

    async function control(action) {
      enableSound();
      document.getElementById('btnStart').disabled = true;
      document.getElementById('btnStop').disabled = true;
      await fetch('/api/scan/' + action, { method: 'POST' });
      await updateUI();
    }

    async function clearSignals() {
      await fetch('/api/scan/clear', { method: 'POST' });
      knownSignals.clear();
      await updateUI();
    }

    async function updateUI() {
      try {
        const res = await fetch('/api/scan/signals');
        const data = await res.json();
        const st = data.status || {};
        const signals = data.signals || [];
        const running = Boolean(st.is_running);

        document.getElementById('btnStart').disabled = running;
        document.getElementById('btnStop').disabled = !running;
        document.getElementById('statusBox').textContent =
          `Status: ${running ? 'SCANNING' : 'STOPPED'} | Pairs: ${st.scanned_pairs || 0}/${st.total_pairs || 0} | Signals: ${st.total_signals || 0} | ${st.last_scan_pkt || ''}`;

        signals.forEach(s => {
          const sigKey = `${s.symbol}_${s.detected_at}`;
          if (!knownSignals.has(sigKey)) {
            knownSignals.add(sigKey);
            if (!isFirstLoad) {
              showAlert(s);
            }
          }
        });
        isFirstLoad = false;

        const tbody = document.getElementById('rows');
        if (!signals.length) {
          tbody.innerHTML = `<tr><td colspan="9" class="empty">${running ? 'Scanning Spot USDT pairs for 1D & 1H UP Trend + Smoothed HA Green + 1H Div...' : 'Stopped.'}</td></tr>`;
          return;
        }

        tbody.innerHTML = signals.map(s => `
          <tr>
            <td><a class="sym-link" href="https://www.tradingview.com/chart/?symbol=BINANCE:${s.symbol}" target="_blank">${s.symbol} &#8599;</a></td>
            <td>$${s.price}</td>
            <td><strong>${s.trend_status}</strong></td>
            <td>${s.rsi_1d}</td>
            <td><strong>${s.rsi_1h}</strong></td>
            <td><strong>${s.rsi_30m}</strong></td>
            <td>${s.ha_status}</td>
            <td><strong>${s.div_status || 'N/A'}</strong></td>
            <td>${s.detected_at}</td>
          </tr>
        `).join('');
      } catch (e) {
        document.getElementById('statusBox').textContent = 'Error connecting to server.';
      }
    }

    updateUI();
    setInterval(updateUI, 4000);
  </script>
</body>
</html>"""


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
