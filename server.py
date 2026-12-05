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
from fastapi.responses import HTMLResponse, Response

# ==================== CONFIGURATION ====================
MARKET_TYPE = os.getenv("MARKET_TYPE", "SPOT").upper()
BASE_URL = (
    "https://fapi.binance.com"
    if MARKET_TYPE == "FUTURES"
    else "https://data-api.binance.vision"
)
SPOT_APIS = ["https://data-api.binance.vision", "https://api.binance.com"]

SCAN_INTERVAL_SEC = int(os.getenv("SCAN_INTERVAL_SEC", "5"))
MAX_SYMBOLS = int(os.getenv("MAX_SYMBOLS", "0"))
MIN_QUOTE_VOLUME = float(os.getenv("MIN_QUOTE_VOLUME", "0"))
SCAN_WORKERS = int(os.getenv("SCAN_WORKERS", "4"))
SYMBOL_CACHE_TTL_SEC = int(os.getenv("SYMBOL_CACHE_TTL_SEC", "900"))
ALLOW_STOCK_BUSDT = os.getenv("ALLOW_STOCK_BUSDT", "false").lower() == "true"
MIN_COIN_AGE_DAYS = int(os.getenv("MIN_COIN_AGE_DAYS", "75"))
HA_SMOOTH_LEN = int(os.getenv("HA_SMOOTH_LEN", "10"))
PKT_TZ = timezone(timedelta(hours=5))

BLOCKED_BASES = {
    "RLUSD", "USDC", "FDUSD", "DAI", "USDE", "TUSD", "BUSD",
    "PYUSD", "USDP", "EUR", "GBP", "BRL", "AEUR", "EURI",
}
LEVERAGE_SUFFIX_RE = re.compile(r"(UP|DOWN|BULL|BEAR|\d+[LS])$", re.IGNORECASE)

_stop_div = threading.Event()
_thread_div: Optional[threading.Thread] = None
_div_signals_map: Dict[str, Dict[str, Any]] = {}
_div_status: Dict[str, Any] = {
    "is_running": False,
    "last_scan_pkt": "Stopped",
    "scanned_pairs": 0,
    "total_pairs": 0,
    "total_signals": 0,
    "market": MARKET_TYPE,
}

_stop_gain = threading.Event()
_thread_gain: Optional[threading.Thread] = None
_gain_signals_map: Dict[str, Dict[str, Any]] = {}
_gain_status: Dict[str, Any] = {
    "is_running": False,
    "last_scan_pkt": "Stopped",
    "scanned_pairs": 0,
    "total_pairs": 0,
    "total_signals": 0,
    "market": "SPOT USDT (ALL)",
}

_control_lock = threading.Lock()
_state_lock = threading.Lock()
_symbol_cache_lock = threading.Lock()
_cached_symbols: List[str] = []
_cached_symbols_ts: float = 0.0

_meta_cache_lock = threading.Lock()
_too_new_symbols: Set[str] = set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        yield
    finally:
        _stop_div.set()
        _stop_gain.set()


app = FastAPI(title="Freedom With Ahmii Scanner", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _clean_num(val: Any) -> Any:
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return 0.0
    if isinstance(val, (np.floating, np.integer)):
        v = val.item()
        return 0.0 if isinstance(v, float) and (math.isnan(v) or math.isinf(v)) else v
    if isinstance(val, dict):
        return {str(k): _clean_num(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_clean_num(v) for v in val]
    return val


def safe_json(payload: Any, status_code: int = 200) -> Response:
    return Response(
        content=json.dumps(_clean_num(payload), ensure_ascii=False),
        media_type="application/json",
        status_code=status_code,
    )


def is_allowed_spot_usdt(symbol: str) -> bool:
    if not symbol or not symbol.endswith("USDT"):
        return False
    base = symbol[:-4].upper()
    if not base or base in BLOCKED_BASES or LEVERAGE_SUFFIX_RE.search(base):
        return False
    if not ALLOW_STOCK_BUSDT and len(base) > 2 and base.endswith("B"):
        return False
    return True


def now_pkt_str() -> str:
    return datetime.now(timezone.utc).astimezone(PKT_TZ).strftime("%Y-%m-%d %I:%M:%S %p PKT")


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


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

    ha_open_sm = pd.Series(ha_open).ewm(span=smooth_len, adjust=False).mean().iloc[-1]
    ha_close_sm = pd.Series(ha_close).ewm(span=smooth_len, adjust=False).mean().iloc[-1]
    return bool(math.isfinite(ha_open_sm) and math.isfinite(ha_close_sm) and ha_close_sm >= ha_open_sm)


def _spot_get(
    session: requests.Session,
    path: str,
    params: Optional[Dict[str, Any]] = None,
    timeout: int = 15,
) -> Any:
    last_err: Optional[Exception] = None
    for url in SPOT_APIS:
        try:
            r = session.get(f"{url}{path}", params=params, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last_err = exc
    if last_err:
        raise last_err
    return None


def fetch_klines(
    session: requests.Session,
    symbol: str,
    interval: str,
    base_url: str = "https://data-api.binance.vision",
    limit: int = 150,
) -> pd.DataFrame:
    if "fapi." in base_url:
        r = session.get(
            f"{base_url}/fapi/v1/klines",
            params={"symbol": symbol, "interval": interval, "limit": limit},
            timeout=12,
        )
        r.raise_for_status()
        raw = r.json()
    else:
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
        "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore",
    ]
    df = pd.DataFrame(raw, columns=cols)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(subset=["open", "high", "low", "close"], inplace=True)
    return df


def get_spot_usdt_symbols(session: requests.Session) -> List[str]:
    global _cached_symbols, _cached_symbols_ts
    now_ts = time.time()
    with _symbol_cache_lock:
        if _cached_symbols and (now_ts - _cached_symbols_ts) < SYMBOL_CACHE_TTL_SEC:
            return list(_cached_symbols)

    ex = _spot_get(session, "/api/v3/exchangeInfo", timeout=20)
    syms = [
        item.get("symbol", "")
        for item in (ex or {}).get("symbols", [])
        if item.get("status") == "TRADING"
        and item.get("isSpotTradingAllowed", True)
        and item.get("quoteAsset") == "USDT"
        and is_allowed_spot_usdt(item.get("symbol", ""))
    ]
    syms = sorted(set(syms))
    if MAX_SYMBOLS > 0:
        syms = syms[:MAX_SYMBOLS]
    with _symbol_cache_lock:
        if syms:
            _cached_symbols = list(syms)
            _cached_symbols_ts = now_ts
    return syms


def _find_1h_divergence(df_1h: pd.DataFrame, df_30m: pd.DataFrame) -> Optional[Dict[str, Any]]:
    if df_1h is None or len(df_1h) < 30 or df_30m is None or len(df_30m) < 20:
        return None
    rsi_1h = calculate_rsi(df_1h["close"], 14).to_numpy(dtype=float)
    rsi_30m_now = float(calculate_rsi(df_30m["close"], 14).iloc[-1])
    lows = df_1h["low"].to_numpy(dtype=float)
    closes = df_1h["close"].to_numpy(dtype=float)
    idx = len(df_1h) - 1
    curr_low, curr_close, curr_rsi = float(lows[idx]), float(closes[idx]), float(rsi_1h[idx])
    if not all(math.isfinite(x) for x in (curr_low, curr_close, curr_rsi, rsi_30m_now)):
        return None
    if not (25.0 <= curr_rsi <= 40.0 and rsi_30m_now > curr_rsi):
        return None

    for prev in range(idx - 3, max(0, idx - 200) - 1, -1):
        if np.isnan(rsi_1h[prev]):
            continue
        prev_low, prev_rsi = float(lows[prev]), float(rsi_1h[prev])
        left_ok = prev == 0 or prev_low <= lows[prev - 1]
        right_ok = prev_low <= lows[prev + 1]
        if left_ok and right_ok and curr_low < prev_low and curr_rsi > prev_rsi:
            return {
                "type": "REGULAR_BULLISH",
                "price": f"{curr_close:.8f}".rstrip("0").rstrip("."),
                "rsi_prev": f"{prev_rsi:.1f}",
                "rsi_now": f"{curr_rsi:.1f}",
                "rsi_30m": f"{rsi_30m_now:.1f}",
                "low_prev": f"{prev_low:.8f}".rstrip("0").rstrip("."),
                "low_now": f"{curr_low:.8f}".rstrip("0").rstrip("."),
                "candles": int(idx - prev),
            }
    return None


def _scan_div_sym(sym: str) -> Optional[Dict[str, Any]]:
    if _stop_div.is_set():
        return None
    s = requests.Session()
    try:
        df_1h = fetch_klines(s, sym, "1h", limit=220)
        df_30m = fetch_klines(s, sym, "30m", limit=100)
        sig = _find_1h_divergence(df_1h, df_30m)
        if not sig:
            return None
        sig["symbol"] = sym
        sig["detected_at"] = now_pkt_str()
        sig["created_ts"] = time.time()
        return sig
    except Exception:
        return None
    finally:
        s.close()


def _div_loop() -> None:
    setup = requests.Session()
    while not _stop_div.is_set():
        try:
            syms = get_spot_usdt_symbols(setup)
            with _state_lock:
                _div_status.update({
                    "total_pairs": len(syms),
                    "scanned_pairs": 0,
                    "last_scan_pkt": f"Scanning {len(syms)} Spot USDT pairs...",
                })
            done = 0
            with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as ex:
                futs = {ex.submit(_scan_div_sym, sym): sym for sym in syms}
                for fut in as_completed(futs):
                    if _stop_div.is_set():
                        break
                    res = fut.result()
                    if res:
                        with _state_lock:
                            _div_signals_map[f"{res['symbol']}:{res['type']}"] = res
                            _div_status["total_signals"] = len(_div_signals_map)
                    done += 1
                    if done % 10 == 0 or done == len(syms):
                        with _state_lock:
                            _div_status["scanned_pairs"] = done
            if not _stop_div.is_set():
                with _state_lock:
                    _div_status.update({
                        "scanned_pairs": len(syms),
                        "last_scan_pkt": f"Cycle done ({now_pkt_str()})",
                    })
        except Exception as exc:
            with _state_lock:
                _div_status["last_scan_pkt"] = f"Error: {exc}"
        if SCAN_INTERVAL_SEC > 0 and not _stop_div.is_set():
            _stop_div.wait(SCAN_INTERVAL_SEC)
    setup.close()
    with _state_lock:
        _div_status.update({"is_running": False, "last_scan_pkt": "Stopped"})


def _scan_trend_sym(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    sym = item["symbol"]
    if _stop_gain.is_set():
        return None
    with _meta_cache_lock:
        if sym in _too_new_symbols:
            return None

    s = requests.Session()
    try:
        df_1d = fetch_klines(s, sym, "1d", limit=100)
        if df_1d is None or len(df_1d) < MIN_COIN_AGE_DAYS:
            with _meta_cache_lock:
                _too_new_symbols.add(sym)
            return None

        c1d = df_1d["close"]
        ema20_1d = float(c1d.ewm(span=20, adjust=False).mean().iloc[-1])
        ema50_1d = float(c1d.ewm(span=50, adjust=False).mean().iloc[-1])
        close_1d = float(c1d.iloc[-1])
        rsi_1d = float(calculate_rsi(c1d, 14).iloc[-1])
        if not (math.isfinite(ema20_1d) and math.isfinite(ema50_1d) and math.isfinite(rsi_1d)):
            return None
        if not (close_1d > ema20_1d > ema50_1d and rsi_1d > 50.0):
            return None

        df_1h = fetch_klines(s, sym, "1h", limit=120)
        df_30m = fetch_klines(s, sym, "30m", limit=120)
        if df_1h is None or len(df_1h) < 55 or df_30m is None or len(df_30m) < 30:
            return None

        c1h = df_1h["close"]
        ema20_1h = float(c1h.ewm(span=20, adjust=False).mean().iloc[-1])
        ema50_1h = float(c1h.ewm(span=50, adjust=False).mean().iloc[-1])
        curr_close = float(c1h.iloc[-1])
        if not (curr_close > ema20_1h > ema50_1h):
            return None

        rsi_1h_s = calculate_rsi(c1h, 14)
        rsi_1h_now = float(rsi_1h_s.iloc[-1])
        rsi_1h_prev = float(rsi_1h_s.iloc[-2])
        rsi_30m_now = float(calculate_rsi(df_30m["close"], 14).iloc[-1])
        if not all(math.isfinite(x) for x in (rsi_1h_now, rsi_1h_prev, rsi_30m_now)):
            return None

        if not (51.0 <= rsi_1h_now <= 56.0 and rsi_1h_now > rsi_1h_prev and rsi_30m_now > rsi_1h_now):
            return None

        if not (is_smoothed_heikin_ashi_green(df_1h) and is_smoothed_heikin_ashi_green(df_30m)):
            return None

        pct = item["pct_change"]
        return {
            "symbol": sym,
            "change_24h": f"+{pct:.2f}%" if pct >= 0 else f"{pct:.2f}%",
            "price": f"{curr_close:.8f}".rstrip("0").rstrip("."),
            "rsi_1d": f"{rsi_1d:.1f}",
            "rsi_1h_prev": f"{rsi_1h_prev:.1f}",
            "rsi_1h_now": f"{rsi_1h_now:.1f}",
            "rsi_30m": f"{rsi_30m_now:.1f}",
            "ha_status": "1H & 30m GREEN",
            "detected_at": now_pkt_str(),
            "created_ts": time.time(),
        }
    except Exception:
        return None
    finally:
        s.close()


def _gainers_loop() -> None:
    setup = requests.Session()
    while not _stop_gain.is_set():
        try:
            allowed = set(get_spot_usdt_symbols(setup))
            tickers = _spot_get(setup, "/api/v3/ticker/24hr", timeout=20) or []
            pct_map = {
                t.get("symbol"): float(t.get("priceChangePercent", 0.0))
                for t in tickers
                if t.get("symbol") in allowed
            }
            coins = sorted(
                [{"symbol": s, "pct_change": pct_map.get(s, 0.0)} for s in allowed],
                key=lambda x: x["pct_change"],
                reverse=True,
            )
            if MAX_SYMBOLS > 0:
                coins = coins[:MAX_SYMBOLS]

            with _state_lock:
                _gain_status.update({
                    "total_pairs": len(coins),
                    "scanned_pairs": 0,
                    "last_scan_pkt": f"Scanning {len(coins)} Spot USDT coins...",
                })
            done = 0
            with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as ex:
                futs = {ex.submit(_scan_trend_sym, c): c["symbol"] for c in coins}
                for fut in as_completed(futs):
                    if _stop_gain.is_set():
                        break
                    res = fut.result()
                    if res:
                        with _state_lock:
                            _gain_signals_map[res["symbol"]] = res
                            _gain_status["total_signals"] = len(_gain_signals_map)
                    done += 1
                    if done % 10 == 0 or done == len(coins):
                        with _state_lock:
                            _gain_status["scanned_pairs"] = done
            if not _stop_gain.is_set():
                with _state_lock:
                    _gain_status.update({
                        "scanned_pairs": len(coins),
                        "last_scan_pkt": f"Cycle done ({now_pkt_str()})",
                    })
        except Exception as exc:
            with _state_lock:
                _gain_status["last_scan_pkt"] = f"Error: {exc}"
        if SCAN_INTERVAL_SEC > 0 and not _stop_gain.is_set():
            _stop_gain.wait(SCAN_INTERVAL_SEC)
    setup.close()
    with _state_lock:
        _gain_status.update({"is_running": False, "last_scan_pkt": "Stopped"})


@app.post("/api/div/start")
def api_div_start() -> Response:
    global _thread_div
    with _control_lock:
        if _thread_div is None or not _thread_div.is_alive():
            _stop_div.clear()
            with _state_lock:
                _div_status.update({"is_running": True, "scanned_pairs": 0, "last_scan_pkt": "Starting..."})
            _thread_div = threading.Thread(target=_div_loop, daemon=True)
            _thread_div.start()
    return safe_json({"ok": True})


@app.post("/api/div/stop")
def api_div_stop() -> Response:
    _stop_div.set()
    with _state_lock:
        _div_status.update({"is_running": False, "last_scan_pkt": "Stopped"})
    return safe_json({"ok": True})


@app.post("/api/div/clear")
def api_div_clear() -> Response:
    with _state_lock:
        _div_signals_map.clear()
        _div_status["total_signals"] = 0
    return safe_json({"ok": True})


@app.post("/api/gain/start")
def api_gain_start() -> Response:
    global _thread_gain
    with _control_lock:
        if _thread_gain is None or not _thread_gain.is_alive():
            _stop_gain.clear()
            with _state_lock:
                _gain_status.update({"is_running": True, "scanned_pairs": 0, "last_scan_pkt": "Starting..."})
            _thread_gain = threading.Thread(target=_gainers_loop, daemon=True)
            _thread_gain.start()
    return safe_json({"ok": True})


@app.post("/api/gain/stop")
def api_gain_stop() -> Response:
    _stop_gain.set()
    with _state_lock:
        _gain_status.update({"is_running": False, "last_scan_pkt": "Stopped"})
    return safe_json({"ok": True})


@app.post("/api/gain/clear")
def api_gain_clear() -> Response:
    with _state_lock:
        _gain_signals_map.clear()
        _gain_status["total_signals"] = 0
    return safe_json({"ok": True})


@app.get("/health")
def health() -> Response:
    with _state_lock:
        return safe_json({
            "ok": True,
            "divergence": dict(_div_status),
            "gainers": dict(_gain_status),
        })


@app.get("/api/signals")
def api_signals() -> Response:
    with _state_lock:
        div_list = sorted(
            _div_signals_map.values(),
            key=lambda x: float(x.get("created_ts") or 0.0),
            reverse=True,
        )
        gain_list = sorted(
            _gain_signals_map.values(),
            key=lambda x: float(x.get("created_ts") or 0.0),
            reverse=True,
        )
        return safe_json({
            "divergence": {"status": dict(_div_status), "signals": div_list},
            "gainers": {"status": dict(_gain_status), "signals": gain_list},
        })


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Freedom With Ahmii Scanner</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0b0f19; color: #e5e7eb; margin: 0; padding: 18px; }
  .wrap { max-width: 1200px; margin: 0 auto; display: flex; flex-direction: column; gap: 22px; }
  .box { background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 16px; }
  .top { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
  h2 { font-size: 1.05rem; margin: 0; color: #38bdf8; }
  h2.g { color: #34d399; }
  button { border: none; padding: 8px 14px; border-radius: 8px; font-weight: 700; cursor: pointer; }
  .start { background: #10b981; color: #052e16; }
  .stop { background: #ef4444; color: #fff; }
  .clear { background: #374151; color: #f9fafb; }
  .meta { font-size: 0.84rem; color: #9ca3af; background: #0b0f19; padding: 8px 12px; border-radius: 8px; margin-bottom: 10px; }
  table { width: 100%; border-collapse: collapse; background: #0b0f19; }
  th, td { padding: 9px 11px; text-align: left; border-bottom: 1px solid #1f2937; font-size: 0.85rem; }
  th { background: #1f2937; color: #93c5fd; }
  a { color: #f8fafc; text-decoration: none; font-weight: 700; }
  .empty { text-align: center; padding: 20px; color: #9ca3af; }
</style>
</head>
<body>
<div class="wrap">
  <div class="box">
    <div class="top">
      <h2>1H Bullish Divergence (RSI 25–40 &bull; 30m RSI &gt; 1H RSI)</h2>
      <div>
        <button id="bDivStart" class="start" onclick="act('div','start')">Start Divergence</button>
        <button id="bDivStop" class="stop" onclick="act('div','stop')" disabled>Stop Divergence</button>
        <button class="clear" onclick="act('div','clear')">Clear</button>
      </div>
    </div>
    <div class="meta" id="mDiv">Stopped</div>
    <table>
      <thead><tr><th>Symbol</th><th>Price</th><th>1H RSI</th><th>30m RSI</th><th>Lows</th><th>Candles</th><th>Time (PKT)</th></tr></thead>
      <tbody id="tDiv"><tr><td colspan="7" class="empty">No signals</td></tr></tbody>
    </table>
  </div>

  <div class="box">
    <div class="top">
      <h2 class="g">Spot USDT Trend Scanner (1D &amp; 1H UP &bull; 1H RSI 51–56 Rising &bull; 30m RSI &gt; 1H RSI &bull; Smoothed HA Green)</h2>
      <div>
        <button id="bGainStart" class="start" onclick="act('gain','start')">Start Scanner</button>
        <button id="bGainStop" class="stop" onclick="act('gain','stop')" disabled>Stop Scanner</button>
        <button class="clear" onclick="act('gain','clear')">Clear</button>
      </div>
    </div>
    <div class="meta" id="mGain">Stopped</div>
    <table>
      <thead><tr><th>Symbol</th><th>24h %</th><th>Price</th><th>Trend</th><th>1D RSI</th><th>1H RSI</th><th>30m RSI</th><th>HA</th><th>Time (PKT)</th></tr></thead>
      <tbody id="tGain"><tr><td colspan="9" class="empty">No signals</td></tr></tbody>
    </table>
  </div>
</div>
<script>
async function act(k, a) {
  await fetch(`/api/${k}/${a}`, { method: 'POST' });
  load();
}
async function load() {
  try {
    const r = await fetch('/api/signals');
    const d = await r.json();
    const ds = d.divergence.status, dl = d.divergence.signals;
    document.getElementById('bDivStart').disabled = ds.is_running;
    document.getElementById('bDivStop').disabled = !ds.is_running;
    document.getElementById('mDiv').textContent = `Running: ${ds.is_running} | Pairs: ${ds.scanned_pairs}/${ds.total_pairs} | Signals: ${ds.total_signals} | ${ds.last_scan_pkt}`;
    document.getElementById('tDiv').innerHTML = dl.length ? dl.map(s => `<tr><td><a href="https://gocharting.com/terminal?ticker=BINANCE:${s.symbol}" target="_blank">${s.symbol}</a></td><td>$${s.price}</td><td>${s.rsi_prev} &rarr; <b>${s.rsi_now}</b></td><td><b>${s.rsi_30m}</b></td><td>${s.low_prev} &rarr; ${s.low_now}</td><td>${s.candles}</td><td>${s.detected_at}</td></tr>`).join('') : '<tr><td colspan="7" class="empty">No signals</td></tr>';

    const gs = d.gainers.status, gl = d.gainers.signals;
    document.getElementById('bGainStart').disabled = gs.is_running;
    document.getElementById('bGainStop').disabled = !gs.is_running;
    document.getElementById('mGain').textContent = `Running: ${gs.is_running} | Coins: ${gs.scanned_pairs}/${gs.total_pairs} | Signals: ${gs.total_signals} | ${gs.last_scan_pkt}`;
    document.getElementById('tGain').innerHTML = gl.length ? gl.map(s => `<tr><td><a href="https://gocharting.com/terminal?ticker=BINANCE:${s.symbol}" target="_blank">${s.symbol}</a></td><td>${s.change_24h}</td><td>$${s.price}</td><td>1D &amp; 1H UP</td><td>${s.rsi_1d}</td><td>${s.rsi_1h_prev} &rarr; <b>${s.rsi_1h_now}</b></td><td><b>${s.rsi_30m}</b></td><td>${s.ha_status}</td><td>${s.detected_at}</td></tr>`).join('') : '<tr><td colspan="9" class="empty">No signals</td></tr>';
  } catch (e) {
    document.getElementById('mDiv').textContent = 'Error: ' + e.message;
  }
}
load();
setInterval(load, 5000);
</script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
