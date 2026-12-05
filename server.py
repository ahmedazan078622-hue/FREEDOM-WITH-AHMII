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
SCAN_INTERVAL_SEC = int(os.getenv("SCAN_INTERVAL_SEC", "8"))
MAX_SYMBOLS = int(os.getenv("MAX_SYMBOLS", "0"))  # 0 = All Spot USDT pairs
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "25"))
SCAN_WORKERS = int(os.getenv("SCAN_WORKERS", "3"))
SYMBOL_CACHE_TTL_SEC = int(os.getenv("SYMBOL_CACHE_TTL_SEC", "180"))  # Refresh for new listings
ALLOW_STOCK_BUSDT = os.getenv("ALLOW_STOCK_BUSDT", "false").lower() == "true"
PKT_TZ = timezone(timedelta(hours=5))

BLOCKED_BASES = {
    "RLUSD", "USDC", "FDUSD", "DAI", "USDE", "TUSD", "BUSD",
    "PYUSD", "USDP", "EUR", "GBP", "BRL", "AEUR", "EURI",
}
LEVERAGE_SUFFIX_RE = re.compile(r"(UP|DOWN|BULL|BEAR|\d+[LS])$", re.IGNORECASE)

app = FastAPI(title="Freedom With Ahmii - V1 Scanner")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_symbol_cache_lock = threading.Lock()
_cached_symbols: List[str] = []
_cached_symbols_ts: float = 0.0

_stop_v1 = threading.Event()
_thread_v1: Optional[threading.Thread] = None
_v1_signals_map: Dict[str, Dict[str, Any]] = {}
_v1_status: Dict[str, Any] = {
    "is_running": False,
    "last_scan_pkt": "Stopped (Click 'Start V1')",
    "scanned_pairs": 0,
    "total_pairs": 0,
    "total_signals": 0,
}
_state_lock = threading.Lock()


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


def calculate_heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    ha_df = pd.DataFrame(index=df.index)
    ha_df["close"] = (df["open"] + df["high"] + df["low"] + df["close"]) / 4.0
    ha_df["open"] = df["open"].iloc[0]
    for i in range(1, len(df)):
        ha_df.iloc[i, ha_df.columns.get_loc("open")] = (
            ha_df.iloc[i - 1]["open"] + ha_df.iloc[i - 1]["close"]
        ) / 2.0
    ha_df["high"] = df[["high", "open", "close"]].max(axis=1)
    ha_df["low"] = df[["low", "open", "close"]].min(axis=1)
    return ha_df


def calculate_smoothed_heikin_ashi(df: pd.DataFrame, smooth_len: int = 10) -> pd.DataFrame:
    smooth_df = pd.DataFrame(index=df.index)
    for col in ["open", "high", "low", "close"]:
        smooth_df[col] = df[col].ewm(span=smooth_len, adjust=False).mean()
    return calculate_heikin_ashi(smooth_df)


def fetch_klines(
    session: requests.Session,
    symbol: str,
    interval: str,
    base_url: str,
    limit: int = 30,
) -> pd.DataFrame:
    endpoint = "/fapi/v1/klines" if "fapi." in base_url else "/api/v3/klines"
    url = f"{base_url}{endpoint}"
    resp = session.get(
        url,
        params={"symbol": symbol, "interval": interval, "limit": limit},
        timeout=8,
    )
    resp.raise_for_status()
    raw = resp.json()
    if not raw:
        return pd.DataFrame()

    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore",
    ]
    df = pd.DataFrame(raw, columns=cols)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["open", "high", "low", "close"])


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
            if status == "TRADING" and quote == "USDT" and is_allowed_spot_usdt_symbol(sym):
                symbols.append(sym)

        # Keep reverse-sorted / recent first or standard sorted so newly added/alpha pairs get picked up regularly
        symbols = sorted(set(symbols))
        if MAX_SYMBOLS > 0:
            symbols = symbols[:MAX_SYMBOLS]

        with _symbol_cache_lock:
            if symbols:
                _cached_symbols = list(symbols)
                _cached_symbols_ts = now_ts
        return symbols

    resp = session.get(f"{base_url}/fapi/v1/ticker/24hr", timeout=15)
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
        valid.append((sym, q_vol))
    valid.sort(key=lambda x: x[1], reverse=True)
    names = [s[0] for s in valid]
    final_names = names[:MAX_SYMBOLS] if MAX_SYMBOLS > 0 else names

    with _symbol_cache_lock:
        if final_names:
            _cached_symbols = list(final_names)
            _cached_symbols_ts = now_ts
    return final_names


def is_trend_up(df: pd.DataFrame) -> bool:
    if len(df) < 5:
        return False
    return bool(df["close"].iloc[-1] > df["close"].iloc[-5])


def scan_v1_symbol(symbol: str, base_url: str) -> Optional[Dict[str, Any]]:
    if _stop_v1.is_set():
        return None
    try:
        with requests.Session() as session:
            session.headers.update({"User-Agent": "FreedomWithAhmiiV1/3.0"})
            df_1d = fetch_klines(session, symbol, "1d", base_url, limit=15)
            df_1h = fetch_klines(session, symbol, "1h", base_url, limit=30)
            df_30m = fetch_klines(session, symbol, "30m", base_url, limit=30)

        # Allow newer coins if they have enough candles for indicators, else skip safely
        if len(df_1d) < 2 or len(df_1h) < 15 or len(df_30m) < 15:
            return None

        # 1. 1D اور 1H ٹرینڈ UP
        if not is_trend_up(df_1d) or not is_trend_up(df_1h):
            return None

        # 2. 1H پر Smoothed Heikin Ashi گرین
        sha_1h = calculate_smoothed_heikin_ashi(df_1h, smooth_len=10)
        last_sha_1h = sha_1h.iloc[-1]
        if not (last_sha_1h["close"] > last_sha_1h["open"]):
            return None

        # 3. 1H پر RSI 51 سے 56 کے درمیان
        rsi_1h = float(calculate_rsi(df_1h["close"], 14).iloc[-1])
        if not (51.0 <= rsi_1h <= 56.0):
            return None

        # 4. 30m Pre-check: RSI > 1H RSI اور Heikin Ashi گرین
        rsi_30m = float(calculate_rsi(df_30m["close"], 14).iloc[-1])
        if not (rsi_30m > rsi_1h):
            return None

        ha_30m = calculate_heikin_ashi(df_30m)
        last_ha_30m = ha_30m.iloc[-1]
        if not (last_ha_30m["close"] > last_ha_30m["open"]):
            return None

        now_dt = datetime.now(timezone.utc)
        return {
            "symbol": symbol,
            "price": f"{df_1h['close'].iloc[-1]:.8f}".rstrip("0").rstrip("."),
            "rsi_1h": f"{rsi_1h:.2f}",
            "rsi_30m": f"{rsi_30m:.2f}",
            "detected_at": format_pkt_time(now_dt),
            "created_ts": now_dt.timestamp(),
        }
    except Exception:
        return None


def v1_loop() -> None:
    try:
        while not _stop_v1.is_set():
            with requests.Session() as session:
                session.headers.update({"User-Agent": "FreedomWithAhmiiV1/3.0"})
                symbols = get_all_spot_usdt_symbols(session, BASE_URL)

            total = len(symbols)
            with _state_lock:
                _v1_status["total_pairs"] = total
                _v1_status["scanned_pairs"] = 0
                _v1_status["last_scan_pkt"] = f"Scanning all {total} Spot USDT pairs..."

            completed = 0
            for start_idx in range(0, total, BATCH_SIZE):
                if _stop_v1.is_set():
                    break
                batch = symbols[start_idx:start_idx + BATCH_SIZE]
                with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as executor:
                    futures = {executor.submit(scan_v1_symbol, sym, BASE_URL): sym for sym in batch}
                    for fut in as_completed(futures):
                        if _stop_v1.is_set():
                            break
                        res = fut.result()
                        completed += 1
                        with _state_lock:
                            if res:
                                _v1_signals_map[res["symbol"]] = res
                                _v1_status["total_signals"] = len(_v1_signals_map)
                            if completed % 15 == 0 or completed == total:
                                _v1_status["scanned_pairs"] = completed
                time.sleep(0.1)

            if not _stop_v1.is_set():
                now_pkt = format_pkt_time(datetime.now(timezone.utc))
                with _state_lock:
                    _v1_status["scanned_pairs"] = total
                    _v1_status["last_scan_pkt"] = f"All {total} pairs done ({now_pkt}) — next in {SCAN_INTERVAL_SEC}s"

            if SCAN_INTERVAL_SEC > 0 and not _stop_v1.is_set():
                _stop_v1.wait(SCAN_INTERVAL_SEC)
    except Exception as exc:
        with _state_lock:
            _v1_status["last_scan_pkt"] = f"Error: {exc}"
    finally:
        with _state_lock:
            _v1_status["is_running"] = False
            if not _v1_status["last_scan_pkt"].startswith("Error:"):
                _v1_status["last_scan_pkt"] = "Stopped"


@app.on_event("shutdown")
def on_shutdown() -> None:
    _stop_v1.set()


@app.post("/api/v1/start")
def start_v1() -> JSONResponse:
    global _thread_v1
    with _state_lock:
        if _thread_v1 is not None and _thread_v1.is_alive():
            return JSONResponse({"ok": True, "message": "Scanner already running"})
        _stop_v1.clear()
        _v1_status["is_running"] = True
        _v1_status["scanned_pairs"] = 0
        _v1_status["last_scan_pkt"] = "Starting V1 scan..."
        _thread_v1 = threading.Thread(target=v1_loop, daemon=True)
        _thread_v1.start()
    return JSONResponse({"ok": True, "message": "V1 Scanner started"})


@app.post("/api/v1/stop")
def stop_v1() -> JSONResponse:
    with _state_lock:
        _stop_v1.set()
        _v1_status["is_running"] = False
        _v1_status["last_scan_pkt"] = "Stopping..."
    return JSONResponse({"ok": True, "message": "V1 Scanner stopped"})


@app.post("/api/v1/clear")
def clear_v1() -> JSONResponse:
    with _state_lock:
        _v1_signals_map.clear()
        _v1_status["total_signals"] = 0
    return JSONResponse({"ok": True, "message": "V1 Signals cleared"})


@app.get("/api/v1/signals")
def get_v1_signals() -> JSONResponse:
    with _state_lock:
        return JSONResponse({
            "status": dict(_v1_status),
            "signals": list(_v1_signals_map.values()),
        })


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"ok": True})


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Freedom With Ahmii - V1 Method</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0b0f19; color: #e5e7eb; margin: 0; padding: 18px; min-height: 100vh; }
    .wrap { max-width: 1200px; margin: 0 auto; }
    .box { background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 16px; margin-bottom: 24px; }
    .box-header { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }
    h2 { font-size: 1.08rem; margin: 0; color: #38bdf8; }
    .controls { display: flex; gap: 8px; }
    button { border: none; padding: 8px 14px; border-radius: 8px; font-weight: 700; cursor: pointer; font-size: 0.84rem; }
    .btn-start { background: #10b981; color: #052e16; }
    .btn-stop { background: #ef4444; color: #fff; }
    .btn-clear { background: #374151; color: #f9fafb; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .meta { font-size: 0.82rem; color: #9ca3af; background: #0b0f19; padding: 8px 12px; border-radius: 8px; border: 1px solid #1f2937; margin-bottom: 12px; }
    table { width: 100%; border-collapse: collapse; background: #0b0f19; border-radius: 8px; overflow: hidden; }
    th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid #1f2937; font-size: 0.86rem; }
    th { background: #1f2937; color: #93c5fd; }
    .sym-link { color: #f8fafc; text-decoration: none; font-weight: 700; }
    .empty { text-align: center; padding: 24px; color: #9ca3af; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="box">
      <div class="box-header">
        <h2>V1 Method — All Spot USDT + New Listings (1H &amp; 1D Trend Up • 1H Smoothed HA Green • 1H RSI 51–56 • 30m Pre-check)</h2>
        <div class="controls">
          <button id="btnStart" class="btn-start" onclick="control('start')">Start V1</button>
          <button id="btnStop" class="btn-stop" onclick="control('stop')" disabled>Stop V1</button>
          <button id="btnClear" class="btn-clear" onclick="clearSignals()">Clear</button>
        </div>
      </div>
      <div class="meta" id="statusBox">Loading V1 status...</div>
      <table>
        <thead>
          <tr><th>Symbol</th><th>Price</th><th>1H RSI</th><th>30m RSI</th><th>Detected (PKT)</th></tr>
        </thead>
        <tbody id="rows">
          <tr><td colspan="5" class="empty">Click "Start V1" to begin scanning.</td></tr>
        </tbody>
      </table>
    </div>
  </div>
  <script>
    async function control(action) {
      document.getElementById('btnStart').disabled = true;
      document.getElementById('btnStop').disabled = true;
      await fetch('/api/v1/' + action, { method: 'POST' });
      await updateUI();
    }
    async function clearSignals() {
      await fetch('/api/v1/clear', { method: 'POST' });
      await updateUI();
    }
    async function updateUI() {
      try {
        const res = await fetch('/api/v1/signals');
        const data = await res.json();
        const st = data.status || {};
        const signals = data.signals || [];
        const running = Boolean(st.is_running);

        document.getElementById('btnStart').disabled = running;
        document.getElementById('btnStop').disabled = !running;
        document.getElementById('statusBox').textContent =
          `Status: ${running ? 'RUNNING' : 'STOPPED'} | Pairs: ${st.scanned_pairs || 0}/${st.total_pairs || 0} | Signals: ${st.total_signals || 0} | Info: ${st.last_scan_pkt || ''}`;

        const tbody = document.getElementById('rows');
        if (!signals.length) {
          tbody.innerHTML = `<tr><td colspan="5" class="empty">${running ? 'Scanning...' : 'Stopped.'}</td></tr>`;
          return;
        }
        tbody.innerHTML = signals.map(s => `
          <tr>
            <td><a class="sym-link" href="https://www.tradingview.com/chart/?symbol=BINANCE:${s.symbol}" target="_blank">${s.symbol} &#8599;</a></td>
            <td>$${s.price}</td>
            <td><strong>${s.rsi_1h}</strong></td>
            <td><strong>${s.rsi_30m}</strong></td>
            <td>${s.detected_at}</td>
          </tr>
        `).join('');
      } catch (e) {
        document.getElementById('statusBox').textContent = 'Error connecting to server.';
      }
    }
    updateUI();
    setInterval(updateUI, 5000);
  </script>
</body>
</html>
"""
