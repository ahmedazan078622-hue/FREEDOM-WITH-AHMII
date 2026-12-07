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

app = FastAPI(title="Freedom With Ahmii - 1D & 1H Trend + Smoothed HA Scanner")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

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


# ==================== HELPER FUNCTIONS ====================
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


def is_up_trend_ema(close_series: pd.Series, fast_len: int = 20, slow_len: int = 50) -> Tuple[bool, float, float, float]:
    if close_series is None or len(close_series) < (slow_len + 5):
        return False, math.nan, math.nan, math.nan

    curr_close = float(close_series.iloc[-1])
    ema_fast = float(close_series.ewm(span=fast_len, adjust=False).mean().iloc[-1])
    ema_slow = float(close_series.ewm(span=slow_len, adjust=False).mean().iloc[-1])

    if not all(math.isfinite(v) for v in (curr_close, ema_fast, ema_slow)):
        return False, curr_close, ema_fast, ema_slow

    is_up = (curr_close > ema_fast) and (ema_fast > ema_slow)
    return is_up, curr_close, ema_fast, ema_slow


def is_smoothed_heikin_ashi_green(df: pd.DataFrame, smooth_len: int = HA_SMOOTH_LEN) -> bool:
    if df is None or df.empty or len(df) < (smooth_len * 3 + 10):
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
    df_1d = fetch_klines(session, symbol, "1d", limit=250)
    if df_1d is None or df_1d.empty or len(df_1d) < MIN_COIN_AGE_DAYS:
        with _meta_cache_lock:
            _too_new_symbols.add(symbol)
        return False, False, 0.0

    with _meta_cache_lock:
        _verified_old_symbols.add(symbol)

    close_1d = df_1d["close"]
    is_1d_up, _, _, _ = is_up_trend_ema(close_1d, fast_len=20, slow_len=50)
    rsi_1d = float(calculate_rsi(close_1d, 14).iloc[-1])

    if not math.isfinite(rsi_1d):
        return True, False, 0.0

    return True, is_1d_up, rsi_1d


def scan_and_report_symbol(symbol: str) -> None:
    if _stop_scanner.is_set():
        return

    with _meta_cache_lock:
        if symbol in _too_new_symbols:
            return

    try:
        with requests.Session() as session:
            session.headers.update({"User-Agent": "FreedomWithAhmiiWeb/1D_1H_TREND_HA"})

            # 1) Coin age & 1D Up Trend (Close > EMA20 > EMA50)
            is_old, is_1d_up, rsi_1d = _check_coin_age_and_1d_trend(session, symbol)
            if not is_old or not is_1d_up:
                return

            time.sleep(0.05)

            # 2) Fetch 1H and 30m klines
            df_1h = fetch_klines(session, symbol, "1h", limit=250)
            time.sleep(0.05)
            df_30m = fetch_klines(session, symbol, "30m", limit=250)

            if df_1h is None or df_1h.empty or len(df_1h) < 60:
                return
            if df_30m is None or df_30m.empty or len(df_30m) < 40:
                return

            # 3) 1H Up Trend (Close > EMA20 > EMA50)
            close_1h = df_1h["close"]
            is_1h_up, curr_close, _, _ = is_up_trend_ema(close_1h, fast_len=20, slow_len=50)
            if not is_1h_up:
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

            now_dt = datetime.now(timezone.utc)
            sig = {
                "symbol": symbol,
                "price": f"{curr_close:.8f}".rstrip("0").rstrip("."),
                "trend_status": "1D UP & 1H UP",
                "rsi_1d": f"{rsi_1d:.1f}",
                "rsi_1h": f"{rsi_1h:.1f}",
                "rsi_30m": f"{rsi_30m:.1f}",
                "ha_status": "1H & 30m GREEN",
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
                session.headers.update({"User-Agent": "FreedomWithAhmiiWeb/1D_1H_TREND_HA"})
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
@app.on_event("shutdown")
def on_shutdown() -> None:
    _stop_scanner.set()


@app.post("/api/scan/start")
def start_scan() -> JSONResponse:
    global _thread_scanner
    with _state_lock:
        if _thread_scanner is not None and _thread_scanner.is_alive():
            return JSONResponse({"ok": True, "message": "Scanner already running"})
        _stop_scanner.clear()
        _scanner_status["is_running"] = True
        _scanner_status["scanned_pairs"] = 0
        _scanner_status["last_scan_pkt"] = "Starting 1D & 1H Trend + Smoothed HA scan..."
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
  <title>Freedom With Ahmii — 1D &amp; 1H Trend + Smoothed HA Scanner</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0b0f19; color: #e5e7eb; margin: 0; padding: 18px; min-height: 100vh; }
    .wrap { max-width: 1300px; margin: 0 auto; }
    .box { background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 16px; margin-bottom: 24px; }
    .box-header { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }
    h2 { font-size: 1.08rem; margin: 0; color: #34d399; }
    .controls { display: flex; gap: 8px; flex-wrap: wrap; }
    button { border: none; padding: 8px 14px; border-radius: 8px; font-weight: 700; cursor: pointer; font-size: 0.84rem; }
    .btn-start { background: #10b981; color: #052e16; }
    .btn-stop { background: #ef4444; color: #fff; }
    .btn-clear { background: #374151; color: #f9fafb; }
    .btn-sound { background: #f59e0b; color: #111827; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .meta { font-size: 0.84rem; color: #9ca3af; background: #0b0f19; padding: 10px 12px; border-radius: 8px; border: 1px solid #1f2937; margin-bottom: 12px; }
    table { width: 100%; border-collapse: collapse; background: #0b0f19; border-radius: 8px; overflow: hidden; }
    th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid #1f2937; font-size: 0.86rem; }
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
        <h2>Spot USDT Scanner (1D &amp; 1H UP Trend • 1H RSI 53–56 • 30m RSI &gt; 1H RSI • Smoothed HA Green)</h2>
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
            <th>Detected (PKT)</th>
          </tr>
        </thead>
        <tbody id="rows">
          <tr><td colspan="8" class="empty">Click "Start Scanner" to begin scanning.</td></tr>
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
          tbody.innerHTML = `<tr><td colspan="8" class="empty">${running ? 'Scanning Spot USDT pairs for 1D & 1H UP Trend + Smoothed HA Green...' : 'Stopped.'}</td></tr>`;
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
