import os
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
# 0 means start next scan immediately after completing current cycle
SCAN_INTERVAL_SEC = int(os.getenv("SCAN_INTERVAL_SEC", "0"))
# 0 means scan ALL Binance Spot USDT coins
MAX_SYMBOLS = int(os.getenv("MAX_SYMBOLS", "0"))
MIN_QUOTE_VOLUME = float(os.getenv("MIN_QUOTE_VOLUME", "0"))
SCAN_WORKERS = int(os.getenv("SCAN_WORKERS", "10"))
PKT_TZ = timezone(timedelta(hours=5))

app = FastAPI(title="Freedom With Ahmii - Live Divergence Scanner")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_stop_event = threading.Event()
_scanner_thread: Optional[threading.Thread] = None
_control_lock = threading.Lock()
_signals_lock = threading.Lock()
_active_signals: List[Dict[str, Any]] = []
_scan_status: Dict[str, Any] = {
    "is_running": False,
    "last_scan_pkt": "Stopped (Click 'Start Scan')",
    "scanned_pairs": 0,
    "total_pairs": 0,
    "total_signals": 0,
    "market": MARKET_TYPE,
}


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
        timeout=10,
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
    if "fapi." not in base_url:
        ex_resp = session.get(f"{base_url}/api/v3/exchangeInfo", timeout=20)
        ex_resp.raise_for_status()
        ex_data = ex_resp.json()
        excluded_substrings = (
            "UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT",
            "USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "USDPUSDT",
            "EURUSDT", "GBPUSDT", "BRLUSDT", "AEURUSDT", "EURIUSDT",
        )
        symbols: List[str] = []
        for item in ex_data.get("symbols", []):
            sym = item.get("symbol", "")
            quote = item.get("quoteAsset", "")
            status = item.get("status", "")
            if status != "TRADING":
                continue
            if quote != "USDT" or not sym.endswith("USDT"):
                continue
            if any(bad in sym for bad in excluded_substrings):
                continue
            symbols.append(sym)

        symbols = sorted(set(symbols))
        if MAX_SYMBOLS > 0:
            symbols = symbols[:MAX_SYMBOLS]
        return symbols

    endpoint = "/fapi/v1/ticker/24hr"
    resp = session.get(f"{base_url}{endpoint}", timeout=15)
    resp.raise_for_status()
    tickers = resp.json()
    valid = []
    for t in tickers:
        sym = t.get("symbol", "")
        if not sym.endswith("USDT"):
            continue
        try:
            q_vol = float(t.get("quoteVolume", 0.0))
        except (ValueError, TypeError):
            q_vol = 0.0
        if q_vol >= MIN_QUOTE_VOLUME:
            valid.append((sym, q_vol))
    valid.sort(key=lambda x: x[1], reverse=True)
    names = [s[0] for s in valid]
    return names[:MAX_SYMBOLS] if MAX_SYMBOLS > 0 else names


def _has_bullish_or_rejection_wick(
    open_p: float,
    high_p: float,
    low_p: float,
    close_p: float,
    min_wick_ratio: float = 0.45,
) -> bool:
    if close_p > open_p:
        return True
    candle_range = max(high_p - low_p, 1e-9)
    lower_wick = min(open_p, close_p) - low_p
    return (lower_wick / candle_range) >= min_wick_ratio


def _find_1h_divergence(
    df_1h: pd.DataFrame,
    df_30m: pd.DataFrame,
    min_bars: int = 5,
    max_bars: int = 50,
    rsi_min: float = 20.0,
    rsi_max: float = 40.0,
) -> Optional[Dict[str, Any]]:
    if df_1h is None or df_1h.empty or len(df_1h) < 210:
        return None
    if df_30m is None or df_30m.empty or len(df_30m) < 20:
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

    live_idx = len(df_1h) - 1
    curr_idx = len(df_1h) - 2

    live_rsi_1h = float(rsis[live_idx])
    curr_rsi = float(rsis[curr_idx])
    rsi_30m_val = float(rsi_30m_s.iloc[-1])

    if np.isnan(live_rsi_1h) or np.isnan(curr_rsi) or np.isnan(rsi_30m_val):
        return None

    # 1. STRICT CAP: 1H ka RSI (live aur bottom dono) 40.0 se zyada ho to signal nahi aayega
    if live_rsi_1h > rsi_max or curr_rsi > rsi_max:
        return None
    if not (rsi_min <= curr_rsi <= rsi_max):
        return None

    # 2. STRICT 30m RULE: 30m RSI har haal mein 1H RSI se zyada hona chahiye
    if rsi_30m_val <= live_rsi_1h:
        return None

    # 3. Confirmed Pivot Low on curr_idx
    if not (
        lows[curr_idx] < lows[curr_idx - 1]
        and lows[curr_idx] <= lows[curr_idx - 2]
        and lows[live_idx] > lows[curr_idx]
    ):
        return None

    # 4. Bounce Confirmation: Live candle closed candle se upar ho
    if closes[live_idx] <= closes[curr_idx] or (live_rsi_1h - curr_rsi) < 1.2:
        return None

    # 5. Bullish Candle ya Rejection Wick (red candle bhi chalegi agar lower wick >= 45% ho)
    curr_ok = _has_bullish_or_rejection_wick(
        opens[curr_idx], highs[curr_idx], lows[curr_idx], closes[curr_idx], 0.45
    )
    live_ok = _has_bullish_or_rejection_wick(
        opens[live_idx], highs[live_idx], lows[live_idx], closes[live_idx], 0.45
    )
    if not (curr_ok and live_ok):
        return None

    # 6. Volume filter
    if "volume" in df_1h.columns:
        vols = df_1h["volume"].to_numpy(dtype=float)
        avg_vol = float(np.mean(vols[-22:-2]))
        if avg_vol > 0 and vols[curr_idx] < (avg_vol * 0.75):
            return None

    curr_low = float(lows[curr_idx])
    is_uptrend = closes[curr_idx] > ema200[curr_idx]
    price = float(closes[live_idx])

    # 7. Pichla Strong Swing Low dhoondhein
    start_idx = max(2, curr_idx - max_bars)
    end_idx = curr_idx - min_bars

    for prev_idx in range(end_idx, start_idx - 1, -1):
        if np.isnan(rsis[prev_idx]):
            continue

        if not (
            lows[prev_idx] <= lows[prev_idx - 1]
            and lows[prev_idx] <= lows[prev_idx - 2]
            and lows[prev_idx] < lows[prev_idx + 1]
            and lows[prev_idx] < lows[prev_idx + 2]
        ):
            continue

        prev_low = float(lows[prev_idx])
        prev_rsi = float(rsis[prev_idx])

        between_lows = lows[prev_idx + 1 : curr_idx]
        between_rsis = rsis[prev_idx + 1 : curr_idx]
        if len(between_lows) == 0:
            continue

        bar_diff = int(curr_idx - prev_idx)

        # CASE A: REGULAR BULLISH (Price Lower Low | RSI Higher Low)
        price_drop_pct = (prev_low - curr_low) / prev_low
        rsi_gain = curr_rsi - prev_rsi
        clean_price_reg = np.min(between_lows) > curr_low
        clean_rsi_reg = np.min(between_rsis) >= prev_rsi

        if clean_price_reg and clean_rsi_reg and price_drop_pct >= 0.005 and rsi_gain >= 3.0:
            return {
                "type": "REGULAR_BULLISH",
                "timeframe": "60",
                "price": f"{price:.8f}".rstrip("0").rstrip("."),
                "rsi_now": f"{live_rsi_1h:.1f}",
                "rsi_bottom": f"{curr_rsi:.1f}",
                "rsi_prev": f"{prev_rsi:.1f}",
                "rsi_30m": f"{rsi_30m_val:.1f}",
                "low_now": f"{curr_low:.8f}".rstrip("0").rstrip("."),
                "low_prev": f"{prev_low:.8f}".rstrip("0").rstrip("."),
                "candles": bar_diff,
            }

        # CASE B: HIDDEN BULLISH (Uptrend above EMA 200, 1H RSI <= 40.0)
        if is_uptrend and (30.0 <= curr_rsi <= rsi_max):
            price_higher_pct = (curr_low - prev_low) / prev_low
            rsi_drop = prev_rsi - curr_rsi
            clean_price_hid = np.min(between_lows) >= prev_low
            clean_rsi_hid = np.min(between_rsis) > curr_rsi

            if clean_price_hid and clean_rsi_hid and price_higher_pct >= 0.005 and rsi_drop >= 3.0:
                return {
                    "type": "HIDDEN_BULLISH",
                    "timeframe": "60",
                    "price": f"{price:.8f}".rstrip("0").rstrip("."),
                    "rsi_now": f"{live_rsi_1h:.1f}",
                    "rsi_bottom": f"{curr_rsi:.1f}",
                    "rsi_prev": f"{prev_rsi:.1f}",
                    "rsi_30m": f"{rsi_30m_val:.1f}",
                    "low_now": f"{curr_low:.8f}".rstrip("0").rstrip("."),
                    "low_prev": f"{prev_low:.8f}".rstrip("0").rstrip("."),
                    "candles": bar_diff,
                }

    return None


def _scan_one_symbol(symbol: str, base_url: str) -> Optional[Dict[str, Any]]:
    if _stop_event.is_set() or not symbol.endswith("USDT"):
        return None
    session = requests.Session()
    session.headers.update({"User-Agent": "FreedomWithAhmiiScanner/1.0"})
    try:
        df_1h = fetch_klines(session, symbol, "1h", base_url, limit=250)
        df_30m = fetch_klines(session, symbol, "30m", base_url, limit=50)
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


def _scanner_loop() -> None:
    setup_session = requests.Session()
    setup_session.headers.update({"User-Agent": "FreedomWithAhmiiScanner/1.0"})

    while not _stop_event.is_set():
        try:
            symbols = get_all_spot_usdt_symbols(setup_session, BASE_URL)
            with _signals_lock:
                _scan_status["total_pairs"] = len(symbols)
                _scan_status["scanned_pairs"] = 0
                _scan_status["last_scan_pkt"] = f"Scanning all {len(symbols)} Spot USDT pairs..."

            found: List[Dict[str, Any]] = []
            completed_count = 0

            with ThreadPoolExecutor(max_workers=SCAN_WORKERS) as executor:
                futures = {
                    executor.submit(_scan_one_symbol, sym, BASE_URL): sym
                    for sym in symbols
                }
                for fut in as_completed(futures):
                    if _stop_event.is_set():
                        break
                    res = fut.result()
                    if res:
                        found.append(res)
                    completed_count += 1
                    if completed_count % 10 == 0 or completed_count == len(symbols):
                        with _signals_lock:
                            _scan_status["scanned_pairs"] = completed_count
                            _scan_status["total_signals"] = len(found)
                    time.sleep(0.02)

            if not _stop_event.is_set():
                now_pkt = format_pkt_time(datetime.now(timezone.utc))
                with _signals_lock:
                    _active_signals.clear()
                    _active_signals.extend(found)
                    _scan_status["last_scan_pkt"] = f"Cycle done ({now_pkt}) — restarting..."
                    _scan_status["scanned_pairs"] = len(symbols)
                    _scan_status["total_pairs"] = len(symbols)
                    _scan_status["total_signals"] = len(found)

        except Exception as exc:
            with _signals_lock:
                _scan_status["last_scan_pkt"] = f"Error: {exc}"

        if SCAN_INTERVAL_SEC > 0:
            _stop_event.wait(SCAN_INTERVAL_SEC)

    setup_session.close()
    with _signals_lock:
        _scan_status["is_running"] = False
        _scan_status["last_scan_pkt"] = "Stopped"


@app.on_event("shutdown")
def on_shutdown() -> None:
    _stop_event.set()


@app.post("/api/scan/start")
def start_scan() -> JSONResponse:
    global _scanner_thread
    with _control_lock:
        if _scanner_thread is not None and _scanner_thread.is_alive():
            return JSONResponse({"ok": True, "message": "Scanner already running"})
        _stop_event.clear()
        with _signals_lock:
            _scan_status["is_running"] = True
            _scan_status["scanned_pairs"] = 0
            _scan_status["total_pairs"] = 0
            _scan_status["last_scan_pkt"] = "Starting full Spot USDT scan..."
        _scanner_thread = threading.Thread(target=_scanner_loop, daemon=True)
        _scanner_thread.start()
    return JSONResponse({"ok": True, "message": "Scanner started"})


@app.post("/api/scan/stop")
def stop_scan() -> JSONResponse:
    with _control_lock:
        _stop_event.set()
        with _signals_lock:
            _scan_status["is_running"] = False
            _scan_status["last_scan_pkt"] = "Stopping..."
    return JSONResponse({"ok": True, "message": "Scanner stopped"})


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "status": _scan_status}


@app.get("/api/signals")
def api_signals() -> JSONResponse:
    with _signals_lock:
        return JSONResponse(
            content={
                "status": _scan_status,
                "signals": list(_active_signals),
            }
        )


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Freedom With Ahmii — Live Bullish Divergence Scanner</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0b0f19; color: #e5e7eb; margin: 0; padding: 20px; }
    .wrap { max-width: 1160px; margin: 0 auto; }
    .header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 16px; }
    h1 { font-size: 1.35rem; margin: 0; color: #38bdf8; }
    .controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    button { border: none; padding: 10px 18px; border-radius: 8px; font-weight: 700; cursor: pointer; font-size: 0.9rem; transition: 0.2s; }
    .btn-start { background: #10b981; color: #052e16; }
    .btn-start:hover { background: #34d399; }
    .btn-start:disabled { background: #064e3b; color: #6ee7b7; opacity: 0.6; cursor: not-allowed; }
    .btn-stop { background: #ef4444; color: #fff; }
    .btn-stop:hover { background: #f87171; }
    .btn-stop:disabled { background: #7f1d1d; opacity: 0.5; cursor: not-allowed; }
    .meta { font-size: 0.85rem; color: #9ca3af; background: #111827; padding: 10px 14px; border-radius: 8px; border: 1px solid #1f2937; margin-bottom: 16px; }
    table { width: 100%; border-collapse: collapse; background: #111827; border-radius: 10px; overflow: hidden; }
    th, td { padding: 12px 14px; text-align: left; border-bottom: 1px solid #1f2937; font-size: 0.9rem; }
    th { background: #1f2937; color: #93c5fd; font-weight: 600; }
    .badge { padding: 4px 8px; border-radius: 6px; font-size: 0.78rem; font-weight: 700; }
    .reg { background: #064e3b; color: #6ee7b7; }
    .hid { background: #1e3a8a; color: #93c5fd; }
    .candles-pill { background: #1f2937; color: #fbbf24; padding: 3px 8px; border-radius: 6px; font-weight: 600; font-size: 0.82rem; }
    .sym-link { color: #f8fafc; text-decoration: none; font-weight: 700; }
    .sym-link:hover { color: #38bdf8; text-decoration: underline; }
    .empty { text-align: center; padding: 36px; color: #9ca3af; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">
      <h1>1H Bullish Divergence (All Spot USDT &bull; 1H RSI &le; 40 &amp; 30m RSI &gt; 1H RSI)</h1>
      <div class="controls">
        <button id="btnStart" class="btn-start" onclick="controlScan('start')">Start Scan</button>
        <button id="btnStop" class="btn-stop" onclick="controlScan('stop')" disabled>Stop Scan</button>
      </div>
    </div>
    <div class="meta" id="status">Loading scanner status...</div>
    <table>
      <thead>
        <tr>
          <th>Symbol</th>
          <th>Type</th>
          <th>Price</th>
          <th>1H RSI (Prev &rarr; Now)</th>
          <th>30m RSI</th>
          <th>Lows (Prev &rarr; Now)</th>
          <th>Candles</th>
          <th>Detected (PKT)</th>
        </tr>
      </thead>
      <tbody id="rows">
        <tr><td colspan="8" class="empty">Click "Start Scan" button above to begin scanning all Spot USDT coins.</td></tr>
      </tbody>
    </table>
  </div>
  <script>
    async function controlScan(action) {
      document.getElementById('btnStart').disabled = true;
      document.getElementById('btnStop').disabled = true;
      try {
        await fetch('/api/scan/' + action, { method: 'POST' });
        await loadSignals();
      } catch (e) {
        alert('Action failed: ' + e);
      }
    }

    async function loadSignals() {
      try {
        const res = await fetch('/api/signals');
        const data = await res.json();
        const st = data.status || {};
        const running = Boolean(st.is_running);

        document.getElementById('btnStart').disabled = running;
        document.getElementById('btnStop').disabled = !running;

        const pairText = st.total_pairs ? `${st.scanned_pairs || 0}/${st.total_pairs}` : `${st.scanned_pairs || 0}`;
        document.getElementById('status').textContent =
          `Status: ${running ? 'RUNNING (Continuous)' : 'STOPPED'} | Market: ${st.market || 'SPOT'} | Pairs: ${pairText} | Signals: ${st.total_signals || 0} | Info: ${st.last_scan_pkt || ''}`;

        const rows = document.getElementById('rows');
        if (!data.signals || data.signals.length === 0) {
          rows.innerHTML = running
            ? '<tr><td colspan="8" class="empty">Scanning all Binance Spot USDT coins (1H RSI &le; 40)... (Auto-refreshing every 5s)</td></tr>'
            : '<tr><td colspan="8" class="empty">Scanner stopped. Click "Start Scan" to start scanning.</td></tr>';
          return;
        }
        rows.innerHTML = data.signals.map(s => {
          const cls = s.type === 'HIDDEN_BULLISH' ? 'hid' : 'reg';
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
      } catch (e) {
        document.getElementById('status').textContent = 'Connection error, retrying...';
      }
    }
    loadSignals();
    setInterval(loadSignals, 5000);
  </script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port)
