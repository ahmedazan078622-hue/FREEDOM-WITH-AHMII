import hashlib
import hmac
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

MARKET_TYPE = "BINANCE_SPOT_USDT"
BINANCE_ENDPOINTS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
]
OWNER_LABEL = "03254112787"
PKT_TZ = timezone(timedelta(hours=5))

ACCESS_KEY = os.getenv("ACCESS_KEY", "ahmii2026")
COOKIE_NAME = "ahmii_auth"
AUTH_SECRET = hashlib.sha256(f"auth::{ACCESS_KEY}".encode("utf-8")).hexdigest()
AUTH_TOKEN = hmac.new(
    AUTH_SECRET.encode("utf-8"),
    b"freedom-with-ahmii-session",
    hashlib.sha256,
).hexdigest()

SIGNAL_TTL_SECONDS = 60 * 60
ALERT_COOLDOWN_SECONDS = 900
SYMBOL_REFRESH_SECONDS = 900

EXCLUDED_BASES = {
    "USDT", "USDC", "USDS", "BUSD", "FDUSD", "TUSD", "USDP", "DAI",
    "UST", "USTC", "USDE", "USD1", "PYUSD", "USDD", "EUR", "TRY",
    "BRL", "GBP", "AUD", "BIDR", "PAXG", "UVXYB", "SQQQB", "SKDDB",
}

app = FastAPI(title="FREEDOM WITH AHMII")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SIGNALS: List[Dict[str, Any]] = []
ALERT_HISTORY: Dict[str, float] = {}

SCAN_STATUS: Dict[str, Any] = {
    "running": False,
    "last_cycle": None,
    "scanned": 0,
    "total": 0,
    "market": MARKET_TYPE,
    "working_url": BINANCE_ENDPOINTS[0],
    "owner": OWNER_LABEL,
}

_lock = threading.Lock()
_stop_event = threading.Event()
_worker_started = False


def is_authorized(request: Request) -> bool:
    cookie_val = request.cookies.get(COOKIE_NAME, "")
    if cookie_val and hmac.compare_digest(cookie_val, AUTH_TOKEN):
        return True
    header_key = request.headers.get("x-access-key", "")
    if header_key and hmac.compare_digest(header_key, ACCESS_KEY):
        return True
    return False


def format_pkt_time(dt_utc: datetime) -> str:
    return dt_utc.astimezone(PKT_TZ).strftime("%H:%M:%S PKT")


def prune_signals_locked(now_ts: float) -> None:
    global SIGNALS
    SIGNALS = [
        s for s in SIGNALS
        if (now_ts - float(s.get("created_ts", now_ts))) <= SIGNAL_TTL_SECONDS
    ]


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return rsi


def fetch_json_with_fallback(
    session: requests.Session,
    path: str,
    params: Optional[Dict[str, Any]] = None,
    preferred_url: Optional[str] = None,
    timeout: int = 5,
):
    urls = list(BINANCE_ENDPOINTS)
    if preferred_url and preferred_url in urls:
        urls.remove(preferred_url)
        urls.insert(0, preferred_url)

    last_error = None
    for base_url in urls:
        try:
            resp = session.get(f"{base_url}{path}", params=params, timeout=timeout)
            if resp.status_code == 429:
                time.sleep(2)
                continue
            if resp.status_code in (418, 451):
                last_error = RuntimeError(f"HTTP_{resp.status_code}")
                continue
            resp.raise_for_status()
            return resp.json(), base_url
        except Exception as exc:
            last_error = exc

    raise RuntimeError(str(last_error or "All endpoints failed"))


def get_spot_usdt_symbols(session: requests.Session) -> Tuple[List[str], str]:
    info_data, working_url = fetch_json_with_fallback(session, "/api/v3/exchangeInfo", timeout=6)
    symbols_raw = info_data.get("symbols", [])

    base_pair_count: Dict[str, int] = {}
    for s in symbols_raw:
        if s.get("status") == "TRADING" and s.get("isSpotTradingAllowed") is True:
            b = s.get("baseAsset", "")
            if b:
                base_pair_count[b] = base_pair_count.get(b, 0) + 1

    valid_spot: Set[str] = set()
    for s in symbols_raw:
        base = s.get("baseAsset", "")
        quote = s.get("quoteAsset", "")
        sym = s.get("symbol", "")
        if (
            quote == "USDT"
            and sym.endswith("USDT")
            and s.get("status") == "TRADING"
            and s.get("isSpotTradingAllowed") is True
            and base not in EXCLUDED_BASES
            and base_pair_count.get(base, 0) >= 2
            and not any(base.endswith(x) for x in ("UP", "DOWN", "BULL", "BEAR"))
        ):
            valid_spot.add(sym)

    try:
        tickers, working_url = fetch_json_with_fallback(
            session, "/api/v3/ticker/24hr", preferred_url=working_url, timeout=6
        )
        vol_map: Dict[str, float] = {}
        for t in tickers:
            sym = t.get("symbol", "")
            if sym in valid_spot:
                try:
                    vol_map[sym] = float(t.get("quoteVolume", 0.0))
                except (ValueError, TypeError):
                    vol_map[sym] = 0.0
        return sorted(valid_spot, key=lambda x: vol_map.get(x, 0.0), reverse=True), working_url
    except Exception:
        return sorted(valid_spot), working_url


def fetch_klines(
    session: requests.Session,
    symbol: str,
    interval: str,
    base_url: str,
    limit: int = 100,
) -> pd.DataFrame:
    raw, _ = fetch_json_with_fallback(
        session,
        "/api/v3/klines",
        params={"symbol": symbol, "interval": interval, "limit": limit},
        preferred_url=base_url,
        timeout=5,
    )
    if not raw or not isinstance(raw, list):
        return pd.DataFrame()
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_asset_volume", "number_of_trades",
        "taker_buy_base", "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(raw, columns=cols)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    return df[["open", "high", "low", "close", "volume"]]


def _find_1h_divergence(
    df_1h: pd.DataFrame,
    min_bars: int = 5,
    max_bars: int = 60,
    rsi_min: float = 25.0,
    rsi_max: float = 40.0,
) -> Optional[Dict[str, Any]]:
    if df_1h.empty or len(df_1h) < max_bars + 20:
        return None

    rsi_1h_s = calculate_rsi(df_1h["close"], 14)
    lows = df_1h["low"].to_numpy(dtype=float)
    highs = df_1h["high"].to_numpy(dtype=float)
    closes = df_1h["close"].to_numpy(dtype=float)
    rsis = rsi_1h_s.to_numpy(dtype=float)

    curr_idx = len(df_1h) - 2
    curr_rsi = float(rsis[curr_idx])
    live_rsi_1h = float(rsis[-1])

    if np.isnan(curr_rsi) or np.isnan(live_rsi_1h):
        return None

    if not (rsi_min <= live_rsi_1h <= rsi_max):
        return None

    if not (live_rsi_1h > curr_rsi and lows[curr_idx] <= lows[-1]):
        return None

    curr_low = float(lows[curr_idx])

    for prev_idx in range(curr_idx - min_bars, max(3, curr_idx - max_bars), -1):
        is_pivot_low = (
            lows[prev_idx] < float(np.min(lows[prev_idx - 3 : prev_idx]))
            and lows[prev_idx] <= float(np.min(lows[prev_idx + 1 : prev_idx + 4]))
        )
        if not is_pivot_low:
            continue

        prev_low = float(lows[prev_idx])
        prev_rsi = float(rsis[prev_idx])
        if np.isnan(prev_rsi):
            continue

        if curr_low >= prev_low * 0.995:
            continue

        rsi_diff = curr_rsi - prev_rsi
        if rsi_diff < 2.0:
            continue

        mid_high = float(np.max(highs[prev_idx + 1 : curr_idx]))
        if mid_high < prev_low * 1.01:
            continue

        bar_diff = curr_idx - prev_idx
        slope = rsi_diff / bar_diff
        broken = False
        for k in range(1, bar_diff):
            line_rsi = prev_rsi + slope * k
            if rsis[prev_idx + k] < (line_rsi - 0.5):
                broken = True
                break
        if broken:
            continue

        price = float(closes[-1])
        return {
            "timeframe": "60",
            "price": f"{price:.8f}".rstrip("0").rstrip("."),
            "rsi_now": f"{live_rsi_1h:.1f}",
            "live_rsi_1h_val": live_rsi_1h,
            "rsi_prev": f"{prev_rsi:.1f}",
            "low_now": f"{curr_low:.8f}".rstrip("0").rstrip("."),
            "low_prev": f"{prev_low:.8f}".rstrip("0").rstrip("."),
            "candles": bar_diff,
        }

    return None


def _scan_one_symbol(symbol: str, base_url: str, session: requests.Session) -> Optional[Dict[str, Any]]:
    if _stop_event.is_set() or not symbol.endswith("USDT"):
        return None
    try:
        df_1h = fetch_klines(session, symbol, "1h", base_url, limit=100)
        base_sig = _find_1h_divergence(df_1h)
        if not base_sig:
            return None

        df_30m = fetch_klines(session, symbol, "30m", base_url, limit=50)
        if df_30m.empty or len(df_30m) < 20:
            return None

        rsi_30m_val = float(calculate_rsi(df_30m["close"], 14).iloc[-1])
        if np.isnan(rsi_30m_val) or not (rsi_30m_val > base_sig["live_rsi_1h_val"]):
            return None

        now_dt = datetime.now(timezone.utc)
        base_sig.pop("live_rsi_1h_val", None)
        base_sig["rsi_30m"] = f"{rsi_30m_val:.1f}"
        base_sig["symbol"] = symbol
        base_sig["market"] = MARKET_TYPE
        base_sig["detected_at"] = format_pkt_time(now_dt)
        base_sig["created_ts"] = now_dt.timestamp()
        return base_sig
    except Exception:
        return None


def _bg_loop() -> None:
    time.sleep(4)
    session = requests.Session()
    cached_symbols: List[str] = []
    last_sym_fetch = 0.0
    working_url = BINANCE_ENDPOINTS[0]

    while not _stop_event.is_set():
        try:
            now = time.time()
            if not cached_symbols or (now - last_sym_fetch) >= SYMBOL_REFRESH_SECONDS:
                cached_symbols, working_url = get_spot_usdt_symbols(session)
                last_sym_fetch = time.time()

            with _lock:
                prune_signals_locked(time.time())
                SCAN_STATUS["running"] = True
                SCAN_STATUS["scanned"] = 0
                SCAN_STATUS["total"] = len(cached_symbols)
                SCAN_STATUS["market"] = MARKET_TYPE
                SCAN_STATUS["working_url"] = working_url
                SCAN_STATUS["owner"] = OWNER_LABEL

            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [
                    pool.submit(_scan_one_symbol, sym, working_url, session)
                    for sym in cached_symbols
                ]
                for fut in as_completed(futures):
                    if _stop_event.is_set():
                        break
                    sig = None
                    try:
                        sig = fut.result()
                    except Exception:
                        sig = None
                    now_ts = time.time()
                    with _lock:
                        prune_signals_locked(now_ts)
                        if sig:
                            cd_key = f"DIV30:{sig['symbol']}"
                            if (now_ts - ALERT_HISTORY.get(cd_key, 0.0)) >= ALERT_COOLDOWN_SECONDS:
                                ALERT_HISTORY[cd_key] = now_ts
                                SIGNALS.insert(0, sig)
                                del SIGNALS[300:]
                        SCAN_STATUS["scanned"] += 1

            with _lock:
                prune_signals_locked(time.time())
                SCAN_STATUS["last_cycle"] = format_pkt_time(datetime.now(timezone.utc))
        except Exception:
            pass

        for _ in range(5):
            if _stop_event.is_set():
                break
            with _lock:
                prune_signals_locked(time.time())
            time.sleep(1)

    with _lock:
        SCAN_STATUS["running"] = False
    try:
        session.close()
    except Exception:
        pass


def ensure_worker_started() -> None:
    global _worker_started
    with _lock:
        if not _worker_started:
            _stop_event.clear()
            threading.Thread(target=_bg_loop, daemon=True).start()
            _worker_started = True


@app.on_event("startup")
def on_startup() -> None:
    ensure_worker_started()


@app.on_event("shutdown")
def on_shutdown() -> None:
    _stop_event.set()


@app.post("/api/login")
async def login(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    key_input = str(body.get("key", "")).strip()
    if not key_input or not hmac.compare_digest(key_input, ACCESS_KEY):
        return JSONResponse({"ok": False, "error": "Invalid Access Key"}, status_code=401)

    resp = JSONResponse({"ok": True})
    resp.set_cookie(
        key=COOKIE_NAME,
        value=AUTH_TOKEN,
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 30,
        path="/",
    )
    return resp


@app.post("/api/logout")
def logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(COOKIE_NAME, path="/")
    return resp


@app.get("/api/signals")
def get_signals(request: Request):
    ensure_worker_started()
    if not is_authorized(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    now_ts = time.time()
    with _lock:
        prune_signals_locked(now_ts)
        return {
            "status": dict(SCAN_STATUS),
            "signals": list(SIGNALS),
        }


@app.post("/api/clear")
def clear_signals(request: Request):
    ensure_worker_started()
    if not is_authorized(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    with _lock:
        SIGNALS.clear()
        ALERT_HISTORY.clear()
        return JSONResponse({"ok": True})


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>FREEDOM WITH AHMII — Bullish Divergence</title>
  <style>
    * { box-sizing: border-box; font-family: 'Segoe UI', Arial, sans-serif; }
    body {
      margin: 0;
      background: #05080e;
      color: #f8fafc;
      min-height: 100vh;
      padding: 18px;
    }
    .lock-wrap {
      min-height: 90vh;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .lock-card {
      width: 100%;
      max-width: 380px;
      background: #090d16;
      border: 1px solid #1e293b;
      border-radius: 14px;
      padding: 24px;
      text-align: center;
    }
    .lock-title { font-size: 18px; font-weight: 900; color: #ffffff; }
    .lock-sub { font-size: 12px; color: #34d399; font-weight: 700; margin-top: 4px; margin-bottom: 18px; }
    .lock-input {
      width: 100%;
      background: #0e1524;
      border: 1px solid #28354d;
      color: #ffffff;
      border-radius: 9px;
      padding: 10px 12px;
      font-size: 14px;
      margin-bottom: 12px;
      outline: none;
    }
    .lock-input:focus { border-color: #34d399; }
    .lock-btn {
      width: 100%;
      background: #10b981;
      color: #04120d;
      border: none;
      border-radius: 9px;
      padding: 10px 14px;
      font-size: 14px;
      font-weight: 800;
      cursor: pointer;
    }
    .lock-err { color: #fda4af; font-size: 12px; margin-top: 10px; min-height: 16px; }

    .wrap { max-width: 1400px; margin: 0 auto; display: none; }
    .top-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      padding-bottom: 14px;
      margin-bottom: 18px;
      border-bottom: 1px solid #1b2434;
      flex-wrap: wrap;
    }
    .status-line {
      font-size: 12.5px;
      color: #94a3b8;
      display: flex;
      gap: 16px;
      flex-wrap: wrap;
      align-items: center;
    }
    .status-line b { color: #38bdf8; }
    .brand-box {
      background: #0b1615;
      border: 1px solid #1c352c;
      border-radius: 12px;
      padding: 10px 16px;
      text-align: center;
    }
    .brand-title { font-size: 15px; font-weight: 900; color: #ffffff; }
    .brand-sub { font-size: 12px; font-weight: 800; color: #34d399; margin-top: 2px; }
    .panel {
      background: #090d16;
      border: 1px solid #1e293b;
      border-radius: 12px;
      padding: 16px;
    }
    .panel-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 14px;
      padding-bottom: 10px;
      border-bottom: 1px solid #141c2b;
      gap: 10px;
      flex-wrap: wrap;
    }
    .panel-title { font-size: 16px; font-weight: 900; color: #34d399; letter-spacing: 0.6px; }
    .right-tools { display: flex; align-items: center; gap: 10px; }
    .cnt-badge {
      font-size: 12px;
      font-weight: 800;
      color: #e2e8f0;
      background: #111827;
      border: 1px solid #263248;
      padding: 4px 11px;
      border-radius: 999px;
    }
    .btn-sm {
      background: #1e1318;
      color: #fda4af;
      border: 1px solid #881337;
      border-radius: 8px;
      padding: 6px 12px;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
    }
    .btn-lock {
      background: #111827;
      color: #cbd5e1;
      border: 1px solid #334155;
      border-radius: 8px;
      padding: 6px 12px;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
    }
    .coin-grid {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      min-height: 70px;
      align-items: center;
    }
    .coin-card {
      background: #101726;
      border: 1px solid #28354d;
      border-radius: 10px;
      padding: 10px 14px;
      min-width: 195px;
      max-width: 275px;
      cursor: pointer;
      transition: 0.15s;
    }
    .coin-card:hover {
      border-color: #34d399;
      background: #142236;
    }
    .sym { font-size: 14px; font-weight: 900; color: #ffffff; }
    .price { font-size: 12px; font-weight: 800; color: #34d399; margin-top: 3px; }
    .info { font-size: 11px; color: #cbd5e1; margin-top: 3px; line-height: 1.35; }
    .time { font-size: 10.5px; color: #94a3b8; margin-top: 4px; }
    .empty { color: #64748b; font-size: 13px; }
  </style>
</head>
<body>
  <div class="lock-wrap" id="lockScreen">
    <div class="lock-card">
      <div class="lock-title">FREEDOM WITH AHMII</div>
      <div class="lock-sub">PRIVATE LOCKED ACCESS</div>
      <input type="password" id="keyInput" class="lock-input" placeholder="Enter Access Key" onkeydown="if(event.key==='Enter') unlockApp()" />
      <button class="lock-btn" onclick="unlockApp()">Unlock</button>
      <div class="lock-err" id="lockErr"></div>
    </div>
  </div>

  <div class="wrap" id="appScreen">
    <div class="top-header">
      <div class="status-line">
        <span>Market: <b>SPOT USDT</b></span>
        <span>Rule: <b>1H RSI 25–40 + Div + 30m RSI &gt; 1H RSI</b></span>
        <span>Scanned: <b id="stScan">0/0</b></span>
        <span>Cycle: <b id="stCycle">--</b></span>
      </div>
      <div class="brand-box">
        <div class="brand-title">FREEDOM WITH AHMII</div>
        <div class="brand-sub">03254112787</div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <span class="panel-title">BULLISH DIVERGENCE (1H + 30m &gt; 1H)</span>
        <div class="right-tools">
          <span class="cnt-badge" id="sigCount">0</span>
          <button class="btn-sm" onclick="clearList()">Clear Signals</button>
          <button class="btn-lock" onclick="lockApp()">Lock</button>
        </div>
      </div>
      <div class="coin-grid" id="signalsGrid"></div>
    </div>
  </div>

  <script>
    let pollTimer = null;

    function showLock(msg = "") {
      if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
      document.getElementById("appScreen").style.display = "none";
      document.getElementById("lockScreen").style.display = "flex";
      document.getElementById("lockErr").textContent = msg;
      document.getElementById("keyInput").focus();
    }

    function showApp() {
      document.getElementById("lockScreen").style.display = "none";
      document.getElementById("appScreen").style.display = "block";
      document.getElementById("lockErr").textContent = "";
      poll();
      if (!pollTimer) pollTimer = setInterval(poll, 2000);
    }

    async function unlockApp() {
      const key = document.getElementById("keyInput").value.trim();
      if (!key) {
        document.getElementById("lockErr").textContent = "Access key likhein.";
        return;
      }
      try {
        const res = await fetch("/api/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ key })
        });
        if (res.ok) {
          document.getElementById("keyInput").value = "";
          showApp();
        } else {
          document.getElementById("lockErr").textContent = "Ghalat access key!";
        }
      } catch (e) {
        document.getElementById("lockErr").textContent = "Server se rabta nahi ho saka.";
      }
    }

    async function lockApp() {
      try { await fetch("/api/logout", { method: "POST" }); } catch (e) {}
      showLock();
    }

    async function clearList() {
      try {
        const res = await fetch("/api/clear", { method: "POST" });
        if (res.status === 401) return showLock();
      } catch (e) {}
      poll();
    }

    function renderSignals(items) {
      const grid = document.getElementById("signalsGrid");
      document.getElementById("sigCount").textContent = String(items.length);
      grid.innerHTML = "";

      if (!items.length) {
        const div = document.createElement("div");
        div.className = "empty";
        div.textContent = "Scanning Spot USDT for Bullish Divergence (1H RSI 25–40 & 30m RSI > 1H RSI)...";
        grid.appendChild(div);
        return;
      }

      for (const s of items) {
        const card = document.createElement("div");
        card.className = "coin-card";
        card.onclick = () => {
          window.open(
            `https://www.tradingview.com/chart/?symbol=BINANCE:${s.symbol}&interval=${s.timeframe || 60}`,
            "_blank"
          );
        };
        card.innerHTML = `
          <div class="sym">${s.symbol}</div>
          <div class="price">Price: ${s.price}</div>
          <div class="info">1H RSI: ${s.rsi_now} (Prev ${s.rsi_prev}) · 30m: ${s.rsi_30m}</div>
          <div class="info">Low: ${s.low_now} &lt; Prev ${s.low_prev} (${s.candles}c)</div>
          <div class="time">Time: ${s.detected_at}</div>
        `;
        grid.appendChild(card);
      }
    }

    async function poll() {
      try {
        const res = await fetch("/api/signals");
        if (res.status === 401) {
          showLock();
          return;
        }
        const data = await res.json();
        const st = data.status || {};
        document.getElementById("stScan").textContent = `${st.scanned || 0}/${st.total || 0}`;
        document.getElementById("stCycle").textContent = st.last_cycle || "--";
        renderSignals(data.signals || []);
      } catch (e) {}
    }

    (async function init() {
      try {
        const res = await fetch("/api/signals");
        if (res.ok) showApp();
        else showLock();
      } catch (e) {
        showLock();
      }
    })();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return HTML_PAGE
