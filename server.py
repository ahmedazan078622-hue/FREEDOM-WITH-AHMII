import os
import re
import threading
import time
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

app = FastAPI(title="Freedom With Ahmii - Scanner")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_symbol_cache_lock = threading.Lock()
_cached_symbols: List[str] = []
_cached_symbols_ts: float = 0.0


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


# ==================== FASTAPI ENDPOINTS ====================
@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "market": MARKET_TYPE,
        "time_pkt": format_pkt_time(datetime.now(timezone.utc)),
    }


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Freedom With Ahmii</title>
  <style>
    body {
      font-family: system-ui, -apple-system, sans-serif;
      background: #0b0f19;
      color: #e5e7eb;
      margin: 0;
      padding: 18px;
      min-height: 100vh;
    }
    .wrap {
      max-width: 1200px;
      margin: 0 auto;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <!-- Empty Desktop -->
  </div>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
