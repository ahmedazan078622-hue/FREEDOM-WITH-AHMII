import os
import threading
import time
from datetime import datetime, timedelta, timezone
from flask import Flask, jsonify, render_template_string
import pandas as pd
import requests

app = Flask(__name__)

PKT = timezone(timedelta(hours=5))
BINANCE_BASE = "https://api.binance.com/api/v3"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0"})

STATE = {
    "running": False,
    "pairs_checked": 0,
    "total_pairs": 0,
    "signals": [],
    "last_scan_pkt": None,
    "error": None,
}
LOCK = threading.Lock()
WORKER_THREAD = None


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, 1e-12)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def fetch_spot_usdt_symbols(limit: int = 100) -> list[str]:
    resp = SESSION.get(f"{BINANCE_BASE}/ticker/24hr", timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list):
        return []
    pairs = [
        item for item in data
        if isinstance(item.get("symbol"), str)
        and item["symbol"].endswith("USDT")
        and not item["symbol"].endswith(("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT"))
    ]
    pairs.sort(key=lambda x: float(x.get("quoteVolume") or 0.0), reverse=True)
    return [p["symbol"] for p in pairs[:limit]]


def fetch_klines(symbol: str, interval: str, limit: int = 80) -> pd.DataFrame | None:
    resp = SESSION.get(
        f"{BINANCE_BASE}/klines",
        params={"symbol": symbol, "interval": interval, "limit": limit},
        timeout=10,
    )
    resp.raise_for_status()
    rows = resp.json()
    if not isinstance(rows, list) or len(rows) < 20:
        return None

    df = pd.DataFrame(
        rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore",
        ],
    )
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if len(df) < 20:
        return None

    df["rsi"] = compute_rsi(df["close"], 14)
    return df


def check_live_1h_div(symbol: str) -> dict | None:
    df_1h = fetch_klines(symbol, "1h", limit=80)
    df_30m = fetch_klines(symbol, "30m", limit=80)
    if df_1h is None or df_30m is None:
        return None

    # Live / unclosed current 1H candle (-1)
    o_1h = float(df_1h["open"].iloc[-1])
    l_1h = float(df_1h["low"].iloc[-1])
    c_1h = float(df_1h["close"].iloc[-1])

    rsi_1h_prev = float(df_1h["rsi"].iloc[-2])
    rsi_1h_now = float(df_1h["rsi"].iloc[-1])

    rsi_30m_prev = float(df_30m["rsi"].iloc[-2])
    rsi_30m_now = float(df_30m["rsi"].iloc[-1])

    # 1. 1H RSI between 25 and 40
    in_rsi_25_40 = 25.0 <= rsi_1h_now <= 40.0

    # 2. 30m RSI > 1H RSI and 30m momentum rising
    momo_30m_ok = (rsi_30m_now > rsi_1h_now) and (rsi_30m_now > rsi_30m_prev)

    # 3. Live candle lower low + wick bounce up
    prev_low = float(df_1h["low"].iloc[-10:-1].min())
    wick_bounce = (l_1h < prev_low) and (c_1h > l_1h) and (l_1h < min(o_1h, c_1h))

    # 4. Bullish divergence support (price lower low, RSI above prior low & not dropping)
    prev_rsi_low = float(df_1h["rsi"].iloc[-10:-1].min())
    div_ok = (rsi_1h_now > prev_rsi_low) and (rsi_1h_now >= rsi_1h_prev)

    if in_rsi_25_40 and momo_30m_ok and wick_bounce and div_ok:
        return {
            "symbol": symbol,
            "type": "1H LIVE DIV (25-40)",
            "price": c_1h,
            "rsi_1h": f"{rsi_1h_prev:.1f} -> {rsi_1h_now:.1f}",
            "rsi_30m": f"{rsi_30m_prev:.1f} -> {rsi_30m_now:.1f}",
            "lows": f"{prev_low} -> {l_1h}",
            "candles": "LIVE 1H + 30m",
            "detected_pkt": datetime.now(PKT).strftime("%H:%M:%S PKT"),
        }
    return None


def scanner_worker():
    while True:
        with LOCK:
            if not STATE["running"]:
                STATE["pairs_checked"] = 0
                break

        try:
            symbols = fetch_spot_usdt_symbols(limit=100)
            with LOCK:
                STATE["total_pairs"] = len(symbols)
                STATE["pairs_checked"] = 0
                STATE["error"] = None

            found = []
            for idx, sym in enumerate(symbols, start=1):
                with LOCK:
                    if not STATE["running"]:
                        break
                    STATE["pairs_checked"] = idx

                try:
                    sig = check_live_1h_div(sym)
                    if sig:
                        found.append(sig)
                except Exception:
                    continue

                time.sleep(0.1)

            with LOCK:
                if STATE["running"]:
                    STATE["signals"] = found
                    STATE["last_scan_pkt"] = datetime.now(PKT).strftime("%Y-%m-%d %H:%M:%S PKT")

        except Exception as exc:
            with LOCK:
                STATE["error"] = str(exc)

        for _ in range(10):
            with LOCK:
                if not STATE["running"]:
                    break
            time.sleep(1)


PAGE_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Freedom With Ahmii — Live 1H Divergence</title>
  <style>
    body { font-family: Arial, sans-serif; background: #0f172a; color: #f1f5f9; margin: 24px; }
    .btn { padding: 8px 14px; margin-right: 8px; border: none; border-radius: 6px; font-weight: bold; cursor: pointer; }
    .start { background: #16a34a; color: #fff; }
    .stop { background: #dc2626; color: #fff; }
    .clear { background: #475569; color: #fff; }
    .meta { margin: 14px 0; color: #cbd5e1; }
    table { width: 100%; border-collapse: collapse; background: #1e293b; }
    th, td { border: 1px solid #334155; padding: 10px; text-align: left; }
    th { background: #0f172a; }
  </style>
</head>
<body>
  <h2>Dabba 1: Live 1H Bullish Divergence (1H RSI 25–40 • 30m RSI &gt; 1H RSI &amp; Up)</h2>
  <div>
    <button class="btn start" onclick="act('/start')">Start Divergence</button>
    <button class="btn stop" onclick="act('/stop')">Stop Divergence</button>
    <button class="btn clear" onclick="act('/clear')">Clear Divergence</button>
  </div>
  <div class="meta" id="meta">Loading...</div>
  <table>
    <thead>
      <tr>
        <th>Symbol</th><th>Type</th><th>Price</th><th>1H RSI (Prev → Now)</th>
        <th>30m RSI (Prev → Now)</th><th>Lows (Prev → Now)</th><th>Candles</th><th>Detected (PKT)</th>
      </tr>
    </thead>
    <tbody id="tbody"></tbody>
  </table>
  <script>
    async function act(path) {
      await fetch(path, { method: 'POST' });
      await refresh();
    }
    async function refresh() {
      try {
        const res = await fetch('/status');
        const d = await res.json();
        document.getElementById('meta').innerText =
          `Status: ${d.running ? 'RUNNING' : 'STOPPED'} | Pairs: ${d.pairs_checked}/${d.total_pairs} | Signals: ${d.signals.length} | Last Scan: ${d.last_scan_pkt || '-'}${d.error ? ' | Note: ' + d.error : ''}`;
        const tb = document.getElementById('tbody');
        if (!d.signals || !d.signals.length) {
          tb.innerHTML = '<tr><td colspan="8">No live 1H divergence signals right now.</td></tr>';
          return;
        }
        tb.innerHTML = d.signals.map(s => `
          <tr>
            <td>${s.symbol}</td>
            <td>${s.type}</td>
            <td>${s.price}</td>
            <td>${s.rsi_1h}</td>
            <td>${s.rsi_30m}</td>
            <td>${s.lows}</td>
            <td>${s.candles}</td>
            <td>${s.detected_pkt}</td>
          </tr>
        `).join('');
      } catch (e) {
        document.getElementById('meta').innerText = 'Status: Connecting...';
      }
    }
    refresh();
    setInterval(refresh, 2500);
  </script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(PAGE_HTML)


@app.route("/health")
def health():
    return jsonify({"ok": True})


@app.route("/status")
def status():
    with LOCK:
        return jsonify({
            "running": STATE["running"],
            "pairs_checked": STATE["pairs_checked"],
            "total_pairs": STATE["total_pairs"],
            "signals": list(STATE["signals"]),
            "last_scan_pkt": STATE["last_scan_pkt"],
            "error": STATE["error"],
        })


@app.route("/start", methods=["POST"])
def start_scan():
    global WORKER_THREAD
    with LOCK:
        STATE["running"] = True
        STATE["error"] = None
        if WORKER_THREAD is None or not WORKER_THREAD.is_alive():
            WORKER_THREAD = threading.Thread(target=scanner_worker, daemon=True)
            WORKER_THREAD.start()
    return jsonify({"ok": True, "running": True})


@app.route("/stop", methods=["POST"])
def stop_scan():
    with LOCK:
        STATE["running"] = False
    return jsonify({"ok": True, "running": False})


@app.route("/clear", methods=["POST"])
def clear_signals():
    with LOCK:
        STATE["signals"] = []
    return jsonify({"ok": True})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    app.run(host="0.0.0.0", port=port, threaded=True)
