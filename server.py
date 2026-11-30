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

STATE = {
    "running": False,
    "pairs_checked": 0,
    "signals": [],
    "last_scan_pkt": None,
    "error": None,
}
LOCK = threading.Lock()
STOP_EVENT = threading.Event()


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, 1e-12)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def fetch_spot_usdt_symbols(limit: int = 120) -> list[str]:
    resp = requests.get(f"{BINANCE_BASE}/ticker/24hr", timeout=12)
    resp.raise_for_status()
    tickers = resp.json()
    usdt_pairs = [
        t for t in tickers
        if isinstance(t.get("symbol"), str)
        and t["symbol"].endswith("USDT")
        and not t["symbol"].endswith(("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT"))
    ]
    usdt_pairs.sort(key=lambda x: float(x.get("quoteVolume", 0.0)), reverse=True)
    return [t["symbol"] for t in usdt_pairs[:limit]]


def fetch_klines(symbol: str, interval: str, limit: int = 100) -> pd.DataFrame:
    resp = requests.get(
        f"{BINANCE_BASE}/klines",
        params={"symbol": symbol, "interval": interval, "limit": limit},
        timeout=10,
    )
    resp.raise_for_status()
    rows = resp.json()
    df = pd.DataFrame(
        rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore",
        ],
    )
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["rsi"] = compute_rsi(df["close"], 14)
    return df


def check_dabba1_live_divergence(symbol: str) -> dict | None:
    df_1h = fetch_klines(symbol, "1h", limit=100)
    df_30m = fetch_klines(symbol, "30m", limit=100)
    if len(df_1h) < 15 or len(df_30m) < 5:
        return None

    # Live / unclosed current 1H candle (-1)
    o_1h = float(df_1h["open"].iloc[-1])
    l_1h = float(df_1h["low"].iloc[-1])
    c_1h = float(df_1h["close"].iloc[-1])

    rsi_1h_prev = float(df_1h["rsi"].iloc[-2])
    rsi_1h_now = float(df_1h["rsi"].iloc[-1])

    rsi_30m_prev = float(df_30m["rsi"].iloc[-2])
    rsi_30m_now = float(df_30m["rsi"].iloc[-1])

    # 1. 1H RSI strictly between 25 and 40
    in_rsi_range = 25.0 <= rsi_1h_now <= 40.0

    # 2. 30m RSI > 1H RSI and 30m momentum positive (rising)
    momo_30m_ok = (rsi_30m_now > rsi_1h_now) and (rsi_30m_now > rsi_30m_prev)

    # 3. Current live candle makes a lower low + wick bounce upward
    prev_low = float(df_1h["low"].iloc[-10:-1].min())
    wick_bounce = (l_1h < prev_low) and (c_1h > l_1h) and (l_1h < min(o_1h, c_1h))

    # 4. Bullish divergence support: price makes lower low, 1H RSI stays above prior low
    prev_rsi_low = float(df_1h["rsi"].iloc[-10:-1].min())
    div_ok = (rsi_1h_now > prev_rsi_low) and (rsi_1h_now >= rsi_1h_prev)

    if in_rsi_range and momo_30m_ok and wick_bounce and div_ok:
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


def scan_loop():
    while not STOP_EVENT.is_set():
        with LOCK:
            if not STATE["running"]:
                break
        try:
            symbols = fetch_spot_usdt_symbols(limit=120)
            found = []
            for idx, sym in enumerate(symbols, start=1):
                if STOP_EVENT.is_set():
                    break
                with LOCK:
                    if not STATE["running"]:
                        break
                    STATE["pairs_checked"] = idx

                sig = check_dabba1_live_divergence(sym)
                if sig:
                    found.append(sig)
                time.sleep(0.12)

            with LOCK:
                STATE["signals"] = found
                STATE["last_scan_pkt"] = datetime.now(PKT).strftime("%Y-%m-%d %H:%M:%S PKT")
                STATE["error"] = None
        except Exception as exc:
            with LOCK:
                STATE["error"] = str(exc)

        for _ in range(15):
            if STOP_EVENT.is_set():
                break
            with LOCK:
                if not STATE["running"]:
                    break
            time.sleep(1)


HTML_PAGE = """
<!doctype html>
<html>
<head>
  <title>Freedom With Ahmii — Live 1H Divergence</title>
  <style>
    body { font-family: Arial, sans-serif; background: #0f172a; color: #e2e8f0; padding: 24px; }
    button { padding: 8px 14px; margin-right: 8px; cursor: pointer; border: none; border-radius: 6px; font-weight: bold; }
    .start { background: #16a34a; color: white; }
    .stop { background: #dc2626; color: white; }
    .clear { background: #475569; color: white; }
    table { width: 100%; border-collapse: collapse; margin-top: 16px; background: #1e293b; }
    th, td { padding: 10px; border: 1px solid #334155; text-align: left; }
  </style>
</head>
<body>
  <h2>Dabba 1: Live 1H Bullish Divergence (1H RSI 25–40 • 30m RSI &gt; 1H RSI &amp; Up)</h2>
  <button class="start" onclick="fetch('/start', {method:'POST'}).then(load)">Start Divergence</button>
  <button class="stop" onclick="fetch('/stop', {method:'POST'}).then(load)">Stop Divergence</button>
  <button class="clear" onclick="fetch('/clear', {method:'POST'}).then(load)">Clear Divergence</button>
  <p id="status">Loading...</p>
  <table>
    <thead>
      <tr>
        <th>Symbol</th><th>Type</th><th>Price</th><th>1H RSI (Prev → Now)</th>
        <th>30m RSI</th><th>Lows (Prev → Now)</th><th>Candles</th><th>Detected (PKT)</th>
      </tr>
    </thead>
    <tbody id="rows"></tbody>
  </table>
  <script>
    async function load() {
      const r = await fetch('/status');
      const d = await r.json();
      document.getElementById('status').innerText =
        `Status: ${d.running ? 'RUNNING' : 'STOPPED'} | Pairs Checked: ${d.pairs_checked} | Signals: ${d.signals.length} | Last Scan: ${d.last_scan_pkt || '-'}${d.error ? ' | Error: ' + d.error : ''}`;
      const tb = document.getElementById('rows');
      if (!d.signals.length) {
        tb.innerHTML = '<tr><td colspan="8">No live signals matching conditions right now.</td></tr>';
        return;
      }
      tb.innerHTML = d.signals.map(s => `
        <tr>
          <td>${s.symbol}</td><td>${s.type}</td><td>${s.price}</td><td>${s.rsi_1h}</td>
          <td>${s.rsi_30m}</td><td>${s.lows}</td><td>${s.candles}</td><td>${s.detected_pkt}</td>
        </tr>`).join('');
    }
    load();
    setInterval(load, 3000);
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/status")
def status():
    with LOCK:
        return jsonify(dict(STATE))


@app.route("/start", methods=["POST"])
def start():
    with LOCK:
        if not STATE["running"]:
            STATE["running"] = True
            t = threading.Thread(target=scan_loop, daemon=True)
            t.start()
    return jsonify({"ok": True})


@app.route("/stop", methods=["POST"])
def stop():
    with LOCK:
        STATE["running"] = False
    return jsonify({"ok": True})


@app.route("/clear", methods=["POST"])
def clear():
    with LOCK:
        STATE["signals"] = []
    return jsonify({"ok": True})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
