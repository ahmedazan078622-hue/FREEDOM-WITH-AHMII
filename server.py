def _find_1h_divergence(
    df_1h: pd.DataFrame,
    min_bars: int = 4,
    max_bars: int = 65,
    rsi_min: float = 25.0,
    rsi_max: float = 42.0,
) -> Optional[Dict[str, Any]]:
    if df_1h.empty or len(df_1h) < max_bars + 20:
        return None

    rsi_1h_s = calculate_rsi(df_1h["close"], 14)
    lows = df_1h["low"].to_numpy(dtype=float)
    highs = df_1h["high"].to_numpy(dtype=float)
    closes = df_1h["close"].to_numpy(dtype=float)
    rsis = rsi_1h_s.to_numpy(dtype=float)

    live_idx = len(df_1h) - 1
    prev_closed_idx = len(df_1h) - 2

    live_rsi_1h = float(rsis[live_idx])
    closed_rsi_1h = float(rsis[prev_closed_idx])
    if np.isnan(live_rsi_1h) or np.isnan(closed_rsi_1h):
        return None

    if not (rsi_min <= live_rsi_1h <= rsi_max):
        return None

    # Current swing low (latest closed candle or live candle if lower)
    curr_idx = live_idx if lows[live_idx] <= lows[prev_closed_idx] else prev_closed_idx
    curr_low = float(lows[curr_idx])
    curr_rsi = float(rsis[curr_idx])
    if np.isnan(curr_rsi):
        return None

    # Bullish RSI direction: current/live RSI higher than prior swing/closed RSI
    if not (live_rsi_1h > closed_rsi_1h and live_rsi_1h > curr_rsi):
        return None

    for prev_idx in range(curr_idx - min_bars, max(2, curr_idx - max_bars), -1):
        left_slice = lows[max(0, prev_idx - 2) : prev_idx]
        right_slice = lows[prev_idx + 1 : min(len(lows), prev_idx + 3)]
        if len(left_slice) == 0 or len(right_slice) == 0:
            continue

        is_pivot_low = (
            lows[prev_idx] <= float(np.min(left_slice))
            and lows[prev_idx] <= float(np.min(right_slice))
        )
        if not is_pivot_low:
            continue

        prev_low = float(lows[prev_idx])
        prev_rsi = float(rsis[prev_idx])
        if np.isnan(prev_rsi):
            continue

        # Price makes a lower low (or equal/slightly lower low)
        if curr_low > prev_low * 1.001:
            continue

        # RSI makes a higher low (bullish divergence)
        if curr_rsi <= prev_rsi + 0.5:
            continue

        # Ensure there was a meaningful bounce/reaction between the two lows
        if prev_idx + 1 < curr_idx:
            mid_high = float(np.max(highs[prev_idx + 1 : curr_idx + 1]))
            if mid_high <= prev_low * 1.003:
                continue

        price = float(closes[live_idx])
        bar_diff = max(1, curr_idx - prev_idx)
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
