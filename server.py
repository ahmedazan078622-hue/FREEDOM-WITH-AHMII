def _find_1h_divergence(
    df_1h: pd.DataFrame,
    df_30m: pd.DataFrame,
    min_bars: int = 5,
    max_bars: int = 60,
    rsi_min: float = 22.0,
    rsi_max: float = 40.0,
) -> Optional[Dict[str, Any]]:
    # 1. Data validation: 1H aur 30m dono zaroori hain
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
    prev_closed_idx = len(df_1h) - 2

    live_rsi = float(rsis[live_idx])
    closed_rsi = float(rsis[prev_closed_idx])
    rsi_30m = float(rsi_30m_s.iloc[-1])

    if np.isnan(live_rsi) or np.isnan(closed_rsi) or np.isnan(rsi_30m):
        return None

    # 2. STRICT RULE: 30m RSI har haal mein 1H RSI se zyada hona chahiye (warna no signal)
    if rsi_30m <= live_rsi:
        return None

    # 3. 1H RSI bounce confirmation (kam az kam 1.5 point upar mud raha ho)
    if (live_rsi - closed_rsi) < 1.5:
        return None

    # 4. Bullish Candle Confirmation (Green candle ya strong lower-wick rejection)
    c_open = opens[prev_closed_idx]
    c_close = closes[prev_closed_idx]
    c_low = lows[prev_closed_idx]
    c_high = highs[prev_closed_idx]
    candle_range = max(c_high - c_low, 1e-9)
    lower_wick = min(c_open, c_close) - c_low

    is_green_candle = c_close > c_open
    is_pinbar_rejection = (lower_wick / candle_range) >= 0.45
    if not (is_green_candle or is_pinbar_rejection):
        return None

    # 5. Volume check (agar volume column mojood ho to dead volume ignore karein)
    if "volume" in df_1h.columns:
        vols = df_1h["volume"].to_numpy(dtype=float)
        avg_vol = float(np.mean(vols[-22:-2]))
        if avg_vol > 0 and vols[prev_closed_idx] < (avg_vol * 0.7):
            return None

    # Current swing low
    curr_idx = live_idx if lows[live_idx] < lows[prev_closed_idx] else prev_closed_idx
    curr_low = float(lows[curr_idx])
    curr_rsi = float(rsis[curr_idx])
    if np.isnan(curr_rsi):
        return None

    is_uptrend = closes[prev_closed_idx] > ema200[prev_closed_idx]

    # 6. Pichle strong pivot lows dhoondhein (left 2 & right 2 candles check)
    start_idx = max(2, curr_idx - max_bars)
    end_idx = curr_idx - min_bars

    for i in range(end_idx, start_idx - 1, -1):
        if np.isnan(rsis[i]):
            continue

        # Strong Swing Low check
        if not (
            lows[i] <= lows[i - 1]
            and lows[i] <= lows[i - 2]
            and lows[i] < lows[i + 1]
            and lows[i] < lows[i + 2]
        ):
            continue

        prev_low = float(lows[i])
        prev_rsi = float(rsis[i])

        # Clean structure check: beech ki kisi candle ne current low ke neeche close na kiya ho
        between_closes = closes[i + 1 : curr_idx]
        if len(between_closes) > 0 and np.min(between_closes) < curr_low:
            continue

        # --- CASE A: REGULAR BULLISH (Oversold Reversal) ---
        if rsi_min <= curr_rsi <= rsi_max:
            price_drop_pct = (prev_low - curr_low) / prev_low
            rsi_gain = curr_rsi - prev_rsi
            if price_drop_pct >= 0.0025 and rsi_gain >= 3.0:
                return {
                    "type": "REGULAR_BULLISH",
                    "prev_low": prev_low,
                    "curr_low": curr_low,
                    "prev_rsi": round(prev_rsi, 2),
                    "curr_rsi": round(curr_rsi, 2),
                    "live_rsi": round(live_rsi, 2),
                    "rsi_30m": round(rsi_30m, 2),
                    "bars_apart": int(curr_idx - i),
                }

        # --- CASE B: HIDDEN BULLISH (Uptrend Continuation above EMA 200) ---
        if is_uptrend and (32.0 <= curr_rsi <= 52.0):
            price_higher_pct = (curr_low - prev_low) / prev_low
            rsi_drop = prev_rsi - curr_rsi
            if price_higher_pct >= 0.0025 and rsi_drop >= 3.0:
                return {
                    "type": "HIDDEN_BULLISH",
                    "prev_low": prev_low,
                    "curr_low": curr_low,
                    "prev_rsi": round(prev_rsi, 2),
                    "curr_rsi": round(curr_rsi, 2),
                    "live_rsi": round(live_rsi, 2),
                    "rsi_30m": round(rsi_30m, 2),
                    "bars_apart": int(curr_idx - i),
                }

    return None
