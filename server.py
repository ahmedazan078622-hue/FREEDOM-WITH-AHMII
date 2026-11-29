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
    prev_bar_idx = len(df_1h) - 2

    live_rsi_1h = float(rsis[live_idx])
    prev_bar_rsi = float(rsis[prev_bar_idx])
    rsi_30m_val = float(rsi_30m_s.iloc[-1])

    if np.isnan(live_rsi_1h) or np.isnan(prev_bar_rsi) or np.isnan(rsi_30m_val):
        return None

    # 1. 1H RSI <= 40.0
    if live_rsi_1h > rsi_max or not (rsi_min <= live_rsi_1h <= rsi_max):
        return None

    # 2. RSI upar ja raha ho
    if not (live_rsi_1h > prev_bar_rsi):
        return None

    # 3. 30m RSI > 1H RSI
    if rsi_30m_val <= live_rsi_1h:
        return None

    # 4. Current candle low se upar bounce kar rahi ho (green ya wick rejection)
    if not (closes[live_idx] > lows[live_idx] and highs[live_idx] >= closes[live_idx]):
        return None

    curr_low = float(lows[live_idx])
    curr_rsi = live_rsi_1h
    is_uptrend = closes[live_idx] > ema200[live_idx]
    price = float(closes[live_idx])

    start_idx = max(2, live_idx - max_bars)
    end_idx = live_idx - min_bars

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

        # Price trendline kisi candle body se na tute
        if not _is_clean_price_trendline(opens, closes, lows, prev_idx, live_idx):
            continue

        prev_low = float(lows[prev_idx])
        prev_rsi = float(rsis[prev_idx])

        between_lows = lows[prev_idx + 1 : live_idx]
        if len(between_lows) == 0:
            continue

        bar_diff = int(live_idx - prev_idx)

        # REGULAR BULLISH: Price Lower Low + Bounce Up | RSI Higher Low + Move Up
        price_drop_pct = (prev_low - curr_low) / prev_low
        rsi_gain = curr_rsi - prev_rsi
        clean_price_reg = np.min(between_lows) > curr_low
        clean_rsi_reg = _is_clean_rsi_line_bullish_reg(rsis, prev_idx, live_idx)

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

        # HIDDEN BULLISH: Uptrend above EMA 200, 1H RSI <= 40.0
        if is_uptrend and (30.0 <= curr_rsi <= rsi_max):
            price_higher_pct = (curr_low - prev_low) / prev_low
            rsi_drop = prev_rsi - curr_rsi
            clean_price_hid = np.min(between_lows) >= prev_low
            clean_rsi_hid = _is_clean_rsi_line_bullish_hid(rsis, prev_idx, live_idx)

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
