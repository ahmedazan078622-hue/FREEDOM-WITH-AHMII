def _is_clean_price_trendline(opens, highs, lows, closes, idx1, idx2):
    """
    Check karta hai ke idx1 se idx2 tak price trendline (lows[idx1] -> lows[idx2])
    shaffaf rahe: darmiyani kisi candle ki body trendline ko touch ya cross/break na kare.
    """
    if idx2 - idx1 < 2:
        return True

    y1 = float(lows[idx1])
    y2 = float(lows[idx2])
    span = float(idx2 - idx1)

    for i in range(idx1 + 1, idx2):
        line_y = y1 + (y2 - y1) * ((i - idx1) / span)
        body_low = min(float(opens[i]), float(closes[i]))
        # Agar darmiyani candle ki body trendline ke neeche ya usay touch/cross kare to reject
        if body_low <= line_y:
            return False

    return True


def _is_clean_rsi_trendline(rsi_series, idx1, idx2):
    """
    Check karta hai ke idx1 se idx2 tak RSI trendline (rsi[idx1] -> rsi[idx2])
    bilkul unbroken rahe: darmiyani RSI line trendline ko tod kar neeche cross na kare.
    """
    if idx2 - idx1 < 2:
        return True

    r1 = float(rsi_series[idx1])
    r2 = float(rsi_series[idx2])
    span = float(idx2 - idx1)

    for i in range(idx1 + 1, idx2):
        line_r = r1 + (r2 - r1) * ((i - idx1) / span)
        # Agar darmiyani RSI point trendline ko neeche cross/break kare to reject
        if float(rsi_series[i]) < line_r:
            return False

    return True


def _find_1h_divergence(klines_1h, klines_30m):
    """
    Dabba 1: 1H Bullish Divergence (Shaffaf Price & RSI Trendlines)
    Shartein:
      1. 1H RSI (14) 25 se 40 ke darmiyan ho.
      2. 30m RSI > 1H RSI ho.
      3. Price Lower Low banaye (curr_low < prev_low) aur RSI Higher Low (curr_rsi > prev_rsi).
      4. Price trendline shaffaf ho (darmiyani candle body trendline ko cross/break na kare).
      5. RSI trendline bhi unbroken rahe (RSI line trendline ko tod kar neeche cross na kare).
    """
    if not klines_1h or len(klines_1h) < 30 or not klines_30m or len(klines_30m) < 20:
        return None

    opens_1h = [float(k[1]) for k in klines_1h]
    highs_1h = [float(k[2]) for k in klines_1h]
    lows_1h = [float(k[3]) for k in klines_1h]
    closes_1h = [float(k[4]) for k in klines_1h]
    closes_30m = [float(k[4]) for k in klines_30m]

    rsi_1h = _calc_rsi(closes_1h, 14)
    rsi_30m = _calc_rsi(closes_30m, 14)

    if not rsi_1h or not rsi_30m:
        return None

    curr_idx = len(closes_1h) - 1
    curr_rsi_1h = rsi_1h[curr_idx]
    curr_rsi_30m = rsi_30m[-1]

    if curr_rsi_1h is None or curr_rsi_30m is None:
        return None

    # Shart 1 & 2: 1H RSI 25–40 ke darmiyan aur 30m RSI > 1H RSI
    if not (25.0 <= curr_rsi_1h <= 40.0):
        return None
    if curr_rsi_30m <= curr_rsi_1h:
        return None

    curr_low = lows_1h[curr_idx]
    curr_price = closes_1h[curr_idx]

    # Pichhle 3 se 200 candles mein swing low dhoondein (sab se qareebi ya mazboot valid match)
    max_lookback = min(200, curr_idx - 1)
    for lookback in range(3, max_lookback + 1):
        prev_idx = curr_idx - lookback
        prev_rsi = rsi_1h[prev_idx]
        if prev_rsi is None:
            continue

        prev_low = lows_1h[prev_idx]

        # Local swing low check (pichhla low apne aas paas ki candles se neeche ho)
        left_ok = prev_idx == 0 or prev_low <= lows_1h[prev_idx - 1]
        right_ok = prev_low <= lows_1h[prev_idx + 1]
        if not (left_ok and right_ok):
            continue

        # Shart 3: Price Lower Low + RSI Higher Low
        if curr_low >= prev_low:
            continue
        if curr_rsi_1h <= prev_rsi:
            continue

        # Shart 4: Price trendline shaffaf ho (koi darmiyani body cross/break na ho)
        if not _is_clean_price_trendline(opens_1h, highs_1h, lows_1h, closes_1h, prev_idx, curr_idx):
            continue

        # Shart 5: RSI trendline unbroken rahe (RSI line trendline ko cross/break na kare)
        if not _is_clean_rsi_trendline(rsi_1h, prev_idx, curr_idx):
            continue

        return {
            "type": "1H_BULL_DIV",
            "price": curr_price,
            "prev_rsi": round(prev_rsi, 2),
            "curr_rsi": round(curr_rsi_1h, 2),
            "rsi_30m": round(curr_rsi_30m, 2),
            "prev_low": prev_low,
            "curr_low": curr_low,
            "candles": lookback,
        }

    return None
