import ccxt
import pandas as pd
import numpy as np
import asyncio
import datetime
import schedule
import time
import os
from telegram import Bot

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
CHAT_ID = os.getenv("CHAT_ID")

SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT"]
TIMEFRAME = "15m"
BACKTEST_LENGTH = 1000

BINANCE = ccxt.binance({'enableRateLimit': True})
bot = Bot(token=TELEGRAM_TOKEN)
backtest_cache = {"timestamp": None, "results": {}}

def add_indicators(df):
    df = df.copy()
    df['ema20'] = df['close'].ewm(span=20, adjust=False).mean()
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd_hist'] = ema12 - ema26 - (ema12 - ema26).ewm(span=9, adjust=False).mean()
    delta = df['close'].diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_gain = pd.Series(gain).rolling(14).mean()
    avg_loss = pd.Series(loss).rolling(14).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    df['rsi'] = 100 - (100 / (1 + rs))
    df['bb_mid'] = df['close'].rolling(20).mean()
    df['bb_std'] = df['close'].rolling(20).std()
    df['bb_pos'] = (df['close'] - (df['bb_mid'] - 2*df['bb_std'])) / (4*df['bb_std'] + 1e-9)
    df['body'] = df['close'] - df['open']
    return df.dropna()

def predict_next_candle(df):
    last = df.iloc[-1]
    score = 0
    if last['close'] > last['ema20']: score += 1
    if last['macd_hist'] > 0: score += 1
    if 50 < last['rsi'] < 70: score += 0.5
    if last['bb_pos'] > 0.6: score += 0.5
    if last['body'] > 0: score += 0.5
    if last['close'] < last['ema20']: score -= 1
    if last['macd_hist'] < 0: score -= 1
    if last['rsi'] > 70 or last['rsi'] < 30: score -= 0.5
    if last['bb_pos'] < 0.4: score -= 0.5
    if last['body'] < 0: score -= 0.5
    if score >= 1: return "bullish"
    elif score <= -1: return "bearish"
    else: return "neutral"

def fetch_data(symbol, limit=100):
    ohlcv = BINANCE.fetch_ohlcv(symbol, TIMEFRAME, limit=limit)
    df = pd.DataFrame(ohlcv, columns=['ts','open','high','low','close','volume'])
    df['ts'] = pd.to_datetime(df['ts'], unit='ms', utc=True)
    df.set_index('ts', inplace=True)
    return df

def run_backtest(symbol):
    try:
        df = fetch_data(symbol, limit=BACKTEST_LENGTH+50)
        df = add_indicators(df)
        preds, reals = [], []
        for i in range(len(df)-1):
            sub = df.iloc[:i+1]
            pred = predict_next_candle(sub)
            preds.append(pred)
            real = "bullish" if df['close'].iloc[i+1] > df['close'].iloc[i] else "bearish"
            reals.append(real)
        paired = [(p,r) for p,r in zip(preds, reals) if p != "neutral"]
        if not paired: return None
        acc = np.mean([p==r for p,r in paired])
        return round(acc*100, 2)
    except Exception as e:
        print(f"Backtest error {symbol}: {e}")
        return None

def get_backtest_results():
    now = datetime.datetime.utcnow()
    if backtest_cache["timestamp"] is None or (now - backtest_cache["timestamp"]).total_seconds() > 3600:
        results = {}
        for sym in SYMBOLS:
            results[sym] = run_backtest(sym)
        backtest_cache["timestamp"] = now
        backtest_cache["results"] = results
    return backtest_cache["results"]

async def check_and_notify():
    try:
        results = []
        backtests = get_backtest_results()
        next_candle_time = None
        for symbol in SYMBOLS:
            df = fetch_data(symbol)
            df = add_indicators(df)
            pred = predict_next_candle(df)
            last_close = df['close'].iloc[-1]
            last_time = df.index[-1]
            next_candle_time = last_time + pd.Timedelta(minutes=15)
            emoji = "📈" if pred=="bullish" else "📉" if pred=="bearish" else "⚖️"
            acc = backtests.get(symbol, None)
            acc_text = f"– Backtest: {acc:.1f} %" if acc else ""
            results.append(f"{symbol}: {emoji} *{pred.upper()}* ({last_close:.2f} USDT) {acc_text}")
        msg = f"🕒 *Crypto 15m Forecast*\nVorhersage für {next_candle_time.strftime('%H:%M UTC')}:\n\n" + "\n".join(results)
        await bot.send_message(chat_id=CHAT_ID, text=msg, parse_mode="Markdown")
        print(f"Sent Telegram update at {datetime.datetime.utcnow()}")
    except Exception as e:
        print("Error sending message:", e)

def schedule_job():
    now = datetime.datetime.utcnow()
    minute = (now.minute // 15 + 1) * 15
    next_run = now.replace(minute=minute % 60, second=0, microsecond=0)
    if minute >= 60: next_run += datetime.timedelta(hours=1)
    next_run -= datetime.timedelta(minutes=1)
    delay = (next_run - now).total_seconds()
    print(f"Next message at {next_run.strftime('%H:%M:%S UTC')} (delay {delay:.1f}s)")
    time.sleep(max(0, delay))
    asyncio.run(check_and_notify())
    schedule.every(15).minutes.do(lambda: asyncio.run(check_and_notify()))
    while True:
        schedule.run_pending()
        time.sleep(5)

if __name__ == "__main__":
    print("Starting Railway Crypto Predictor Bot...")
    schedule_job()
