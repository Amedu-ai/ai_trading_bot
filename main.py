



from multiprocessing import Process, freeze_support
from mybotacc import assets, get_dynamic_symbol_map, monitor_all_accounts
from spread import ProDynamicSpreadManagerML
import traceback
import logging
import h5py
import random
import subprocess
import psutil
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import json
import os
import glob
import MetaTrader5 as mt5
from dynamic_lot import calculate_ai_lot_size

import threading
from pathlib import Path
import shutil



import pandas as pd
import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from transformers import pipeline
import requests
from ta.trend import SMAIndicator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import   math
from datetime import datetime, time as dt_time

from typing import List
import time  # for time.sleep
from datetime import datetime, timedelta, timezone
from collections import defaultdict, deque
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
from dotenv import load_dotenv
import transformers
import sys
global symbol
global lot_size
from ai_setiment import  bert_sentiment_analysis_advanced

sys.path.append(os.path.dirname(os.path.abspath(__file__)))


#MODE = "inference"  # or inference mode to stop training
MODE = "train"  #if you want ai to train again



load_dotenv()  # load from .env file

# --- Load MT5 account configurations from environment ---
accounts_file = os.getenv("MT5_ACCOUNTS_FILE", "mt5_accounts.json")
api_key = os.getenv("API_KEY")



# === Logger Setup ===
logger = logging.getLogger("AI_Trading")
logger.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(asctime)s — %(levelname)s — %(message)s')
# Console handler
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.DEBUG)
console_handler.setFormatter(formatter)
# Debug file handler
file_handler = logging.FileHandler("ai_trading_debug.log", encoding='utf-8')
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(formatter)
# Error file handler
error_handler = logging.FileHandler("ai_trading_errors.log", encoding='utf-8')
error_handler.setLevel(logging.ERROR)
error_handler.setFormatter(formatter)
# Clear handlers to avoid duplication
if logger.hasHandlers():
    logger.handlers.clear()
# Add handlers
logger.addHandler(console_handler)
logger.addHandler(file_handler)
logger.addHandler(error_handler)
#def debug_log(message):
    #print(f"[DEBUG] {message}")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")




from datetime import datetime, timezone, timedelta, time as dtime
import time


os.chdir(os.path.dirname(os.path.abspath(__file__)))


def get_server_time():
    """Get MT5 server time, fallback to system UTC."""
    if hasattr(mt5, "time_current"):
        server_time = mt5.time_current()
        if server_time and server_time > 0:
            return server_time
    print("⚠️ Using fallback UTC time.")
    return int(datetime.now(timezone.utc).timestamp())


def get_symbol_sessions(symbol: str):
    info = mt5.symbol_info(symbol)
    if info is None:
        print(f"No info for symbol: {symbol}")
        return None

    if not info.visible:
        mt5.symbol_select(symbol, True)

    DEFAULT_FOREX_SESSIONS = [
        (0, 24 * 3600),  # Monday: open all day (already started Sunday 22:00)
        (0, 24 * 3600),  # Tuesday: open 24h
        (0, 24 * 3600),  # Wednesday: open 24h
        (0, 24 * 3600),  # Thursday: open 24h
        (0, 22 * 3600),  # Friday: open until 22:00
        (0, 0),  # Saturday: closed
        (22 * 3600, 24 * 3600),  # Sunday: open from 22:00 to midnight
    ]

    if hasattr(info, "session_deals") and hasattr(info, "session_volume"):
        try:
            session_deals = info.session_deals
            session_volume = info.session_volume

            if isinstance(session_deals, (list, tuple)) and isinstance(session_volume, (list, tuple)):
                sessions = []
                for i in range(7):
                    start = session_deals[i] if i < len(session_deals) else 0
                    end = session_volume[i] if i < len(session_volume) else 0
                    sessions.append((int(start), int(end)))
                if len(sessions) < 7:
                    sessions.extend([(0, 0)] * (7 - len(sessions)))

            elif isinstance(session_deals, (int, float)) and isinstance(session_volume, (int, float)):
                sessions = [(int(session_deals), int(session_volume))] * 7

            else:
                print(f"⚠️ Unexpected session data types for symbol {symbol}. Using fallback.")
                sessions = [(0, 0)] * 7

        except Exception as e:
            print(f"⚠️ Error reading sessions for symbol {symbol}: {e}. Using fallback.")
            sessions = [(0, 0)] * 7

    else:
        print(f"⚠️ Session data attributes not found for symbol {symbol}. Using fallback.")
        sessions = [(0, 0)] * 7

    if all(start == 0 and end == 0 for start, end in sessions):
        print(f"⚠️ All zero sessions for {symbol}. Applying default Forex session times.")
        sessions = DEFAULT_FOREX_SESSIONS

    return sessions


def seconds_to_time(seconds: int) -> dtime:
    if seconds >= 24*3600:
        seconds = seconds % (24*3600)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return dtime(hour=h, minute=m, second=s)


def is_market_open(symbol: str) -> bool:
    sessions = get_symbol_sessions(symbol)
    if sessions is None:
        return False

    server_timestamp = get_server_time()
    server_dt = datetime.fromtimestamp(server_timestamp, tz=timezone.utc)

    weekday = server_dt.weekday()
    seconds_now = server_dt.hour * 3600 + server_dt.minute * 60 + server_dt.second

    start, end = sessions[weekday]

    if start == 0 and end == 0:
        return False

    def in_session(start_sec, end_sec, now_sec):
        if start_sec < end_sec:
            return start_sec <= now_sec < end_sec
        else:
            return now_sec >= start_sec or now_sec < end_sec

    return in_session(start, end, seconds_now)



def get_next_market_open(symbol: str):
    sessions = get_symbol_sessions(symbol)
    if sessions is None:
        return None

    server_timestamp = get_server_time()
    server_dt = datetime.fromtimestamp(server_timestamp, tz=timezone.utc)
    weekday = server_dt.weekday()  # 0=Mon ... 6=Sun
    seconds_now = server_dt.hour * 3600 + server_dt.minute * 60 + server_dt.second

    print(f"DEBUG: Server time {server_dt}, weekday {weekday}, seconds now {seconds_now}")

    for i in range(7):
        day = (weekday + i) % 7
        start, end = sessions[day]
        print(f"DEBUG: Checking day {day} session start {start}, end {end}")

        if start == 0 and end == 0:
            continue  # Closed day, skip

        if i == 0:
            # Today
            if seconds_now < start:
                # Market opens later today
                next_open = datetime.combine(
                    server_dt.date(),
                    seconds_to_time(start),
                    tzinfo=timezone.utc
                )
                print(f"DEBUG: Next open today at {next_open}")
                return next_open
            elif seconds_now >= end:
                # Today's session already ended, continue to tomorrow
                print("DEBUG: Today's session already ended")
                continue
            else:
                # Already open now
                print("DEBUG: Market already open today")
                return server_dt
        else:
            # Future day
            next_date = server_dt.date() + timedelta(days=i)
            next_open = datetime.combine(next_date, seconds_to_time(start), tzinfo=timezone.utc)
            print(f"DEBUG: Next open in {i} day(s) at {next_open}")
            return next_open

    return None
import concurrent.futures

def trading_loop(symbols):
    while True:
        for symbol in symbols:
            try:
                if not is_market_open(symbol):
                    next_open = get_next_market_open(symbol)
                    if next_open:
                        print(f"🚫 {symbol} market closed. Next open: {next_open.strftime('%Y-%m-%d %H:%M:%S')} UTC")
                    else:
                        print(f"⚠️ Could not determine next open for {symbol}")
                else:
                    print(f"✅ Market open for {symbol} — running trading strategy...")
                    # run_strategy(symbol)

            except Exception as e:
                print(f"❌ Error checking {symbol}: {e}")

        # short global pause before checking again
        time.sleep(60)










# ✅ Download or load historical market data (append new candles daily)
def download_historical_data(symbol, timeframe, num_bars=100):
    try:
        tf_str = str(timeframe).replace("mt5.TIMEFRAME_", "")
        filename = f"{symbol}_{tf_str}.csv"   # 🔹 Always same file (growing history)

        # Check if cached CSV exists
        if os.path.exists(filename):
            try:
                df = pd.read_csv(filename)
                df['time'] = pd.to_datetime(df['time'])

                # ✅ Find last timestamp in file
                last_time = df['time'].max()

                # ✅ Fetch new bars from MT5 after the last timestamp until now
                if not mt5.symbol_select(symbol, True):
                    raise RuntimeError(f"❌ Failed to select symbol: {symbol}")

                utc_from = last_time.to_pydatetime()
                utc_to = datetime.now()

                new_rates = mt5.copy_rates_range(symbol, timeframe, utc_from, utc_to)
                if new_rates is not None and len(new_rates) > 0:
                    new_df = pd.DataFrame(new_rates)
                    new_df['time'] = pd.to_datetime(new_df['time'], unit='s')

                    # 🔹 Append only new rows (avoid duplicates)
                    combined = pd.concat([df, new_df]).drop_duplicates(subset=['time']).reset_index(drop=True)

                    # Save updated file
                    combined.to_csv(filename, index=False)
                    logger.info(f"✅ Appended {len(new_df)} new candles → {filename}")
                    return combined, filename
                else:
                    logger.info("⚠️ No new candles available.")
                    return df, filename

            except Exception as e:
                logger.error(f"🚨 Failed to read or update cached file {filename}: {e}")
                return None, filename

        # If no cache → download fresh history
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"❌ Failed to select symbol: {symbol}")
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, num_bars)
        if rates is None or len(rates) < 16:
            raise RuntimeError(f"❌ Not enough data to download for {symbol} (got {len(rates) if rates is not None else 0})")

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.to_csv(filename, index=False)
        logger.info(f"✅ New data file created: {filename}")

        return df, filename
    except Exception as e:
        logger.exception(f"🚨 Error in download_historical_data(): {e}")
        return None, None



# ✅ Safely get current price
def get_current_price(symbol):
    try:
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            raise ValueError(f"❌ Failed to get symbol info for {symbol}")
        ask_price = symbol_info.ask
        bid_price = symbol_info.bid
        if ask_price == 0 or bid_price == 0:
            raise ValueError("❌ Invalid bid/ask price retrieved.")
        return (ask_price + bid_price) / 2
    except Exception as e:
        print(f"🚨 Error in get_current_price(): {e}")
        return None


# ✅ Safely fetch market data
def get_market_data(symbol, timeframe=mt5.TIMEFRAME_M1, bars=100):
    try:
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, bars)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"❌ No rates data for {symbol}.")
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        return df[['time', 'open', 'high', 'low', 'close', 'tick_volume']]
    except Exception as e:
        print(f"🚨 Error in get_market_data(): {e}")
        return None

# === LSTM Training ===
def train_lstm_model():
    try:
        logger.debug("Initializing LSTM model architecture.")
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(10, 5)),
            LSTM(50),
            Dense(1, activation='sigmoid')])
        model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
        logger.info("✅ LSTM model compiled successfully.")
        return model
    except Exception as e:
        logger.error(f"❌ Failed to build or compile LSTM model: {e}", exc_info=True)
        return None
lstm_model = train_lstm_model()

# ✅ Load latest .keras model safely
def get_latest_keras_model(directory="."):
    """
    Returns (model, path) for the latest valid .keras model file found in directory,
    or (None, None) if none found or loading fails.
    """
    try:
        keras_files = glob.glob(os.path.join(directory, "*.keras"))
        if not keras_files:
            logger.error("❌ No .keras files found.")
            return None, None
        # Filter only models larger than 1KB to skip corrupt/empty
        keras_files = [f for f in keras_files if os.path.getsize(f) > 1024]
        if not keras_files:
            logger.error("❌ No valid .keras model (all files too small or invalid).")
            return None, None
        latest_model = max(keras_files, key=os.path.getmtime)
        # Try loading it
        try:
            model = tf.keras.models.load_model(latest_model)
            logger.info(f"✅ Model loaded successfully from {latest_model}")
            return model, latest_model
        except Exception as e:
            logger.error(f"🚨 Failed to load model: {latest_model}\n    🔍 Error: {e}")
            return None, latest_model
    except Exception as e:
        logger.error(f"🚨 Unexpected error in get_latest_keras_model(): {e}")
        return None, None




# === Position Sizing & Risk Management ===
def calculate_ai_lot_size(symbol: str, balance: float, sentiment_score: float, volatility: float, sl_pips: float) -> float:
    try:
        logger.debug(f"Calculating lot size for {symbol} | Balance: {balance}, "f"Sentiment: {sentiment_score}, Volatility: {volatility}, SL Pips: {sl_pips}")
        # --- Risk logic based on sentiment ---
        if sentiment_score >= 0.95:
            risk_percent = 0.5   # 1%
        elif sentiment_score >= 0.90:
            risk_percent = 0.1   # 0.5%
        elif sentiment_score >= 0.85:
            risk_percent = 0.05   # 0.2%
        elif sentiment_score >= 0.75:
            risk_percent = 0.03   # 0.1%
        elif sentiment_score >= 0.65:
            risk_percent = 0.01  # 0.07%
        else:
            risk_percent = 0.02   # default 0.5%
        logger.debug(f"Initial risk percent: {risk_percent}%")
        # --- Adjust for volatility ---
        if volatility > 1.5:
            risk_percent *= 0.02
            logger.debug("⚠️ High volatility detected, reducing risk.")
        elif volatility < 0.02:
            risk_percent *= 1.2
            logger.debug("📉 Low volatility detected, increasing risk.")
        # --- Core lot calculation ---
        risk_amount = balance * (risk_percent / 100.0)
        pip_value = 5  # Simplified assumption
        if sl_pips == 0:
            logger.warning("SL pips was zero, defaulting to 20.")
            sl_pips = 10
        lot_size = risk_amount / (sl_pips * pip_value)
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"❌ Failed to select symbol {symbol}")
        info = mt5.symbol_info(symbol)
        if not info:
            raise RuntimeError(f"❌ Could not fetch symbol info for {symbol}")
        min_vol = info.volume_min
        vol_step = info.volume_step
        max_vol = info.volume_max
        # --- Align max lot size with risk_percent and cap at 1.0 lot ---
        adjusted_max_vol = min(max_vol * (risk_percent / 100.0), 0.5)
        # Clamp and round the lot size within min and adjusted max limits
        lot_size = max(min_vol, min(lot_size, adjusted_max_vol))
        lot_size = round(lot_size / vol_step) * vol_step
        logger.info(f"📌 Final lot size: {lot_size:.2f} for {symbol}")
        return round(lot_size, 2)
    except Exception as e:
        logger.error(f"❌ Lot size calculation failed: {e}", exc_info=True)
        return 0.01



# === SL/TP Calculation ===
def calculate_sl_tp(entry_price: float, direction: str, atr: float, sentiment_score: float, symbol: str = ""):
    try:
        logger.debug(f"Calculating SL/TP for entry price: {entry_price}, direction: {direction}, " f"ATR: {atr}, sentiment_score: {sentiment_score}, symbol: {symbol}")
        # Dynamically calculate the minimum distance based on ATR and symbol
        if "JPY" in symbol:  # For JPY pairs
            min_distance = max(0.0005, atr * 2)
        elif "XAU" in symbol:  # For gold (XAUUSD)
            min_distance = max(0.002, atr * 3)
        elif "BTC" in symbol:  # For crypto pairs (BTCUSD)
            min_distance = max(0.0010, atr * 5)
        else:
            min_distance = max(0.0001, atr * 1.5)
        logger.debug(f"Dynamic min_distance for {symbol}: {min_distance}")
        # Adjust risk based on sentiment confidence
        sl_multiplier = np.interp(sentiment_score, [0.5, 1.0], [1.0, 2.0])
        tp_multiplier = np.interp(sentiment_score, [0.5, 1.0], [1.5, 3.0])
        sl_pips = atr * sl_multiplier
        tp_pips = sl_pips * tp_multiplier
        # Detect pip factor per instrument type
        if "JPY" in symbol:
            pip_factor = 0.01
        elif symbol.startswith("XAU") or symbol.startswith("XAG"):
            pip_factor = 0.1
        elif symbol.startswith("BTC") or symbol.startswith("ETH"):
            pip_factor = 1.0
        elif entry_price >= 100:
            pip_factor = 0.01
        else:
            pip_factor = 0.0001
        # Directional SL/TP calculation
        if direction.upper() == "BUY":
            sl = entry_price - (sl_pips * pip_factor)
            tp = entry_price + (tp_pips * pip_factor)
        else:
            sl = entry_price + (sl_pips * pip_factor)
            tp = entry_price - (tp_pips * pip_factor)
        # Ensure SL/TP is at least `min_distance` away from the entry price
        if abs(entry_price - sl) < min_distance:
            sl = entry_price - min_distance if direction.upper() == "BUY" else entry_price + min_distance
        if abs(tp - entry_price) < min_distance:
            tp = entry_price + min_distance * 2 if direction.upper() == "BUY" else entry_price - min_distance * 2
        logger.info(f"📏 SL: {sl:.5f}, TP: {tp:.5f}, SL Pips: {sl_pips:.2f}, Dynamic Min Distance: {min_distance}")
        return round(sl, 5), round(tp, 5), round(sl_pips, 2)
    except Exception as e:
        logger.error(f"❌ SL/TP calculation failed: {e}", exc_info=True)
        return entry_price - 0.0010, entry_price + 0.0020, 10.0




def normalize_sentiment_label(label: str) -> str:
    label = label.upper()
    if label in ["POSITIVE", "BULLISH"]:
        return "BUY"
    elif label in ["NEGATIVE", "BEARISH"]:
        return "SELL"
    else:
        return "HOLD"

def calculate_volatility(df: pd.DataFrame, atr_period: int = 15):
    try:
        if df is None or len(df) < atr_period + 1:
            raise ValueError(f"Not enough data to calculate ATR (needed {atr_period + 1}, got {len(df)})")

        df = df.reset_index(drop=True)
        df['high_low'] = df['high'] - df['low']
        df['high_close'] = np.abs(df['high'] - df['close'].shift())
        df['low_close'] = np.abs(df['low'] - df['close'].shift())
        df['tr'] = df[['high_low', 'high_close', 'low_close']].max(axis=1)
        df = df.dropna()

        atr = df['tr'].rolling(window=atr_period).mean().iloc[-1]
        return atr
    except Exception as e:
        logger.exception(f"💥 Error calculating volatility: {e}")
        return 0.01  # safe fallback instead of raising

def get_supported_filling_mode(symbol):
    try:
        info = mt5.symbol_info(symbol)
        if info is None:
            raise RuntimeError(f"Symbol info not found for {symbol}")
        if info.trade_mode == mt5.SYMBOL_TRADE_MODE_DISABLED:
            raise RuntimeError(f"Trading is disabled for symbol {symbol}")
        if info.filling_mode & mt5.ORDER_FILLING_FOK:
            return mt5.ORDER_FILLING_FOK
        elif info.filling_mode & mt5.ORDER_FILLING_IOC:
            return mt5.ORDER_FILLING_IOC
        elif info.filling_mode & mt5.ORDER_FILLING_RETURN:
            return mt5.ORDER_FILLING_RETURN
        else:
            raise RuntimeError(f"No supported filling mode found for symbol {symbol}")
    except Exception as e:
        logger.exception(f"💥 Error getting supported filling mode for {symbol}: {e}")
        raise

def get_latest_valid_keras_model(model_dir: str = "./models"):
    """
    Scans a directory for .keras files, loads the latest valid Keras model,
    and returns (model, model_path).
    Returns (None, None) if no valid model found.
    """
    if not os.path.isdir(model_dir):
        logger.error(f"Model directory does not exist: {model_dir}")
        return None, None
    model_files = glob.glob(os.path.join(model_dir, "*.keras"))
    if not model_files:
        logger.warning(f"No .keras model files found in {model_dir}")
        return None, None
    # Sort by modification time, newest first
    model_files.sort(key=os.path.getmtime, reverse=True)
    for model_path in model_files:
        try:
            model = tf.keras.models.load_model(model_path)
            logger.info(f"Loaded model successfully from {model_path}")
            return model, model_path
        except Exception as e:
            logger.warning(f"Failed to load model {model_path}: {e}")
            continue
    logger.error(f"No valid Keras model found in {model_dir}")
    return None, None

def trend_ai_sentiment_score(data, ai_prediction, sentiment_score, sentiment_threshold=0.6, weights=None):
    if weights is None:
        weights = {"trend": 0.2, "ai": 0.3, "sentiment": 0.2, "rsi": 0.1, "bollinger": 0.1,  "momentum": 0.05, "volatility": 0.05}
    try:
        # === Trend Scoring ===
        data["SMA_50"] = data["close"].rolling(window=50).mean()
        data["SMA_200"] = data["close"].rolling(window=200).mean()
        trend_score, trend_direction = 0, "NONE"
        if data["SMA_50"].iloc[-1] > data["SMA_200"].iloc[-1]:
            trend_direction, trend_score = "BUY", 1
        elif data["SMA_50"].iloc[-1] < data["SMA_200"].iloc[-1]:
            trend_direction, trend_score = "SELL", 1
        # === RSI Scoring ===
        delta = data["close"].diff()
        gain = delta.clip(lower=0).rolling(window=14).mean()
        loss = -delta.clip(upper=0).rolling(window=14).mean()
        rs = gain / loss
        data["RSI"] = 100 - (100 / (1 + rs))
        rsi_score = 0
        if data["RSI"].iloc[-1] < 30 and trend_direction == "BUY":
            rsi_score = 1
        elif data["RSI"].iloc[-1] > 70 and trend_direction == "SELL":
            rsi_score = 1
        # === Bollinger Band Scoring ===
        sma_20 = data["close"].rolling(window=20).mean()
        std_20 = data["close"].rolling(window=20).std()
        upper_band = sma_20 + (2 * std_20)
        lower_band = sma_20 - (2 * std_20)
        close = data["close"].iloc[-1]
        bb_score = 0
        if close < lower_band.iloc[-1] and trend_direction == "BUY":
            bb_score = 1
        elif close > upper_band.iloc[-1] and trend_direction == "SELL":
            bb_score = 1
        # === Momentum Confirmation ===
        data['ROC'] = data['close'].pct_change(periods=10) * 100
        momentum_score = 1 if (data['ROC'].iloc[-1] > 0 and trend_direction == "BUY") or (data['ROC'].iloc[-1] < 0 and trend_direction == "SELL") else 0
        # === Volatility Score ===
        if abs(sentiment_score - 0.5) < 0.05:
            weights['sentiment'] *= 0.5
        # === Confidence-Scaled Scores ===
        ai_score = 1 if ai_prediction == trend_direction else 0.5
        sentiment_score_norm = sentiment_score if trend_direction == "BUY" else (1 - sentiment_score if trend_direction == "SELL" else 0.5)
        sentiment_match_score = sentiment_score_norm
        # === Final Score Calculation ===
        final_score = (
            trend_score * weights["trend"] +
            ai_score * weights["ai"] +
            sentiment_match_score * weights["sentiment"] +
            rsi_score * weights["rsi"] +
            bb_score * weights["bollinger"] +
            momentum_score * weights["momentum"] +
            volatility_score * weights["volatility"])
        direction = trend_direction if final_score >= 0.55 else "NO_TRADE"
        result = {
            "score": round(final_score, 3),
            "decision": direction,
            "trend": trend_direction,
            "ai_score": round(ai_score, 2),
            "sentiment_score": round(sentiment_score, 2),
            "rsi_score": rsi_score,
            "bollinger_score": bb_score,
            "momentum_score": momentum_score,
            "volatility_score": round(volatility_score, 2)}
        logger.info(f"📊 trend_ai_sentiment_score Result: {result}")
        return result
    except Exception as e:
        logger.exception(f"💥 Error in trend_ai_sentiment_score: {e}")
        return {"score": 0.0,"decision": "NO_TRADE","error": str(e)}

def preprocess_data_for_lstm(df, features):
    try:
        # Use multiple columns instead of just 'close'
        features = ['open', 'high', 'low', 'close', 'tick_volume']
        data = df[features].values
        X = [data[i - 10:i] for i in range(10, len(data))]
        X = np.array(X)
        # Shape: (samples, time_steps=10, features=5)
        return X
    except Exception as e:
        logger.exception(f"💥 Error preprocessing data for LSTM: {e}")
        return np.empty((0, 10, len(features)))

def save_model(model):
    try:
        # 1) Save to ./models
        model_dir = "./models"
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)

        filename = "my_model.keras"
        full_path_models = os.path.join(model_dir, filename)

        # 2) Save also to current working directory (home/project root)
        full_path_home = os.path.join(os.getcwd(), filename)

        # Save both
        model.save(full_path_models, overwrite=True)
        model.save(full_path_home, overwrite=True)

        logger.info(f"✅ Model saved to: {full_path_models} and {full_path_home}")
    except Exception as e:
        logger.exception(f"💥 Error saving model: {e}")

def load_lstm_model(model_dir="./models", filename="my_model.keras"):
    try:
        if not filename.endswith(".keras"):
            filename += ".keras"
        full_path = os.path.join(model_dir, filename)

        if os.path.isfile(full_path) and os.path.getsize(full_path) > 10000:
            logger.info(f"📂 Loading LSTM model from: {full_path}")
            model = tf.keras.models.load_model(full_path)
            logger.info("✅ LSTM Model loaded successfully.")
            return model
        else:
            raise FileNotFoundError(f"Model file not found or invalid size: {full_path}")
    except Exception as e:
        logger.error(f"❌ Model load failed: {e}")
        return None


def load_rl_agent(path):
    try:
        class DummyAgent:
            def predict(self, state):
                return self.np.random.choice([-1, 0, 1])
        logger.info("✅ Dummy AI RL agent loaded.")
        return DummyAgent()
    except Exception as e:
        logger.exception(f"💥 Error loading RL agent: {e}")
        return None

# Dummy model training (for demonstration)
try:
    # Create dummy input data: 100 samples, 10 time steps, 5 features per timestep
    X_train = np.random.rand(100, 10, 5)
    y_train = np.random.randint(0, 2, size=(100, 1))
    # Build a valid LSTM model
    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(50, return_sequences=True, input_shape=(10, 5)),
        tf.keras.layers.LSTM(50),
        tf.keras.layers.Dense(1, activation='sigmoid')])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=5, batch_size=16)
    save_model(model)
    logger.info("✅ Dummy LSTM model trained and saved.")
except Exception as e:
    logger.exception(f"💥 Error during dummy model training: {e}")





# =============================
# GLOBAL MODEL CACHE (Warm Cache)
# =============================
WARM_MODELS = {
    "finbert": None,
    "roberta": None,
    "minilm": None
}

# Hash-safe file reading
def safe_file_hash(path):
    import hashlib, os
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()

# Model loader with retry + checksum
def load_model_with_retry(model_name, max_retries=3, force_download=False):
    import os, shutil

    hf_root = "C:/Users/Administrator/.cache/huggingface"

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Loading model '{model_name}' (attempt {attempt}/{max_retries})...")

            tokenizer = transformers.AutoTokenizer.from_pretrained(
                model_name, force_download=force_download
            )
            model = transformers.AutoModelForSequenceClassification.from_pretrained(
                model_name, force_download=force_download
            )

            # Integrity Checks
            snapshot_paths = []
            for root, dirs, files in os.walk(hf_root):
                if "config.json" in files or "pytorch_model.bin" in files:
                    snapshot_paths.append(os.path.join(root))

            for snapshot in snapshot_paths:
                cfg = os.path.join(snapshot, "config.json")
                weights = os.path.join(snapshot, "pytorch_model.bin")

                cfg_hash = safe_file_hash(cfg)
                weights_hash = safe_file_hash(weights)

                if cfg_hash is None or weights_hash is None:
                    raise ValueError("Missing model files")

                if len(cfg_hash) < 10 or len(weights_hash) < 10:
                    raise ValueError("Corrupted model files detected")

            logger.info(f"Model '{model_name}' loaded successfully.")
            return tokenizer, model

        except Exception as e:
            logger.error(f"Model load failed: {e}")

            if attempt == max_retries:
                logger.error(f"All retries failed for model '{model_name}'. Wiping cache...")
                shutil.rmtree(hf_root, ignore_errors=True)
            else:
                logger.warning("Retrying with forced re-download...")
                force_download = True

    raise RuntimeError(f"Failed to load model '{model_name}' after {max_retries} attempts.")




def adjust_threshold_for_volatility(volatility_index):
    try:
        logger.info(f"Adjusting threshold based on volatility index: {volatility_index}")
        base_threshold = 0.45
        adjusted_threshold = base_threshold - (volatility_index * 0.55)
        final_threshold = max(0.45, adjusted_threshold)
        logger.debug(f"Adjusted threshold: {final_threshold}")
        return final_threshold
    except Exception as e:
        logger.error(f"Error in adjust_threshold_for_volatility: {e}")
        raise

sentiment_analyzer = pipeline("sentiment-analysis")
def predict_sentiment_bert(text):
    try:
        logger.info(f"Predicting sentiment for text: {text}")
        result = sentiment_analyzer(text)
        score = result[0]['score']
        model_label = result[0]['label'].upper()
        logger.debug(f"Sentiment analysis result: {result}")
        # Otherwise, mark sentiment as UNCERTAIN.
        if score > 0.55:
            sentiment_label = "POSITIVE"  #model_label  > POSITIVE
        elif score < 0.45:
            sentiment_label = "NEGATIVE"  #model_label  > NEGATIVE
        else:
            sentiment_label = "UNCERTAIN"
            logger.warning(f"⚠️ Sentiment score {score:.2f} is uncertain range. Marking as UNCERTAIN.")
        logger.info(f"Model Label: {model_label} | Final Sentiment: {sentiment_label} | Score: {score:.2f}")
        return sentiment_label, score
    except Exception as e:
        logger.error(f"Error in predict_sentiment_bert: {e}")
        return "UNCERTAIN", 0.0

def predict_with_lstm(df):
    try:
        if lstm_model is None:
            raise RuntimeError("LSTM model not initialized.")
        features = ['open', 'high', 'low', 'close', 'tick_volume']
        data = df[features].values[-10:]  # last 10 rows
        data = np.expand_dims(data, axis=0)  # shape becomes (1, 10, 5)
        logger.debug(f"Input shape for prediction: {data.shape}")
        prediction = lstm_model.predict(data)
        logger.info(f"📈 LSTM prediction: {prediction[0][0]}")
        return "BUY" if prediction > 0.55 else "SELL"
    except Exception as e:
        logger.error(f"❌ Prediction failed: {e}", exc_info=True)
        return "HOLD"

def lstm_market_prediction(df, api_key, query="tesla"):
    if lstm_model is None:
        logger.error("❌ LSTM model is not initialized.")
        return "HOLD"
    try:
        # 1. Get LSTM prediction
        signal = predict_with_lstm(df)

        # FIX: Handle tuple return from LSTM
        if isinstance(signal, tuple):
            signal = signal[0]

        signal_action = str(signal).upper()

        # 2. Get BERT sentiment
        sentiment_label, _, _ = bert_sentiment_analysis_advanced(
            api_key=api_key,
            symbol=query,
            lstm_signal=signal_action
        )

        sentiment_action = normalize_sentiment_label(sentiment_label)

        logger.info(
            f"LSTM Signal: {signal_action} | "
            f"BERT Sentiment: {sentiment_label} | "
            f"Normalized Sentiment Action: {sentiment_action}"
        )

        # 3. Decision Logic
        if signal_action == sentiment_action:
            return signal_action

        elif sentiment_action == "HOLD":
            logger.warning("Neutral sentiment. Using LSTM signal.")
            return signal_action

        else:
            logger.warning(
                f"Signal mismatch ({signal_action} vs {sentiment_action}). Holding."
            )
            return "HOLD"

    except Exception as e:
        logger.error(f"Error in lstm_market_prediction: {e}")
        return "HOLD"


# Example initialization
load_lstm_model()
def reinforcement_learning_trade_decision():
    try:
        logger.info("Making trade decision using reinforcement learning.")
        state = get_market_data(symbol), get_current_price(symbol)
        logger.debug(f"Market state: {state}")
        agent = load_rl_agent("double_dqn_model.keras ")
        logger.debug("Loaded reinforcement learning agent double_dqn_model.keras successfully loaded.")
        action = agent.predict(state)
        result = "BUY" if action == 1 else "SELL" if action == -1 else "HOLD"
        logger.info(f"Reinforcement learning trade decision: {result}")
        return result
    except Exception as e:
        logger.error(f"Error in reinforcement_learning_trade_decision: {e}")
        raise

def decide_trade_action(news_text, symbol):
    try:
        df = get_market_data(symbol)
        current_price = get_current_price(symbol)
        ai_prediction = lstm_market_prediction(df,  api_key, query).upper()
        sentiment_label, sentiment_score = predict_sentiment_bert(news_text)
        sentiment_action = normalize_sentiment_label(sentiment_label)
        # Skip if sentiment is weak or neutral
        if sentiment_action == "HOLD" or (0.45 < sentiment_score < 0.55):
            logger.warning(f"Skipping trade for {symbol} due to weak or neutral sentiment.")
            return
        # Call the trend-AI-sentiment scoring function
        score, decision = trend_ai_sentiment_score(data,  ai_prediction, sentiment_score, sentiment_threshold, weights)   #(df, ai_prediction, sentiment_score
        logger.info(f"Trend-AI-Sentiment Score: {score}, Final Decision: {decision}")
        if decision in ["BUY", "SELL"]:
            logger.info(f"Executing {decision} trade for {symbol}.")
            execute_trade(symbol, decision, lot_size=None, sl=None, tp=None)
        else:
            logger.info(f"No strong signal for {symbol}, skipping trade.")
    except Exception as e:
        logger.error(f"Prediction failed for {symbol}: {e}")
        raise

def optimize_latency(symbol, order_type, deviation):  #symbol, order_type="BUY", deviation=20
    try:
        price_tick = mt5.symbol_info_tick(symbol)
        if not price_tick:
            logger.error(f"Symbol {symbol} not found or unavailable.")
            return None
        # Get current price
        price = price_tick.ask if order_type.upper() == "BUY" else price_tick.bid
        order_type_const = mt5.ORDER_TYPE_BUY if order_type.upper() == "BUY" else mt5.ORDER_TYPE_SELL
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot,
            "type": order_type_const,
            "price": price,
            "deviation": deviation,
            "magic": 100000,
            "comment": "🔥 Instant Execution",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_RETURN,}
        logger.info(f"🚀 Executing {order_type.upper()} order for {symbol} at {price}")
        result = mt5.order_send(request)
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.info(f"✅ Trade executed! Ticket: {result.order}")
        else:
            logger.error(f"❌ Trade failed. Retcode: {result.retcode}, Comment: {result.comment}")
        return result
    finally:
        mt5.shutdown()
        
def get_dynamic_deviation(symbol):
    if "BTC" in symbol:
        return 300
    if "XAU" in symbol:
        return 100
    return 20

def advanced_risk_management(symbol, order_type, sentiment_score, volatility, atr_period=15, default_sl_pips=50):
    try:
        logger.info(f"🔧 Performing advanced risk management for {symbol} ({order_type.upper()})")

        # --- Account Info ---
        account = mt5.account_info()
        if not account:
            raise RuntimeError("❌ Failed to retrieve account info")
        balance = account.balance
        logger.debug(f"💰 Account balance: {balance}")

        # --- Symbol and Tick Info ---
        symbol_info = mt5.symbol_info(symbol)
        tick_info = mt5.symbol_info_tick(symbol)
        if not symbol_info or not tick_info:
            raise RuntimeError(f"❌ Symbol info unavailable for {symbol}")

        price = tick_info.ask if order_type.upper() == "BUY" else tick_info.bid
        logger.info(f"📌 Current market price: {price:.5f}")

        # --- ATR Calculation ---
        rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 0, 100)
        if rates is None or len(rates) < atr_period:
            logger.warning("⚠️ Not enough H1 bars for ATR. Using default SL pips.")
            atr_value = None
            sl_pips = default_sl_pips
        else:
            df = pd.DataFrame(rates)
            df['high_low'] = df['high'] - df['low']
            df['high_close'] = np.abs(df['high'] - df['close'].shift())
            df['low_close'] = np.abs(df['low'] - df['close'].shift())
            df['tr'] = df[['high_low', 'high_close', 'low_close']].max(axis=1)
            df = df.dropna()
            atr_value = df['tr'].rolling(window=atr_period).mean().iloc[-1] if not df.empty else None
            sl_pips = atr_value * 2.0 if atr_value else default_sl_pips

        logger.debug(f"📊 ATR: {atr_value:.5f}" if atr_value else f"📊 Using default SL Pips: {sl_pips}")

        # --- Lot Size Calculation ---
        lot_size = calculate_ai_lot_size(symbol, balance, sentiment_score, volatility, sl_pips)
        if not lot_size or lot_size <= 0:
            logger.error("❌ Invalid lot size calculated.")
            return None, None, None
        logger.debug(f"📏 Lot size calculated: {lot_size}")

        # --- SL / TP Calculation ---
        sl, tp, sl_pips = calculate_sl_tp(price, order_type, sl_pips, sentiment_score, symbol)

        # --- SL/TP Distance Check ---
        pip_factor = 0.01 if "JPY" in symbol else 0.0001
        min_distance = pip_factor * 5
        if atr_value:
            volatility_factor = atr_value * 10
            min_distance = max(min_distance, volatility_factor)

        if abs(tp - sl) < min_distance:
            logger.warning(f"⚠️ SL/TP distance too tight: {abs(tp - sl):.5f}. Adjusting TP.")
            tp += min_distance if order_type.upper() == "BUY" else -min_distance

        logger.info(f"✅ Final Params - Price: {price:.5f}, SL: {sl:.5f}, TP: {tp:.5f}, Lot: {lot_size}")
        return lot_size, sl, tp

    except Exception as e:
        logger.error(f"❌ Error in advanced_risk_management: {e}", exc_info=True)
        return None, None, None


# auto run this code watchdog



#if __name__ == "__main__":
   # run_bot()




managers = {}

# AI trade engine
def execute_trade(symbol, order_type, sentiment_score, managers,  lot_size=None, sl=None, tp=None):


    try:
        logger.info(f"🚀 Executing trade for {symbol} with order type {order_type}.")
        # ✅ Create manager for this symbol only if it doesn't exist
        if symbol not in managers:
            managers[symbol] = ProDynamicSpreadManagerML(symbol)
            managers[symbol].start()

        manager = managers.get(symbol)
        symbol_info = mt5.symbol_info(symbol)
        if not symbol_info:
            logger.error(f"❌ Failed to get symbol info for {symbol}")
            return None

        # Select symbol to activate it in MT5
        if not mt5.symbol_select(symbol, True):
            logger.error(f"❌ Failed to select symbol {symbol}")
            return None
        tick = mt5.symbol_info_tick(symbol)
        if not tick:
            logger.error(f"❌ Failed to get tick info for {symbol}")
            return None
        digits = symbol_info.digits
        point = symbol_info.point
        stop_level = getattr(symbol_info, "stops_level", None)
        stop_level_points = stop_level * point if stop_level is not None else 10 * point
        price = tick.ask if order_type.upper() == "BUY" else tick.bid
        logger.debug(f"ℹ️ Symbol {symbol} | Stop level points: {stop_level_points} | Digits: {digits}")

        # Fetch rates for volatility calculation
        rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 0, 100)
        if rates is not None and len(rates) > 0:
            df = pd.DataFrame(rates)
            volatility = calculate_volatility(df, atr_period=15)
        else:
            volatility = 0.01  # fallback default if data is missing

        # Spread manager check
        manager = managers.get(symbol)
        if manager:
            action = manager.get_recommended_action()
            if action["status"] == "BLOCK":
                logger.warning(f"⛔ Blocked {symbol}: {action['reason']}")
                return None
            if action["size_multiplier"] != 1.0 and lot_size:
                lot_size *= action["size_multiplier"]


        if lot_size is None or sl is None or tp is None:
            logger.debug("⚙️ Calculating trade parameters using advanced risk management.")
            lot_size, sl, tp = advanced_risk_management(symbol=symbol, order_type=order_type, sentiment_score=sentiment_score, volatility=volatility, atr_period=15, default_sl_pips=50)
        # Adjust SL/TP if they're too close (invalid stops)
        if abs(price - sl) < stop_level_points or abs(tp - price) < stop_level_points:
            logger.warning(f"⚠️ SL/TP too close to price. Adjusting based on minimum stop level.")
            adjustment = stop_level_points + (2 * point)
            if order_type.upper() == "BUY":
                sl = round(price - adjustment, digits)
                tp = round(price + adjustment * 2, digits)
            else:
                sl = round(price + adjustment, digits)
                tp = round(price - adjustment * 2, digits)
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot_size,
            "type": mt5.ORDER_TYPE_BUY if order_type.upper() == "BUY" else mt5.ORDER_TYPE_SELL,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": get_dynamic_deviation(symbol),
            "magic": 123456,
            "comment": "AI Trading Bot",
            "type_filling": get_supported_filling_mode(symbol),}
        logger.debug(f"Adjusted SL: {sl}, TP: {tp} for {order_type}Sending order: {request}")
        for attempt in range(3):

    # ✅ NEW: Refresh the tick on each attempt
            tick = mt5.symbol_info_tick(symbol)
            if not tick:
                logger.error(f"❌ Failed to get fresh tick data on attempt {attempt+1}")
                continue

    # ✅ NEW: Recalculate price based on fresh tick
            price = tick.ask if order_type.upper() == "BUY" else tick.bid

    # ✅ NEW: Normalize price to symbol digits
            price = round(price, digits)

    # ✅ NEW: Update request price before sending
            request["price"] = price

    # ✔️ Now send the updated order request
            result = mt5.order_send(request)

            if result.retcode == mt5.TRADE_RETCODE_DONE:
                logger.info(f"✅ Trade executed after {attempt + 1} attempt(s). Ticket: {result.order}")
                return result

            logger.warning(f"⚠️ Attempt {attempt + 1} failed: retcode={result.retcode}, comment={result.comment}"
    )

    # ⏳ Small delay before next retry (you reduced it to 0.5s)
            time.sleep(0.5)

        logger.error(f"❌ Trade failed after 3 attempts for {symbol}. Last retcode={result.retcode}")
        return None

    except Exception as e:
        logger.error(f"💥 Error in execute_trade: {e}", exc_info=True)
        return None

from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.layers import Layer, Input
import tensorflow as tf

# ================= Custom Layer =================
@tf.keras.utils.register_keras_serializable(package="Custom")
class DuelingQLayer(Layer):
    def call(self, inputs):
        value, advantage = inputs
        advantage_mean = tf.reduce_mean(advantage, axis=1, keepdims=True)
        return value + (advantage - advantage_mean)

    def compute_output_shape(self, input_shape):
        return input_shape[0], input_shape[1]

# ================= Q-Model =================
def create_q_model(input_shape, action_space):
    model = models.Sequential([
        layers.Dense(64, input_shape=input_shape, activation='relu'),
        layers.Dense(64, activation='relu'),
        layers.Dense(action_space, activation='linear')
    ])
    model.compile(optimizer=optimizers.Adam(learning_rate=0.001), loss='mse')
    return model

# ================= Dueling Q-Model =================
def create_dueling_q_model(input_shape, action_space):
    inputs = Input(shape=input_shape)
    x = layers.Dense(64, activation="relu")(inputs)
    x = layers.Dense(64, activation="relu")(x)

    value = layers.Dense(1, activation="linear")(x)
    advantage = layers.Dense(action_space, activation="linear")(x)

    q_values = DuelingQLayer()([value, advantage])

    model = models.Model(inputs=inputs, outputs=q_values)
    model.compile(optimizer=optimizers.Adam(learning_rate=1e-3), loss="mse")
    return model









# ========== DoubleDQNAgent ==========
class DoubleDQNAgent:
    def __init__(self, state_size, action_size, lstm_path=None,  model_path="double_dqn_model.keras", dueling=True, gamma=0.95, epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995, batch_size=32, memory_size=10000, target_update_freq=1000):
        logger.debug("Initializing DoubleDQNAgent...")
        # --- Always set these defaults ---
        self.model = None
        self.target_model = None
        self.lstm_model = None
        self.optimizer = None
        self.loss_function = None
        self.lstm_path=None
        self.lstm_output_size = 0  # Safe default
        self.state_size = state_size  # fallback
        # --- Other key attributes ---
        self.raw_state_size = state_size
        self.action_size = action_size
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.model_path = model_path
        #self.filename=filename
        self.dueling = dueling
        self.memory = deque(maxlen=memory_size)
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.train_step = 0
        self.lstm_state_buffer = []
        self.lstm_timesteps = 10  # match what your LSTM expects



        #self.model.save(path)   # tf.keras save
        #self.model = tf.keras.models.load_model( path,custom_objects={"DuelingQLayer": DuelingQLayer},compile=False)
        



        self.model_io_lock = threading.Lock()

        self.model_root = Path("models1")
        self.active_dir = self.model_root / "active"
        self.ckpt_dir = self.model_root / "checkpoints"

        self.active_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.max_checkpoints = 5


       # --- OPTIONAL LSTM LOADING ---
        try:
            if lstm_path and os.path.exists(lstm_path):
                self.lstm_model = load_model(lstm_path)
                lstm_out = self.lstm_model.output_shape[-1]
                self.state_size = self.raw_state_size + lstm_out
                logger.info("✅ LSTM Model loaded successfully.")
            else:
                logger.info("ℹ️ No LSTM model used.")

            # --- BUILD Q NETWORKS ---
            if self.dueling:
                self.model = create_dueling_q_model((self.state_size,), self.action_size)
                self.target_model = create_dueling_q_model((self.state_size,), self.action_size)
            else:
                self.model = create_q_model((self.state_size,), self.action_size)
                self.target_model = create_q_model((self.state_size,), self.action_size)

            # --- COMPILE MODELS ---
            self.optimizer = tf.keras.optimizers.Adam()
            self.loss_function = tf.keras.losses.MeanSquaredError()
            self.model.compile(optimizer=self.optimizer, loss=self.loss_function)
            self.target_model.compile(optimizer=self.optimizer, loss=self.loss_function)

            self.update_target_model()
            logger.info("✅ DoubleDQNAgent initialized successfully.")

        except Exception as e:
            logger.error(f"🚨 [Init Error] {e}", exc_info=True)

    def _get_combined_state(self, raw_state):
        logger.debug("Combining raw state with LSTM features.")
        try:
            if self.lstm_model is None:
                return raw_state.flatten()  # fallback

            if raw_state.shape[-1] == 1:
                padded = np.concatenate([raw_state, np.zeros((raw_state.shape[0], 4))], axis=1)
            else:
                padded = raw_state

            lstm_input = padded.reshape(1, padded.shape[0], padded.shape[1])
            lstm_pred = self.lstm_model.predict(lstm_input, verbose=0)[0]

            raw_state_flat = raw_state.flatten() if len(raw_state.shape) > 1 else raw_state
            combined = np.concatenate([raw_state_flat, lstm_pred])
            return combined
        except Exception as e:
            logger.error(f"[Combine State Error] {e}", exc_info=True)
            return raw_state.flatten()

    def update_target_model(self):
        logger.debug("Updating target model weights...")
        try:
            self.target_model.set_weights(self.model.get_weights())
            logger.info("Target model updated.")
        except Exception as e:
            logger.error(f"[Update Target Model Error] {e}", exc_info=True)
    def remember(self, raw_state, action, reward, next_raw_state, done):
        logger.debug("Storing experience in memory.")
        try:
            state = self._get_combined_state(raw_state)
            next_state = self._get_combined_state(next_raw_state)
            self.memory.append((state, action, reward, next_state, done))
            logger.debug("Experience successfully stored.")
        except Exception as e:
            logger.error(f"[Remember Error] {e}", exc_info=True)
    def act(self, raw_state, training=True):
        logger.debug("🔁 Selecting action using epsilon-greedy policy...")
        try:
            if self.model is None:
                logger.warning("⚠️ Model not initialized — taking random action.")
                return random.randrange(self.action_size)
            # Use random action if in training mode and under epsilon threshold
            if training and np.random.rand() <= self.epsilon:
                action = random.randrange(self.action_size)
                logger.debug(f"🎲 [Training] Random action selected: {action}")
                return action
            # Use model to predict best action
            state = self._get_combined_state(raw_state)
            state = np.reshape(state, [1, self.state_size])
            act_values = self.model.predict(state, verbose=0)
            action = np.argmax(act_values[0])
            logger.debug(f"🤖 Predicted action: {action} — Q-values: {act_values[0]}")
            return action
        except Exception as e:
            logger.error(f"🚨 [Act Error] {e}", exc_info=True)
            fallback = random.randrange(self.action_size)
            logger.debug(f"🛑 Fallback random action: {fallback}")
            return fallback
    def replay(self):
        logger.debug("Starting replay for experience replay and learning.")
        # ✅ Safe early exit if models are not initialized
        if self.model is None or self.target_model is None:
            logger.warning("Models not initialized. Skipping replay.")
            return
        # ✅ Early exit if not enough memory
        if len(self.memory) < self.batch_size:
            logger.debug("Not enough memory to replay.")
            return
        try:
            # ✅ Sample minibatch
            minibatch = random.sample(self.memory, self.batch_size)
            batch = np.array(minibatch, dtype=object)
            states = np.stack(batch[:, 0])
            actions = batch[:, 1].astype(np.int32)
            rewards = batch[:, 2].astype(np.float32)
            next_states = np.stack(batch[:, 3])
            dones = batch[:, 4].astype(np.bool_)
            # ✅ Predict Q-values for current and next states
            q_values = self.model.predict(states, verbose=0)
            q_values_next_main = self.model.predict(next_states, verbose=0)
            q_values_next_target = self.target_model.predict(next_states, verbose=0)
            # ✅ Calculate target Q-values using Double DQN
            targets = q_values.copy()
            not_done = ~dones
            best_actions = np.argmax(q_values_next_main, axis=1)
            targets[not_done, actions[not_done]] = (rewards[not_done] + self.gamma * q_values_next_target[not_done, best_actions[not_done]])
            targets[dones, actions[dones]] = rewards[dones]
            # ✅ Training step with gradient tape
            with tf.GradientTape() as tape:
                predictions = self.model(states, training=True)
                loss = self.loss_function(targets, predictions)
            gradients = tape.gradient(loss, self.model.trainable_variables)
            clipped_gradients = [tf.clip_by_norm(g, 1.0) for g in gradients]
            self.optimizer.apply_gradients(zip(clipped_gradients, self.model.trainable_variables))
            # ✅ Epsilon decay
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
            # ✅ Target network update
            self.train_step += 1
            if self.train_step % self.target_update_freq == 0:
                self.update_target_model()
            # ✅ Log every 100 steps
            if self.train_step % 1 == 0:
                logger.info(f"Training step {self.train_step}: loss={loss.numpy():.4f}, epsilon={self.epsilon:.4f}")
        except Exception as e:
            logger.error(f"[Replay Error] {e}", exc_info=True)
 
    # ====== Inside DoubleDQNAgent class ======

   



    def save_agent_model(self):
        logger.debug("Saving RL agent state (Windows-safe)...")

        with self.model_io_lock:
            try:
                self.active_dir.mkdir(parents=True, exist_ok=True)

                # Save models directly (NO temp files on Windows)
                self.model.save(
                    self.active_dir / "agent.keras",
                    overwrite=True
                )

                self.target_model.save(
                    self.active_dir / "agent_target.keras",
                    overwrite=True
                )

                state = {
                    "epsilon": float(self.epsilon),
                    "episode": int(getattr(self, "episode_counter", 0)),
                    "total_steps": int(getattr(self, "total_steps", 0)),
                }

                with open(self.active_dir / "agent_state.json", "w", encoding="utf-8") as f:
                    json.dump(state, f)

                logger.info("RL agent saved successfully.")

            except Exception:
                logger.critical("SAVE FAILED", exc_info=True)


    def load_agent_model(self):
        logger.debug("Loading RL agent state (Windows-safe)...")

        with self.model_io_lock:
            try:
                agent_path = self.active_dir / "agent.keras"
                target_path = self.active_dir / "agent_target.keras"
                state_path = self.active_dir / "agent_state.json"

                # ---- Validate files exist ----
                if not agent_path.exists():
                    raise FileNotFoundError("agent.keras missing")
                if not target_path.exists():
                    raise FileNotFoundError("agent_target.keras missing")
                if not state_path.exists():
                    raise FileNotFoundError("agent_state.json missing")

                # ---- Load models ----
                self.model = tf.keras.models.load_model(
                    agent_path,
                    compile=False
                )

                self.target_model = tf.keras.models.load_model(
                    target_path,
                    compile=False
                )

                # ---- Load agent state ----
                with open(state_path, "r", encoding="utf-8") as f:
                    state = json.load(f)

                self.epsilon = float(state.get("epsilon", self.epsilon))
                self.episode_counter = int(state.get("episode", 0))
                self.total_steps = int(state.get("total_steps", 0))

                logger.info(
                    f"RL agent loaded | "
                    f"episode={self.episode_counter} | "
                    f"epsilon={self.epsilon:.6f}"
                )

            except Exception as e:
                logger.critical(
                    f"Load failed: {e}. Rebuilding fresh models.",
                    exc_info=True
                )

                # ---- HARD RESET (safe fallback) ----
                self.model = create_dueling_q_model(
                    (self.state_size,), self.action_size
                )
                self.target_model = create_dueling_q_model(
                    (self.state_size,), self.action_size
                )
                self.target_model.set_weights(self.model.get_weights())






#agent = DoubleDQNAgent(state_size=10, action_size=3, lstm_path=None)
#agent = DoubleDQNAgent(state_size=10, action_size=3, model_path="double_dqn_model.keras")


            
# ========== AdvancedActorCriticAgent ==========
class AdvancedActorCriticAgent:
    def __init__(self, state_size, action_size, window_size=10, lr=0.001, gamma=0.99, lam=0.95, entropy_coef=0.01):
        logger.debug("Initializing AdvancedActorCriticAgent...")
        try:
            self.state_size = state_size
            self.window_size = window_size
            self.action_size = action_size
            self.gamma = gamma
            self.lr=lr
            self.lam = lam
            self.entropy_coef = entropy_coef
            self.actor = self._build_actor()
            self.critic = self._build_critic()
            self.actor_optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
            self.critic_optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
            logger.info("AdvancedActorCriticAgent initialized successfully.")
        except Exception as e:
            logger.error(f"[Init Error] {e}", exc_info=True)
    def _build_actor(self):
        logger.debug("Building actor model...")
        try:
            inputs = layers.Input(shape=(self.window_size, self.state_size))
            x = layers.LSTM(64, return_sequences=True)(inputs)
            x = layers.LSTM(64)(x)
            outputs = layers.Dense(self.action_size, activation='softmax')(x)
            model = tf.keras.Model(inputs=inputs, outputs=outputs)
            logger.info("Actor model built successfully.")
            return model
        except Exception as e:
            logger.error(f"[Build Actor Error] {e}", exc_info=True)
            return None
    def _build_critic(self):
        logger.debug("Building critic model...")
        try:
            inputs = layers.Input(shape=(self.window_size, self.state_size))
            x = layers.LSTM(64, return_sequences=True)(inputs)
            x = layers.LSTM(64)(x)
            outputs = layers.Dense(1, activation='linear')(x)
            model = tf.keras.Model(inputs=inputs, outputs=outputs)
            logger.info("Critic model built successfully.")
            return model
        except Exception as e:
            logger.error(f"[Build Critic Error] {e}", exc_info=True)
            return None
    def act(self, state):
        logger.debug("Selecting action based on actor probabilities.")
        try:
            state = np.expand_dims(state, axis=0)  # add batch dimension
            probs = self.actor.predict(state, verbose=0)[0]
            action = np.random.choice(self.action_size, p=probs)
            logger.debug(f"Action selected: {action}")
            return action
        except Exception as e:
            logger.error(f"[Act Error] {e}", exc_info=True)
            return None
    def compute_gae(self,  values, next_values, dones):
        logger.debug("Computing Generalized Advantage Estimation (GAE).")
        try:
            deltas = rewards + self.gamma * next_values * (1 - dones) - values
            gae = 0
            advantages = []
            for delta, done in zip(deltas dones[::-1]):
                gae = delta + self.gamma * self.lam * gae * (1 - done)
                advantages.insert(0, gae)
            logger.debug("GAE computation complete.")
            return np.array(advantages)
        except Exception as e:
            logger.error(f"[Compute GAE Error] {e}", exc_info=True)
            return np.zeros_like(rewards)
    def train(self, states, actions, rewards, next_states, dones):
        logger.debug("Starting training step.")
        try:
            states = np.array(states)
            next_states = np.array(next_states)
            actions = np.array(actions)
            rewards = np.array(rewards)
            dones = np.array(dones).astype(np.float32)
            
            next_values = self.critic.predict(next_states).flatten()
            advantages = self.compute_gae(rewards, values, next_values, dones)
            targets = advantages + values
            actions_onehot = tf.one_hot(actions, self.action_size, dtype=tf.float32)
            # Critic update
            with tf.GradientTape() as tape_critic:
                values_pred = self.critic(states, training=True)
                critic_loss = tf.reduce_mean(tf.square(targets - tf.squeeze(values_pred)))
            critic_grads = tape_critic.gradient(critic_loss, self.critic.trainable_variables)
            self.critic_optimizer.apply_gradients(zip(critic_grads, self.critic.trainable_variables))
            # Actor update
            with tf.GradientTape() as tape_actor:
                probs = self.actor(states, training=True)
                action_probs = tf.reduce_sum(probs * actions_onehot, axis=1)
                entropy = -tf.reduce_sum(probs * tf.math.log(probs + 1e-10), axis=1)
                actor_loss = -tf.reduce_mean(tf.math.log(action_probs + 1e-10) * advantages + self.entropy_coef * entropy)
            actor_grads = tape_actor.gradient(actor_loss, self.actor.trainable_variables)
            self.actor_optimizer.apply_gradients(zip(actor_grads, self.actor.trainable_variables))
            logger.info(f"Training complete: actor_loss={actor_loss.numpy():.4f}, critic_loss={critic_loss.numpy():.4f}")
            return actor_loss.numpy(), critic_loss.numpy()
        except Exception as e:
            logger.error(f"[Train Error] {e}", exc_info=True)
            return None, None

# ========== LiveTradingEnv ==========
class LiveTradingEnv:
    def __init__(self, symbol, get_market_data, get_current_price, window_size=10, initial_balance=None):
        logger.debug("Initializing LiveTradingEnv...")
        if initial_balance is None:
            raise ValueError("initial_balance is required")
        self.symbol = symbol
        self.get_market_data = get_market_data
        self.get_current_price = get_current_price
        self.window_size = window_size
        self.initial_balance = initial_balance
        self.balance = initial_balance
        try:
            self.reset()
            logger.info(f"LiveTradingEnv initialized for {self.symbol} with initial balance {self.initial_balance}.")
            # ✅ Fix added here
            sample_state = self._get_state()
            if sample_state is not None:
                self.state_size = sample_state.shape[0]
            else:
                self.state_size = self.window_size  # fallback
            self.action_size = 3  # short, hold, long
        except Exception as e:
            logger.error(f"[Init Error] {e}", exc_info=True)
    def reset(self):
        logger.debug("Resetting environment state...")
        try:
            self.balance = self.initial_balance
            self.position = 0  # 1 = long, -1 = short, 0 = flat
            self.entry_price = 0
            self.total_profit = 0
            self.done = False
            self.market_data = self.get_market_data(self.symbol)
            self.current_step = self.window_size
            self.trade_count = 0
            self.prev_balance = self.balance
            self.max_drawdown = 0
            logger.info("Environment state reset.")
            return self._get_state()
        except Exception as e:
            logger.error(f"[Reset Error] {e}", exc_info=True)
            return None
    def _get_state(self):
        try:
            close_prices = self.market_data['close'].values
            window = close_prices[self.current_step - self.window_size: self.current_step]

            #window = close_prices[self.current_step - self.window_size]   #: self.current_step
            norm_window = (window - np.mean(window)) / (np.std(window) + 1e-6)
            logger.debug(f"Returning normalized state window at step {self.current_step}.")
            return norm_window.reshape(-1, 1)
        except Exception as e:
            logger.error(f"[Get State Error] {e}", exc_info=True)
            return None
    def calculate_reward(self, position, entry_price, current_price, action):
        try:
            pnl = 0
            if position == 1:
                pnl = current_price - entry_price
            elif position == -1:
                pnl = entry_price - current_price
            reward = pnl - 0.001 * self.trade_count
            current_drawdown = (self.initial_balance - self.balance) / self.initial_balance
            if current_drawdown > self.max_drawdown:
                self.max_drawdown = current_drawdown
            if self.max_drawdown > 0.1:
                reward -= 0.5 * self.max_drawdown * self.initial_balance
            reward += (self.balance - self.prev_balance) * 0.01
            logger.debug(f"Calculated reward: {reward:.4f} (pnl: {pnl:.4f}, max_drawdown: {self.max_drawdown:.4f})")
            return reward
        except Exception as e:
            logger.error(f"[Calculate Reward Error] {e}", exc_info=True)
            return 0
    def step(self, action):
        logger.debug(f"Executing step with action: {action}")
        try:
            current_price = self.get_current_price(self.symbol)
            logger.debug(f"Current price for {self.symbol}: {current_price}")
            # Update trade count if changing position
            if (action == 2 and self.position != 1) or (action == 0 and self.position != -1):
                self.trade_count += 1
                logger.debug(f"Trade count incremented to {self.trade_count}.")
            reward = self.calculate_reward(self.position, self.entry_price, current_price, action)
            if action == 2:  # long
                if self.position != 1:
                    self.position = 1
                    self.entry_price = current_price
                    logger.debug("Entered long position.")
            elif action == 0:  # short
                if self.position != -1:
                    self.position = -1
                    self.entry_price = current_price
                    logger.debug("Entered short position.")
            else:
                logger.debug("Holding position.")
            self.balance += reward
            self.prev_balance = self.balance
            logger.debug(f"Updated balance: {self.balance:.2f}")
            self.current_step += 1
            if self.current_step >= len(self.market_data):
                
                logger.info("End of market data reached; environment marked done.")
            state = self._get_state()
            return state, reward, self.done, {}
        except Exception as e:
            logger.error(f"[Step Error] {e}", exc_info=True)
            return None, 0, True, {}

#  supervised features helper
def get_state_with_supervised_features(raw_features, symbol, predict_sentiment_bert, predict_price_direction):
    logger.debug(f"Generating state with supervised features for symbol: {symbol}")
    try:
        sentiment_score = predict_sentiment_bert(symbol)
        price_direction = predict_price_direction(symbol)
        extended_state = np.concatenate([raw_features.flatten(), [sentiment_score, price_direction]])
        logger.debug(f"Supervised features - Sentiment: {sentiment_score}, Direction: {price_direction}")
        return extended_state.reshape(-1, 1)
    except Exception as e:
        logger.error(f"[Supervised Features Error] {e}", exc_info=True)
        return None

def get_real_data_from_mt5(symbol, window_size=20, bars=100):
    """
    Fetch market data from MT5 and prepare training data for A2C agent.
    Returns: states, actions, rewards, next_states, dones
    """

    # Fetch data
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, bars)
    if rates is None or len(rates) < window_size + 1:
        raise RuntimeError("❌ Not enough market data to build states.")

    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df = df[['open', 'high', 'low', 'close', 'tick_volume']]

    # Normalize prices (optional but helps learning)
    df = (df - df.mean()) / df.std()

    states, next_states, rewards, actions, dones = [], [], [], [], []

    for i in range(len(df) - window_size - 1):
        state = df.iloc[i:i+window_size].values
        next_state = df.iloc[i+1:i+1+window_size].values

        # Action simulation (random for now)
        action = np.random.choice([0, 1, 2])  # 0 = hold, 1 = buy, 2 = sell

        # Reward: price difference (simple reward)
        price_now = df.iloc[i+window_size-1]['close']
        price_next = df.iloc[i+window_size]['close']

        if action == 1:  # buy
            reward = price_next - price_now
        elif action == 2:  # sell
            reward = price_now - price_next
        else:  # hold
            reward = 0

        done = 0  # Not done, unless you're simulating episodes

        # Store data
        states.append(state)
        next_states.append(next_state)
        actions.append(action)
        rewards.append(reward)
        dones.append(done)

    return (
        np.array(states),
        np.array(actions),
        np.array(rewards),
        np.array(next_states),
        np.array(dones)
    )
def train(states, actions, rewards, next_states, dones):
    # Set model config — adjust as needed
    state_size = states.shape[2]
    window_size = states.shape[1]
    action_size = len(set(actions))  # or set manually if known (e.g., 3)

    # Initialize the agent
    agent = AdvancedActorCriticAgent(
        state_size=state_size,
        action_size=action_size,
        window_size=window_size,
        lr=0.001,
        gamma=0.99,
        lam=0.95,
        entropy_coef=0.01
    )

    # Train with your real data
    actor_loss, critic_loss = agent.train(states, actions, rewards, next_states, dones)
    logger.debug(f"✅ Training complete — Actor Loss: {actor_loss:.4f}, Critic Loss: {critic_loss:.4f}")

def inference(initial_balance, symbol):
    logger.info("🤖 Starting Inference Mode")
    try:
        env = LiveTradingEnv(
            symbol=symbol,
            get_market_data=get_market_data,
            get_current_price=get_current_price,
            window_size=10,
            initial_balance=initial_balance)

        agent = DoubleDQNAgent(state_size=env.state_size, action_size=env.action_size)
        agent.model_path = "double_dqn_model.keras"
        agent.load_agent_model()

        state = env.reset()
        done = False
        total_reward = 0
        max_steps = 1  # safety guard
        step_count = 0

        while not done and step_count < max_steps:
            action = agent.act(state, training=False)
            next_state, reward, done, _ = env.step(action)
            state = next_state
            total_reward += reward
            step_count += 1
            logger.debug(f"Step: {step_count}, Action: {action}, Reward: {reward:.4f}, Done: {done}")

        logger.info(f"🎯 Inference completed. Total Reward: {total_reward:.4f}")
    except Exception as e:
        logger.error(f"❌ Inference failed: {e}")
        logger.debug(traceback.format_exc())


# Initialize variables early
df = None
model = None
model_path = None
timeframes = [mt5.TIMEFRAME_M5]

agent = DoubleDQNAgent(
    state_size=10,
    action_size=3,
    model_path="double_dqn_model.keras"
)





import time

try:
    # Perform a single agent step if needed
    # reward = agent.step(df)
    pass  # skip step for now

    # Save agent state once
    try:
        agent.save_agent_model()
        logger.info("Agent state saved.")
    except Exception as save_error:
        logger.error(f"Agent save failed: {save_error}", exc_info=True)

except KeyboardInterrupt:
    logger.info("Shutdown requested by user.")

except Exception as e:
    logger.error(f"Top-level runtime error: {e}", exc_info=True)


# ---- Load agent once ----
agent.load_agent_model()

#def main():
symbol_map = get_dynamic_symbol_map(assets)

def run_trading_loop():
    try:
        while True:
            for symbol in symbol_map.values():  # 🔥 Keep `symbol` as-is
                for timeframe in timeframes:
                    if not symbol:
                        logger.warning(f"❌ Skipping invalid symbol.")
                        continue


                    logger.info(f"📈 Checking {symbol} at {datetime.now().strftime('%H:%M:%S')}")


                    if not is_market_open(symbol):


                        next_open = get_next_market_open(symbol)
                        if next_open:


                            server_time = datetime.fromtimestamp(get_server_time(), tz=timezone.utc)
                            wait_seconds = (next_open - server_time).total_seconds()

                            logger.info(
                                f"🚫 Market closed for {symbol}. Next open: {next_open.strftime('%Y-%m-%d %H:%M:%S')} UTC")
                            if wait_seconds > 0:
                                logger.info(f"⏳ Waiting {int(wait_seconds)} seconds for {symbol}...")
                                time.sleep(wait_seconds)
                                pass
                            else:
                                 #If wait_seconds negative or zero (time passed), wait a short time before retry
                                 time.sleep(3)
                        else:
                            logger.warning(f"⚠️ Could not determine next open for {symbol} — retrying in 5 minutes.")
                            time.sleep(3)
                    else:
                         #Market open — run your trading logic here
                         logger.info(f"✅ Market open for {symbol} — running trading strategy...")
                         #your_strategy_function(symbol)
                         time.sleep(5)  # Check every 3 seconds or adjust as needed


                    symbol_info = mt5.symbol_info(symbol)
                    if symbol_info is None:
                        logger.warning(f"❌ Symbol {symbol} not found in MT5.")
                        continue

                    # Try to enable visibility if it's not visible
                    if not symbol_info.visible:
                        if not mt5.symbol_select(symbol, True):
                            logger.warning(f"❌ Failed to make {symbol} visible.")
                            continue
                    # Check if tradable
                    if symbol_info.trade_mode != mt5.SYMBOL_TRADE_MODE_FULL:
                        logger.warning(f"❌ {symbol} is not tradable (mode: {symbol_info.trade_mode}).")
                        continue
                    # Step 3: Initialize MT5 connection if needed
                    if not mt5.initialize():
                        logger.critical("❌ Failed to initialize MetaTrader 5 terminal.")
                        raise RuntimeError("MT5 not initialized — ensure terminal is running and credentials are valid.")
                    # Step 4: Get and validate account info
                    account_info = mt5.account_info()
                    if account_info is None:
                        logger.critical("❌ Could not retrieve account info from MT5. Aborting.")
                        raise RuntimeError("MT5 account_info() failed — trading cannot proceed.")
                    if account_info.login == 0 or account_info.balance <= 0:
                        logger.critical(f"❌ Invalid account details — login: {account_info.login}, balance: {account_info.balance}")
                        raise RuntimeError("MT5 returned invalid account — check account status.")
                    # Step 5: Ensure margin is sufficient
                    if account_info.margin_free < symbol_info.margin_initial:
                        logger.warning(f"⚠️ Skipping {symbol}: Insufficient free margin.")
                        continue
                    # Step 6: Dynamically assign initial balance
                    initial_balance = account_info.balance
                    broker_server = account_info.server or "Unknown"
                    account_type = "Demo" if "demo" in broker_server.lower() else "Live"
                    logger.info(f"✅ Connected to {account_type} account on server: {broker_server}")
                    logger.info(f"💵 Using dynamic initial balance: {initial_balance:.2f}")
                    # Step 7: Load latest historical rates
                    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, 100)
                    if rates is None or len(rates) < 5:
                        logger.warning(f"⚠️ Not enough historical bars for {symbol}. Got {len(rates) if rates else 0} bars.")
                        continue
                    # Step 8: Load latest model
                    try:
                        model, model_path = get_latest_valid_keras_model()
                        if model:
                            logger.info(f"✅ Using model from: {model_path}")
                        else:
                            logger.warning("⚠️ No valid model returned. Attempting fallback...")
                            fallback_path = "my_model.keras"
                            if os.path.isfile(fallback_path) and os.path.getsize(fallback_path) > 10000:
                                model = tf.keras.models.load_model(fallback_path)
                                logger.info(f"✅ Loaded fallback model from {fallback_path}")
                            else:
                                logger.error("❌ No valid model found. Skipping this symbol.")
                                time.sleep(60)
                                continue
                    except Exception as e:
                        logger.exception(f"🚨 Error loading model for {symbol}: {e}")
                        time.sleep(60)
                        continue





                    logger.info("Starting AI trading environment...")
                    #ai live trading
                    try:
                        state_size = 10
                        action_size = 3
                        logger.info(f"Initializing AI environment for {symbol}...")
                        env = LiveTradingEnv(symbol, get_market_data, get_current_price, window_size=state_size, initial_balance=account_info.balance)
                        # Choose agent type
                        agent = DoubleDQNAgent(state_size, action_size)
                        # Or agent = DQNAgent(state_size, action_size, dueling=True)
                        # Or agent = ActorCriticAgent(state_size, action_size)
                        logger.info(f"Agent initialized: {agent.__class__.__name__}")
                        episodes = 1
                        logger.info(f"Starting AI training for {episodes} episodes...")
                        for e in range(episodes):
                            logger.debug(f"Episode {e + 1} starting...")
                            state = env.reset()
                            done = False
                            total_reward = 0
                            step_count = 0
                            while not done:
                                action = agent.act(state)
                                logger.debug(f"Step {step_count}: action={action}")
                                next_state, reward, done, _ = env.step(action)
                                logger.debug(f"Step {step_count}: reward={reward}, done={done}")
                                # Step 9: Trigger training or inference
                                logger.info(f"🚀 Script running in {MODE.upper()} mode.")

                                # After simulating trades or running on live tick data:
                                states, actions, rewards, next_states, dones = get_real_data_from_mt5(symbol)
                                if MODE == "train":
                                    train(states, actions, rewards, next_states, dones)

                                elif MODE == "inference":
                                    inference(initial_balance, symbol)
                                else:
                                    logger.error(f"❌ Invalid MODE: {MODE}. Must be 'train' or 'inference'.")
                                    # raise ValueError("Invalid MODE.")
                                if hasattr(agent, 'remember'):
                                    agent.remember(state, action, reward, next_state, done)
                                    logger.debug("Agent memory updated.")
                                if hasattr(agent, 'replay'):
                                    agent.replay()
                                    logger.debug("Agent AI replayed experience.")
                                elif hasattr(agent, 'train'):
                                    agent.train(state, action, reward, next_state, done)
                                    logger.debug("Agent trained on step data.")
                                state = next_state
                                total_reward += reward
                                step_count += 1
                            logger.info(
                                f"Episode {e + 1}/{episodes} completed. Total Reward: {total_reward:.4f}, Epsilon: {getattr(agent, 'epsilon', 'N/A')}")
                        if hasattr(agent, 'save_model'):
                            agent.save_model()
                            logger.info("Agent model saved successfully.")
                        logger.info("AI Trading environment run completed.")
                    except Exception as e:
                        logger.error(f"An error occurred in main execution: {e}", exc_info=True)

                    




                    # Step 5: Prepare DataFrame
                    try:
                        df = pd.DataFrame(rates)
                        df['returns'] = df['close'].pct_change().fillna(0)
                        logger.info(f"🔍 Created DataFrame from live rates for {symbol}")
                        # Optionally replace with historical data
                        downloaded_df, filename = download_historical_data(symbol, timeframe)
                        if downloaded_df is not None:
                            df = downloaded_df
                            logger.info(f"📊 Using downloaded historical data: {filename}")
                    except Exception as e:
                        logger.exception(f"❌ Failed to prepare market data: {e}")
                        df = None
                    if df is None:
                        logger.error("❌ DataFrame is None, skipping iteration.")
                        time.sleep(6)
                        continue
                    # Step 6: Volatility + Market Signal
                    try:
                        atr = calculate_volatility(df)
                        signal = lstm_market_prediction(df, api_key)
                        logger.info(f"✅ ATR: {atr:.4f}, Signal: {signal}")
                    except Exception as e:
                        logger.exception(f"❌ Error in volatility calculation or prediction: {e}")
                        time.sleep(50)
                        continue
                    # Step 7: Sentiment Confirmation
                    try:
                        sentiment_text = f"{symbol} latest news sentiment"
                        sentiment_class, sentiment_score = predict_sentiment_bert(sentiment_text)
                        logger.info(f"Sentiment: {sentiment_class} ({sentiment_score:.2f})")
                        if sentiment_score >= 0.55:
                            numeric_sentiment = 1
                        elif sentiment_score <= 0.45:
                            numeric_sentiment = 0
                        else:
                            logger.warning("⚠️ Sentiment too neutral; skipping trade.")
                            time.sleep(2)
                            continue
                        if (signal.upper() == "BUY" and numeric_sentiment == 1) or (signal.upper() == "SELL" and numeric_sentiment == 0):
                            order_type = signal.upper()
                            logger.info(f"✅ Confirmed {order_type} signal with sentiment.")
                        else:
                            logger.warning("⚠️ Signal and sentiment mismatch. Skipping trade.")
                            time.sleep(2000)
                            continue
                    except Exception as e:
                        logger.exception(f"❌ Sentiment prediction error: {e}")
                        time.sleep(1)
                        continue
                    # === Prepare for Trade Execution ===
                    try:
                        # Get current entry price from MT5
                        tick = mt5.symbol_info_tick(symbol)
                        if tick is None:
                            logger.error(f"❌ Failed to get tick data for {symbol}")
                            continue
                        entry_price = tick.ask if order_type.upper() == "BUY" else tick.bid
                        # Ensure ATR was already calculated
                        if atr is None:
                            logger.error("❌ ATR value is None, cannot proceed with trade.")
                            continue
                        # Calculate SL, TP, and SL in pips based on ATR and sentiment
                        sl, tp, sl_pips = calculate_sl_tp(
                            entry_price=entry_price,
                            direction=order_type.upper(),
                            atr=atr,
                            sentiment_score=sentiment_score,
                            symbol=symbol)
                        # Get volatility — you may already have it; fallback to ATR if not
                        volatility = atr  # or use a different function if available
                        # Get account balance
                        account_info = mt5.account_info()
                        if account_info is None:
                            logger.error("❌ Could not retrieve account info.")
                            continue
                        balance = account_info.balance
                        # Calculate lot size
                        lot_size = calculate_ai_lot_size(
                            symbol=symbol,
                            balance=balance,
                            sentiment_score=sentiment_score,
                            volatility=volatility,
                            sl_pips=sl_pips)
                    except Exception as e:
                        logger.exception(f"🚨 Error preparing or executing trade: {e}")
                    # Step 8: Execute Trade
                    try:
                        volatility = calculate_volatility(df, atr_period=15)
                        lot_size, sl, tp = advanced_risk_management(symbol, order_type, sentiment_score, volatility, atr_period=15, default_sl_pips=50)
                        logger.info(f"Trade details - Lot: {lot_size}, SL: {sl}, TP: {tp}")
                        result = execute_trade(symbol, order_type, sentiment_score, managers = managers, lot_size=None, sl=None, tp=None)
                        logger.info(f"✅ Trade executed: {result}")
                    except Exception as e:
                        logger.exception(f"❌ Trade execution failed: {e}")
                    logger.info("🕒 Waiting 1000 seconds for next iteration...")
                    time.sleep(1000)

    except KeyboardInterrupt:
        logger.info("🛑 Trading stopped by user.")
    except Exception as e:
        logger.exception(f"🚨 Top-level error: {e}")





# -------------------------------
# Fix start_monitor to spawn run_trading_loop in its own process
# (keeps original function name and calls monitor_all_accounts afterwards)
# -------------------------------
def start_monitor():
    # spawn the trading loop in a separate process so it doesn't block
    try:
        trading_proc = Process(target=run_trading_loop, daemon=True)
        trading_proc.start()
        logger.info("✅ Trading loop started in separate process (pid=%s)." % (trading_proc.pid or ""))
    except Exception as e:
        logger.exception(f"Failed to start trading loop process: {e}")

    # continue to run monitoring in this process (original intent preserved)
    try:
        monitor_all_accounts()
    except Exception as e:
        logger.exception(f"🚨 Monitor error: {e}")

# -------------------------------
# Keep monitor_process global and launch both monitor and heartbeat processes.
# -------------------------------
monitor_process = None


def launch_monitor():
    global monitor_process
    # start heartbeat writer in a separate process so watchdog sees the heartbeat
   
    # start the monitor which in turn starts the trading loop (now non-blocking)
    try:
        monitor_process = Process(target=start_monitor)
        monitor_process.start()
        logger.info("✅ Monitor process launched (pid=%s)." % (monitor_process.pid or ""))
    except Exception as e:
        logger.exception(f"Failed to start monitor process: {e}")



monitor_process = None


# -------------------------------------------------------
#-------------------------------
if __name__ == '__main__':
    freeze_support()


    try:
        launch_monitor()
        # wait for monitor process — this preserves your original join() behavior
        if monitor_process:
            monitor_process.join()
    except KeyboardInterrupt:
        logger.info("🛑 Interrupted by user.")
    finally:
        # clean shutdown attempts
        try:
            if monitor_process and monitor_process.is_alive():
                monitor_process.terminate()
                monitor_process.join(timeout=5)
                logger.info("🔒 Monitor process terminated.")
        except Exception as e:
            logger.exception(f"Error terminating monitor process: {e}")
        



        