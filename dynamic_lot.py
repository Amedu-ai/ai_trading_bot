
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import sqlite3
import threading
import json
from datetime import datetime, timedelta
import time
import sys
import traceback
from logger import create_logger
ailot_logger = create_logger(__name__.split(".")[0])  # Dynamically gets 'ai' from ai.py

sys.path.append(r"C:\Users\Administrator\Desktop\PythonProject\.venv1\bot")

# === Compatibility Wrapper ===
_global_allocator = None
# -------------------------
# CONFIG
# -------------------------
DB_PATH = "lot_manager.db"
MIN_LOT = 0.01
MAX_LOT = 5.0
DEFAULT_BASE_RISK = 0.01
PERSISTENCE_LOCK = threading.Lock()
MAX_RL_MULTIPLIER = 2.5
MIN_RL_MULTIPLIER = 0.5
ATR_PERIOD = 14
AUTO_UPDATE_INTERVAL = 10  # seconds





import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# -------------------------
# SQLITE PERSISTENCE
# -------------------------
def ensure_db():
    try:
        with PERSISTENCE_LOCK:
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute('''
                CREATE TABLE IF NOT EXISTS symbol_state (
                    symbol TEXT PRIMARY KEY,
                    state_json TEXT,
                    last_updated TIMESTAMP
                )
            ''')
            conn.commit()
            conn.close()
    except Exception as e:
        ailot_logger.info(f"[DB ERROR] ensure_db: {e}\n{traceback.format_exc()}")

def save_symbol_state(symbol: str, state: dict):
    try:
        ensure_db()
        with PERSISTENCE_LOCK:
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute('REPLACE INTO symbol_state (symbol, state_json, last_updated) VALUES (?, ?, ?)',
                      (symbol, json.dumps(state), datetime.utcnow()))
            conn.commit()
            conn.close()
    except Exception as e:
        ailot_logger.info(f"[DB ERROR] save_symbol_state({symbol}): {e}\n{traceback.format_exc()}")

def load_symbol_state(symbol: str):
    try:
        ensure_db()
        with PERSISTENCE_LOCK:
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute('SELECT state_json FROM symbol_state WHERE symbol = ?', (symbol,))
            row = c.fetchone()
            conn.close()
            return json.loads(row[0]) if row else None
    except Exception as e:
        ailot_logger.info(f"[DB ERROR] load_symbol_state({symbol}): {e}\n{traceback.format_exc()}")
        return None

# -------------------------
# UTILS
# -------------------------
def clamp(x, a, b):
    try:
        return max(a, min(b, x))
    except:
        return a

def compute_atr(symbol: str, timeframe=mt5.TIMEFRAME_M1, period: int = ATR_PERIOD):
    try:
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, period + 10)
        if rates is None or len(rates) < period:
            return 0.001
        df = pd.DataFrame(rates)
        tr1 = df['high'] - df['low']
        tr2 = (df['high'] - df['close'].shift(1)).abs()
        tr3 = (df['low'] - df['close'].shift(1)).abs()
    
        return float(atr if not np.isnan(atr) else tr.tail(period).mean())
    except Exception as e:
        ailot_logger.info(f"[ATR ERROR] compute_atr({symbol}): {e}\n{traceback.format_exc()}")
        return 0.001

# -------------------------
# SYMBOL LOT MANAGER (AI + RL Hybrid)
# -------------------------
class SymbolLotManager:
    def __init__(self, symbol: str, base_risk: float = DEFAULT_BASE_RISK, learning_rate: float = 0.03):
        self.symbol = symbol
        self.base_risk = base_risk
        self.learning_rate = learning_rate
        self.lot_multiplier = 1.0
        self.last_reward = 0.0
        self._load_state()

    def _load_state(self):
        try:
            state = load_symbol_state(self.symbol)
            if state:
                self.lot_multiplier = state.get('lot_multiplier', 1.0)
                self.last_reward = state.get('last_reward', 0.0)
        except Exception as e:
            ailot_logger.info(f"[LOAD STATE ERROR] {self.symbol}: {e}\n{traceback.format_exc()}")

    def _persist_state(self):
        try:
            state = {'lot_multiplier': self.lot_multiplier, 'last_reward': self.last_reward}
            
        except Exception as e:
            ailot_logger.info(f"[PERSIST STATE ERROR] {self.symbol}: {e}\n{traceback.format_exc()}")

    def update_after_trade(self, profit: float, balance_before: float):
        try:
            if balance_before <= 0:
                return
            reward = profit / balance_before
            adjust = self.learning_rate * np.sign(reward) * min(abs(reward), 0.05)
            self.lot_multiplier = clamp(self.lot_multiplier * (1 + adjust), MIN_RL_MULTIPLIER, MAX_RL_MULTIPLIER)
            self.last_reward = reward
            self._persist_state()
        except Exception as e:
            ailot_logger.info(f"[RL UPDATE ERROR] {self.symbol}: {e}\n{traceback.format_exc()}")

    def compute_lot(
        self,
        balance: float,
        atr: float = 0.001,
        confidence: float = 0.6,
        drawdown: float = 0.0,
        sentiment_score: float = 0.7,
        volatility: float = 1.0,
        sl_pips: float = 20.0,
    ):
        """
        AI + RL hybrid lot calculation.
        Keeps your reinforcement logic but adds parameters
        from the old function for full compatibility.
        """
        try:
            # --- Risk from sentiment ---
            if sentiment_score >= 0.95:
                risk_percent = 1.0
            elif sentiment_score >= 0.90:
                risk_percent = 0.5
            elif sentiment_score >= 0.85:
                risk_percent = 0.2
            elif sentiment_score >= 0.75:
                risk_percent = 0.1
            elif sentiment_score >= 0.65:
                risk_percent = 0.07
            else:
                risk_percent = 0.5

            # Adjust for volatility
            if volatility > 1.5:
                risk_percent *= 0.5
            elif volatility < 0.5:
                risk_percent *= 1.2

            # Reinforcement weights
            vol_weight = 1 / (atr + 1e-9) if atr > 0 else 1.0
            conf_weight = 0.5 + clamp(confidence, 0.0, 1.0)
            dd_weight = max(0.2, 1 - drawdown / 100.0)
            pip_value = 10
            if sl_pips == 0:
                sl_pips = 20

            # Final hybrid formula
            lot = (
                (balance * (risk_percent / 100.0)) / (sl_pips * pip_value)
            ) * vol_weight * conf_weight * dd_weight * self.lot_multiplier

            lot = clamp(round(float(lot), 2), MIN_LOT, MAX_LOT)
            return lot

        except Exception as e:
            ailot_logger.info(f"[COMPUTE LOT ERROR] {self.symbol}: {e}\n{traceback.format_exc()}")
            return MIN_LOT

# -------------------------
# PORTFOLIO LOT ALLOCATOR
# -------------------------
class LotAllocator:
    def __init__(self, symbols: list, ai_conf_callable=None, drawdowns: dict = None, update_interval: int = AUTO_UPDATE_INTERVAL):
        """
        ai_conf_callable: function(symbol: str) -> dict {
            'confidence', 'sentiment_score', 'volatility', 'sl_pips'
        }
        """
        self.symbols = symbols
        self.managers = {s: SymbolLotManager(s) for s in symbols}
        self.ai_conf_callable = ai_conf_callable
        self.drawdowns = drawdowns or {}
        self.update_interval = update_interval
        self._running = False
        self._thread = None

        if not mt5.initialize():
            ailot_logger.info("[ERROR] MT5 initialization failed")

    def _safe_balance(self):
        try:
            info = mt5.account_info()
            return float(info.equity) if info else 0.0
        except Exception as e:
            ailot_logger.info(f"[BALANCE ERROR] {e}\n{traceback.format_exc()}")
            return 0.0

    def suggest_lots(self):
        try:
            balance = self._safe_balance()
            lots = {}
            for symbol, mgr in self.managers.items():
                atr = compute_atr(symbol)
                confidence = 0.6
                sentiment = 0.7
                volatility = 1.0
                sl_pips = 20.0

                if self.ai_conf_callable:
                    try:
                        ai_data = self.ai_conf_callable(symbol)
                        confidence = clamp(ai_data.get("confidence", 0.6), 0.0, 1.0)
                        sentiment = ai_data.get("sentiment_score", 0.7)
                        volatility = ai_data.get("volatility", 1.0)
                        sl_pips = ai_data.get("sl_pips", 20.0)
                    except Exception as e:
                        ailot_logger.info(f"[AI CONF ERROR] {symbol}: {e}")

                drawdown = self.drawdowns.get(symbol, 0.0)
                lots[symbol] = mgr.compute_lot(
                    balance=balance,
                    atr=atr,
                    confidence=confidence,
                    drawdown=drawdown,
                    sentiment_score=sentiment,
                    volatility=volatility,
                    sl_pips=sl_pips,
                )
            return lots
        except Exception as e:
            ailot_logger.info(f"[SUGGEST LOTS ERROR] {e}\n{traceback.format_exc()}")
            return {s: MIN_LOT for s in self.symbols}

    def auto_update_after_trades(self, lookback_hours: int = 24):
        try:
            history = mt5.history_deals_get(datetime.utcnow() - timedelta(hours=lookback_hours), datetime.utcnow())
            if history is None:
                return
            balance = self._safe_balance()
            for deal in history:
                symbol = deal.symbol
                if symbol in self.managers:
                    self.managers[symbol].update_after_trade(profit=deal.profit, balance_before=balance)
        except Exception as e:
            ailot_logger.info(f"[AUTO UPDATE TRADES ERROR] {e}\n{traceback.format_exc()}")

    def _auto_loop(self):
        while self._running:
            try:
                self.auto_update_after_trades()
                lots = self.suggest_lots()
                ailot_logger.info(f"[{datetime.utcnow()}] Suggested lots:", lots)
            except Exception as e:
                ailot_logger.info(f"[AUTO LOOP ERROR] {e}\n{traceback.format_exc()}")
            time.sleep(self.update_interval)

    def start(self):
        if not self._running:
            self._running = True
            self._thread = threading.Thread(target=self._auto_loop, daemon=True)
            self._thread.start()

    # def stop(self):
    #     self._running = False
    #     if self._thread:   mt5.shutdown()
    #         self._thread.join()
    #



def calculate_ai_lot_size(symbol: str, balance: float, sentiment_score: float, volatility: float, sl_pips: float) -> float:
    """
    Compatibility wrapper for older bots that expect a direct function call.
    Internally uses LotAllocator and SymbolLotManager.
    """
    global _global_allocator
    try:
        # Initialize allocator once (if not done)
        if _global_allocator is None:
            _global_allocator = LotAllocator([symbol], ai_conf_callable=lambda s: sentiment_score)

        # Compute ATR dynamically
        atr = compute_atr(symbol)

        # Access manager for symbol
        mgr = _global_allocator.managers[symbol]

        # Compute dynamic drawdown (optional)
        drawdown = 0.0

        # Compute lot using the new AI + RL logic
        lot = mgr.compute_lot(balance, atr, confidence=sentiment_score, drawdown=drawdown)
        return lot
    except Exception as e:
        ailot_logger.info(f"[COMPAT ERROR] {e}")
        return 0.01


# -------------------------
# EXAMPLE USAGE (optional)
# -------------------------
def ai_signal(symbol):
    # Example AI model response
    return {
        "confidence": np.random.uniform(0.5, 0.95),
        "sentiment_score": np.random.uniform(0.65, 0.95),
        "volatility": np.random.uniform(0.8, 1.6),
        "sl_pips": np.random.uniform(15, 30),
    }

if __name__ == "__main__":

    allocator = LotAllocator(symbols, ai_conf_callable=ai_signal)
    allocator.start()
