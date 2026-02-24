""" okhewlp
ProDynamicSpreadManagerML (Multi-Symbol, No Pause)

Features:
- Works on one symbol instance (use wrapper for many)
- SQLite persistence of spreads
- Multi-timescale memory (short/mid/long)
- Volatility-aware dynamic thresholds
- Online ML predictor (SGDRegressor) to forecast next spread
- Adaptive size recommendations (cut/reduce/increase)
- No pause logic → only BLOCK or OK
"""

import MetaTrader5 as mt5
import time, datetime, statistics, sqlite3, threading, logging
from collections import deque
from sklearn.linear_model import SGDRegressor
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# -------- Market Session Helper ----------
def market_session_for_hour(hour_utc: int) -> str:
    if 0 <= hour_utc < 8:
        return "TOKYO"
    if 7 <= hour_utc < 16:
        return "LONDON"
    if 12 <= hour_utc < 21:
        return "NEWYORK"
    return "OTHER"


# -------- Spread Manager ----------
class ProDynamicSpreadManagerML(threading.Thread):
    def __init__(
        self,
        symbol: str,
        sqlite_path="spreads_ml.db",
        learning_window=500,
        k=2.0,
        min_data_points=40,
        check_interval=1.0
    ):
        super().__init__(daemon=True)
        self.symbol = symbol
        self.sqlite_path = sqlite_path
        self.learning_window = learning_window
        self.k = k
        self.min_data_points = min_data_points
        self.check_interval = check_interval

        # Spread history deques
        self.history_short = deque(maxlen=100)   # short-term (~5 min)
        self.history_mid   = deque(maxlen=500)   # mid-term (~1h)
        self.history_long  = deque(maxlen=5000)  # long-term (~days)

        # SQLite
        self._db_lock = threading.Lock()
        self._init_db()

        # ML predictor
        self.model = SGDRegressor(max_iter=1000, tol=1e-3)
        self.model_ready = False
        self.feature_window = 20
        self.feature_cache = deque(maxlen=self.feature_window)

        # Stop event
        self._stop_event = threading.Event()

        # Init MT5
        if not mt5.initialize():
            logging.error("MT5 initialize() failed - ensure MT5 terminal is running and logged in.")

    # ---------- Persistence ----------
    def _init_db(self):
        with self._db_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS spreads (
                    id INTEGER PRIMARY KEY,
                    symbol TEXT,
                    session TEXT,
                    hour INTEGER,
                    ts INTEGER,
                    spread REAL
                )
            """)
            conn.commit()

    def _db_conn(self):
        return sqlite3.connect(self.sqlite_path, timeout=10)

    def _persist_spread(self, session, hour, ts, spread):
        with self._db_lock:
            with self._db_conn() as conn:
                conn.execute(
                    "INSERT INTO spreads (symbol, session, hour, ts, spread) VALUES (?, ?, ?, ?, ?)",
                    (self.symbol, session, hour, int(ts), float(spread))
                )
                conn.commit()

    # ---------- MT5 helpers ----------
    def _get_tick(self):
        try:
            return mt5.symbol_info_tick(self.symbol)
        except Exception:
            return None

    def _spread_pips(self, tick):
        info = mt5.symbol_info(self.symbol)
        if not info or not tick:
            return None
        spread_points = tick.ask - tick.bid
        return spread_points / info.point

    # ---------- ML helpers ----------
    def _update_ml_model(self, spread):
        self.feature_cache.append(spread)
        if len(self.feature_cache) >= self.feature_window:
            X = np.array([list(self.feature_cache)[:-1]])
            y = np.array([list(self.feature_cache)[-1]])
            try:
                self.model.partial_fit(X, y)
                self.model_ready = True
            except Exception:
                pass

    def _predict_spread(self):
        if self.model_ready and len(self.feature_cache) >= self.feature_window:
            X = np.array([list(self.feature_cache)[:-1]])

            return float(self.model.predict(X)[0])
        return None

    # ---------- Core threshold ----------
    def _compute_threshold(self):
        spreads = list(self.history_mid)
        if len(spreads) < self.min_data_points:
            return None
        avg = statistics.mean(spreads)
        std = statistics.pstdev(spreads) or 0.0001
        vol_term = std * 0.5
        return avg + self.k * std + vol_term

    # ---------- Public API ----------
    def get_recommended_action(self):
        tick = self._get_tick()
        if not tick:
            return {"status": "NO_DATA"}


        spread = self._spread_pips(tick)
        if spread is None:
            return {"status": "NO_SPREAD"}

        threshold = self._compute_threshold()
        predicted = self._predict_spread()

        action = {
            "symbol": self.symbol,
            "status": "OK",
            "spread": spread,
            "threshold": threshold,
            "predicted": predicted,
            "size_multiplier": 1.0,
            "reason": ""
        }

        if threshold and spread > threshold:
            action["status"] = "BLOCK"
            action["reason"] = f"spread {spread:.2f} > threshold {threshold:.2f}"
            return action

        if predicted:
            if predicted > spread * 1.05:
                action["size_multiplier"] = 0.7
                action["reason"] += f" ML predicts rise {predicted:.2f}"
            elif predicted < spread * 0.95:
                action["size_multiplier"] = 1.2
                action["reason"] += f" ML predicts drop {predicted:.2f}"

        return action

    # ---------- Main loop ----------
    def run(self):
        logging.info(f"SpreadManagerML started for {self.symbol}")
        while not self._stop_event.is_set():
            tick = self._get_tick()
            if tick:
                spread = self._spread_pips(tick)
                if spread is not None:
                    now = time.time()
                    dt = datetime.datetime.utcfromtimestamp(now)
                    session = market_session_for_hour(dt.hour)

                    # persist
                    self._persist_spread(session, dt.hour, now, spread)

                    # update memory
                    self.history_short.append(spread)
                    self.history_mid.append(spread)
                    self.history_long.append(spread)

                    # ML update
                    self._update_ml_model(spread)

            time.sleep(self.check_interval)
        logging.info("SpreadManagerML stopped")

    def stop(self):
        self._stop_event.set()
