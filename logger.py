# logger.py
import logging
import os
from logging.handlers import RotatingFileHandler


import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# === Create logs directory ===
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

# === Log format ===
LOG_FORMAT = '%(asctime)s [%(levelname)s] [%(name)s] - %(message)s'

# === Create a logger with rotating file handler ===
def create_logger(name: str, filename: str = None, level=logging.DEBUG) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Prevent duplicate handlers on reload
    if logger.handlers:
        return logger

    logger.propagate = False  # <== Add this line

    if filename is None:
        filename = f"{name}.log"

    log_path = os.path.join(LOG_DIR, filename)

    handler = RotatingFileHandler(
        log_path,
        maxBytes=2_000_000,
        backupCount=5,
        encoding='utf-8'
    )

    formatter = logging.Formatter(LOG_FORMAT)
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    return logger


# === Global error logger (used across all modules) ===
error_logger = create_logger("error", "error.log", level=logging.ERROR)

# === Predefined module loggers ===


acc_logger   = create_logger("mybotacc", "acc.log")
ailot_logger   = create_logger("ailot", "acc.log")
logger = create_logger("logger", "logger.log")
loggerss  = create_logger("loggerss", "loggerss.log")
# === Dynamic access if needed ===
logger_map = {



    "mybotacc": acc_logger,
    "ailot": ailot_logger,

    "logger": logger,
    "loggerss": loggerss
}
