#from gui import   *
import os
import json
import time
import psutil
import subprocess
import logging
from multiprocessing import Process, freeze_support
import MetaTrader5 as mt5
from dotenv import load_dotenv
from logger import create_logger
acc_logger = create_logger(__name__.split(".")[0])  # Dynamically gets 'ai' from ai.py



os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Load environment variables
load_dotenv()
accounts_file = os.getenv("MT5_ACCOUNTS_FILE", "mt5_accounts.json")

if not os.path.exists(accounts_file):
     #If the file doesn't exist, create it with empty dict
    with open(accounts_file, "w") as f:
        json.dump({}, f, indent=4)
    acc_logger.info(f"🆕 Created new empty account config file at '{accounts_file}'")

try:
    with open(accounts_file, "r") as f:
        MT5_ACCOUNTS = json.load(f)
    if not MT5_ACCOUNTS:
        acc_logger.warning("⚠️ MT5_ACCOUNTS config is empty.")
    else:
        acc_logger.debug(f"✅ Loaded accounts: {list(MT5_ACCOUNTS.keys())}")
except Exception as e:
    acc_logger.error(f"[SYSTEM] ❌ Failed to load MT5_ACCOUNTS from '{accounts_file}': {e}")
    raise RuntimeError("❌ Failed to retrieve account info from JSON file")



def is_terminal_running(path):
    for proc in psutil.process_iter(['exe']):
        try:
            if path.lower() in str(proc.exe()).lower():
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


assets = ["EURUSD", "GBPUSD", "USDJPY" ,  "BTCUSD", "XAUUSD", "USDCNH", "AUDUSD", "USDCAD", "AUDJPY", "EURAUD", "USDSEK", "NZDUSD", "XAUAUD", "XAUEUR"]


def get_dynamic_symbol_map(assets, logger=None):
    if not mt5.initialize():
        msg = f"MT5 Initialization failed: {mt5.last_error()}"
        if logger:
            logger.error(msg)
        raise RuntimeError(msg)

    symbol_map = {}
    all_symbols = mt5.symbols_get()
    if all_symbols is None:
        msg = "❌ MT5 not connected or symbols unavailable."
        if logger:
            logger.error(msg)
        raise Exception(msg)

    for asset in assets:
        candidates = [s.name for s in all_symbols if s.name.startswith(asset)]
        if logger:
            acc_logger.debug(f"🔍 Candidates for {asset}: {candidates}")
        for symbol in candidates:
            info = mt5.symbol_info(symbol)
            if info is None:
                continue
            if not info.visible:
                mt5.symbol_select(symbol, True)
                info = mt5.symbol_info(symbol)
            if info and info.visible and info.trade_mode == mt5.SYMBOL_TRADE_MODE_FULL:
                symbol_map[asset] = symbol
                if logger:
                    logger.debug(f"✅ {asset} → {symbol}")
                break
        else:
            if logger:
                acc_logger.warning(f"⚠️ No tradable symbol found for {asset}")
    if logger:
        acc_logger.info(f"📌 Final symbol map: {symbol_map}")
    return symbol_map


def launch_mt5(account_name, config):
    path = config.get("path")
    login = config.get("login")
    password = config.get("password")
    server = config.get("server")

    if not all([path, login, password, server]):
        acc_logger.error(f"[{account_name}] ❌ Missing config (path, login, password, server).")
        return False

    if not is_terminal_running(path):
        acc_logger.info(f"[{account_name}] 🚀 Launching MT5 terminal...")
        login_command = [path, f"/login:{login}", f"/password:{password}", f"/server:{server}"]
        try:
            subprocess.Popen(login_command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            acc_logger.error(f"[{account_name}] ❌ Failed to start terminal: {e}", exc_info=True)
            return False
    else:
        acc_logger.info(f"[{account_name}] ✅ Terminal already running.")
    return True


def initialize_mt5(account_name, path):
    acc_logger.debug(f"[{account_name}] Attempting to initialize MT5 from: {path}")
    time.sleep(5)
    if not mt5.initialize(path=path):
        acc_logger.error(f"[{account_name}] ❌ MT5 Initialization failed. Error: {mt5.last_error()}")
        return False
    acc_logger.info(f"[{account_name}] ✅ MT5 successfully initialized.")
    return True

# Run single account process
# -------------------------
def run_account(acc_name, config):
    import MetaTrader5 as mt5   # ✅ each subprocess imports its own MT5

    path = config.get("path")
    login = config.get("login")
    password = config.get("password")
    server = config.get("server")

    acc_logger.info(f"[{acc_name}] 🚀 Starting account worker...")

    # 1) Initialize with terminal path
    if not mt5.initialize(path=path):
        acc_logger.error(f"[{acc_name}] ❌ Initialization failed: {mt5.last_error()}")
        return

    # 2) Explicit login
    if not mt5.login(login=int(login.strip()), password=password, server=server):
        acc_logger.error(f"[{acc_name}] ❌ Login failed: {mt5.last_error()}")
        return

    acc_logger.info(f"[{acc_name}] ✅ Logged in successfully.")
    account_info = mt5.account_info()
    if account_info:
        acc_logger.info(f"[{acc_name}] 💰 Balance: {account_info.balance}")

    # 3) Main trading loop
    try:
        while True:
            # here you can add trading logic
            acc_logger.info(f"[{acc_name}] ⏳ still running…")
            time.sleep(4000)
    except KeyboardInterrupt:
        acc_logger.info(f"[{acc_name}] 🛑 stopped by user.")
    finally:
        mt5.shutdown()
        acc_logger.info(f"[{acc_name}] 🔒 MT5 shutdown.")

# -------------------------
# Monitor accounts and spawn processes
# -------------------------
def monitor_all_accounts():
    running_accounts = {}
    processes = []

    while True:
        try:
            with open(accounts_file, "r") as f:
                MT5_ACCOUNTS = json.load(f)

            for acc_name, config in MT5_ACCOUNTS.items():
                if acc_name in running_accounts:
                    continue  # already running

                acc_logger.info(f"[SYSTEM] 🆕 Launching new account process: {acc_name}")
                p = Process(target=run_account, args=(acc_name, config))
                p.start()
                processes.append(p)
                running_accounts[acc_name] = p

        except Exception as e:
            acc_logger.error(f"[SYSTEM] ❌ Error in monitor loop: {e}", exc_info=True)

        time.sleep(3)
       # print("hello")



#if __name__ == '__main__':

  #  freeze_support()
    #monitor_all_accounts()