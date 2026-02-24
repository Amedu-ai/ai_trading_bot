

import os
import time
import json
import math
import shutil
import hashlib
import logging
import threading
import traceback
import concurrent.futures
from datetime import datetime, timedelta
from typing import Optional, Tuple, Dict, Any, List

# ===== Logging setup (single logger used throughout) =====
LOG_FILE = "ai_sentiment_debug.log"
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE, mode="a"), logging.StreamHandler()],
)
loggerss = logging.getLogger("ai_sentiment")

# ===== Optional heavy imports guarded =====
try:
    import torch
    import numpy as np
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        pipeline,
        AutoModelForCausalLM,
        AutoModelForSeq2SeqLM,
    )
except Exception as e:
    # Do not raise here; we will surface errors only when heavy functionality is used.
    loggerss.debug("Transformers/torch/numpy not available at import time: %s", e)
    torch = None
    np = None
    AutoTokenizer = None
    AutoModelForSequenceClassification = None
    pipeline = None
    AutoModelForCausalLM = None
    AutoModelForSeq2SeqLM = None


# Optional spaCy
_HAS_SPACY = False
_SPACY_NLP = None
try:
    import spacy

    _SPACY_NLP = spacy.load("en_core_web_sm")
    _HAS_SPACY = True
except Exception:
    _HAS_SPACY = False
    _SPACY_NLP = None
    loggerss.debug("spaCy not available or model missing; NER will use keyword fallback.")

# ===== Cross-platform safe paths =====

# Force all model files to save/load in your project directory
BASE_DIR = r"C:\Users\Administrator\Desktop\PythonProject\.venv1\bot\models"
os.makedirs(BASE_DIR, exist_ok=True)

HF_CACHE_ROOT = os.path.join(BASE_DIR, "huggingface")
MEMORY_FILE = os.path.join(BASE_DIR, "ai_sentiment_memory.json")
BANDIT_WEIGHTS_FILE = os.path.join(BASE_DIR, "ai_bandit_weights.json")
LSTM_MODEL_PATH = os.path.join(BASE_DIR, "sentiment_lstm.pt")

# ===== RSS feeds (cleaned - verified reasonable) =====
import feedparser
import requests

RSS_REQUEST_TIMEOUT = 6  # seconds per feed
MAX_TOTAL_HEADLINES = 50

# -----------------------------------------------------
# CLEAN, WORKING RSS FEEDS ONLY
# -----------------------------------------------------
FIN_RSS_FEEDS = [
    "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "https://feeds.marketwatch.com/marketwatch/topstories",
    "https://www.economist.com/finance-and-economics/rss.xml",
    "https://www.nasdaq.com/feed/rssoutbound?category=MarketNews",
    "https://www.fxstreet.com/rss/news"
]

# -----------------------------------------------------
# WORKING RSS FETCHER (NO _fetch_one_feed)


import urllib.request
import urllib.error
import ssl

# Disable SSL certificate verification for broken Windows cert stores
ssl._create_default_https_context = ssl._create_unverified_context

def fetch_rss_headlines(feed_urls: list = FIN_RSS_FEEDS, max_articles: int = 5) -> str:
    headlines = []

    loggerss.info("[RSS] Fetching from %d feeds..." % len(feed_urls))

    for url in feed_urls:
        try:
            loggerss.debug(f"[RSS] Fetch start: {url}")

            # -----------------------------------------------------
            # RAW FETCH ENABLED
            # -----------------------------------------------------
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Mozilla/5.0"}
                )
                raw_data = urllib.request.urlopen(req, timeout=15).read()
                raw_text = raw_data.decode("utf-8", errors="ignore")

                loggerss.debug(f"[RSS RAW] First 500 chars from {url}:\n{raw_text[:500]}")

            except Exception as raw_err:
                loggerss.debug(f"[RSS RAW] Failed to fetch raw data: {raw_err}")
                raw_text = ""
            # -----------------------------------------------------

            # Parse via feedparser using raw text first
            feed = feedparser.parse(raw_text if raw_text else url)

            loggerss.debug(f"[RSS RAW] bozo: {feed.bozo}")
            if feed.bozo:
                loggerss.debug(f"[RSS RAW] Bozo Exception: {feed.bozo_exception}")

            count = len(feed.entries)
            loggerss.debug(f"[RSS] {url} entries parsed: {count}")

            for entry in feed.entries[:max_articles]:
                title = entry.get("title", "")
                if title:
                    headlines.append(title)

        except Exception as e:
            loggerss.warning(f"[RSS] Failed to process {url}: {e}", exc_info=True)

    loggerss.info("[RSS] Total headlines collected: %d" % len(headlines))
    return " ".join(headlines)




# ===== Legacy/compat variables =====
WARM_MODELS = {"finbert": None, "roberta": None, "minilm": None}

def _safe_file_hash(path: str):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

# ===== Legacy loader (keeps behavior but safer) =====
def load_model_with_retry(model_name: str, max_retries: int = 3, force_download: bool = False):
    import transformers  # local import to avoid import-time failure
    hf_root = HF_CACHE_ROOT
    os.makedirs(hf_root, exist_ok=True)
    for attempt in range(1, max_retries + 1):
        try:
            loggerss.info(f"[legacy] Loading model '{model_name}' (attempt {attempt}/{max_retries})...")
            tokenizer = transformers.AutoTokenizer.from_pretrained(model_name, force_download=force_download, cache_dir=hf_root)
            model = transformers.AutoModelForSequenceClassification.from_pretrained(model_name, force_download=force_download, cache_dir=hf_root)
            loggerss.info(f"[legacy] Loaded {model_name} OK")
            return tokenizer, model
        except Exception as exc:
            loggerss.error(f"[legacy] Load failed for {model_name}: {exc}")
            loggerss.debug(traceback.format_exc())
            if attempt == max_retries:
                try:
                    shutil.rmtree(hf_root, ignore_errors=True)
                except Exception as e:
                    loggerss.warning(f"[legacy] Could not wipe HF cache: {e}")
            else:
                force_download = True
                time.sleep(1.0)
    raise RuntimeError(f"Failed to load model {model_name} after {max_retries} attempts")

# ===== Legacy API-based sentiment (unchanged behavior, safe) =====
def bert_sentiment_analysis(api_key, query="tesla"):
    try:
        import requests
        from_date = (datetime.utcnow() - timedelta(days=7)).strftime("%Y-%m-%d")
        url = f"https://newsapi.org/v2/everything?q={query}&from={from_date}&sortBy=publishedAt&apiKey={api_key}"
        loggerss.info("[legacy] Fetching news for sentiment...")
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        news_data = resp.json()
        if not news_data.get("articles"):
            loggerss.warning("[legacy] No articles found")
            return "UNKNOWN"
        headlines = " ".join(a.get("title", "") for a in news_data["articles"][:5])
        MODEL_CHAIN = [
            ("finbert", "ProsusAI/finbert"),
            ("roberta", "yiyanghkust/finbert-tone"),
            ("minilm", "nlptown/bert-base-multilingual-uncased-sentiment"),
        ]
        for warm_key, model_name in MODEL_CHAIN:
            if WARM_MODELS.get(warm_key):
                tokenizer, model = WARM_MODELS[warm_key]
                loggerss.info(f"[legacy] Using warm-cached {model_name}")
            else:
                try:
                    tokenizer, model = load_model_with_retry(model_name)
                    WARM_MODELS[warm_key] = (tokenizer, model)
                except Exception as exc:
                    loggerss.error(f"[legacy] Model {model_name} failed: {exc}")
                    loggerss.debug(traceback.format_exc())
                    continue
            inputs = tokenizer(headlines, return_tensors="pt", truncation=True, padding=True)
            outputs = model(**inputs)
            logits = outputs.logits
            if warm_key == "minilm":
                idx = int(torch.argmax(logits).item()) + 1
                if idx >= 4:
                    return "BULLISH"
                if idx == 3:
                    return "NEUTRAL"
                return "BEARISH"
            else:
                sentiment_id = int(torch.argmax(logits).item())
                label_map = {0: "BEARISH", 1: "NEUTRAL", 2: "BULLISH"}
                return label_map.get(sentiment_id, "UNKNOWN")
        return "UNKNOWN"
    except Exception as exc:
        loggerss.error("[legacy] Fatal error in legacy sentiment engine: %s", exc)
        loggerss.debug(traceback.format_exc())
        return "UNKNOWN"

# ===== Advanced variables and helpers =====
DEVICE = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"

MODEL_CHAIN_ADV = [
    ("prosus_finbert", "ProsusAI/finbert", 0.45),
    ("yiyang_finbert", "yiyanghkust/finbert-tone", 0.30),
    ("cardiff_roberta", "cardiffnlp/twitter-roberta-base-sentiment-latest", 0.15),
    ("minilm_fallback", "nlptown/bert-base-multilingual-uncased-sentiment", 0.10),
]

SUMMARIZER_MODEL = "facebook/bart-large-cnn"
FUTURE_HEADLINE_LM = "gpt2"
MAX_RETRIES = 3
RETRY_DELAY = 2.0
SMOOTH_ALPHA = 0.25

_WARM_MODELS_ADV: Dict[str, Any] = {}
_LOCK = threading.Lock()

class SimpleBandit:
    def __init__(self, keys: List[str]):
        self.keys = list(keys)
        self.weights = {k: 1.0 for k in self.keys}

    def get_weights(self):
        total = sum(self.weights.values())
        if total <= 0:
            return {k: 1.0 / len(self.keys) for k in self.keys}
        return {k: v / total for k, v in self.weights.items()}

    def update(self, key: str, reward: float, lr: float = 0.1):
        if key not in self.weights:
            return
        self.weights[key] += lr * reward
        self.weights[key] = max(0.01, self.weights[key])

    def persist(self, path: str):
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump(self.weights, f)
        except Exception:
            loggerss.debug("Bandit persist failed", exc_info=True)

    def load(self, path: str):
        try:
            if os.path.exists(path):
                with open(path, "r") as f:
                    self.weights = json.load(f)
        except Exception:
            loggerss.debug("Bandit load failed", exc_info=True)

_BANDIT = SimpleBandit([k for k, _, _ in MODEL_CHAIN_ADV])
_BANDIT.load(BANDIT_WEIGHTS_FILE)

def _ensure_memory():
    try:
        os.makedirs(os.path.dirname(MEMORY_FILE), exist_ok=True)
        if not os.path.exists(MEMORY_FILE):
            with open(MEMORY_FILE, "w") as f:
                json.dump({"history": [], "last_smoothed": 0.0}, f)
    except Exception:
        loggerss.debug("Ensure memory failed", exc_info=True)

_ensure_memory()

def _read_memory():
    try:
        with open(MEMORY_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {"history": [], "last_smoothed": 0.0}

def _write_memory(mem: dict):
    try:
        os.makedirs(os.path.dirname(MEMORY_FILE), exist_ok=True)
        with open(MEMORY_FILE, "w") as f:
            json.dump(mem, f, indent=2)
    except Exception:
        loggerss.warning("Failed to write memory", exc_info=True)

# ===== Transformer loader (lazy & safe) =====
def _load_transformer(model_id: str, force_download: bool = False, retries: int = MAX_RETRIES):
    if AutoTokenizer is None:
        raise RuntimeError("transformers not installed; cannot load model")
    for attempt in range(1, retries + 1):
        try:
            loggerss.info(f"[adv] Loading {model_id} (attempt {attempt}/{retries})")
            tokenizer = AutoTokenizer.from_pretrained(model_id, force_download=(attempt > 1), cache_dir=HF_CACHE_ROOT)
            model = AutoModelForSequenceClassification.from_pretrained(model_id, force_download=(attempt > 1), cache_dir=HF_CACHE_ROOT)
            dev = 0 if DEVICE == "cuda" else -1
            p = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer, device=dev)
            loggerss.info(f"[adv] Loaded {model_id}")
            return p
        except Exception as exc:
            loggerss.warning(f"[adv] Load failed {model_id}: {exc}")
            loggerss.debug(traceback.format_exc())
            if attempt < retries:
                time.sleep(RETRY_DELAY)
                continue
            else:
                try:
                    shutil.rmtree(HF_CACHE_ROOT, ignore_errors=True)
                except Exception:
                    loggerss.debug("Could not wipe HF cache", exc_info=True)
                raise

def get_model_cached(model_id: str):
    with _LOCK:
        if model_id in _WARM_MODELS_ADV:
            return _WARM_MODELS_ADV[model_id]
    

# ===== summarizer (lazy) =====
_SUMMARIZER_PIPE = None
def _get_summarizer():
    global _SUMMARIZER_PIPE
    if _SUMMARIZER_PIPE is None:
        try:
            if pipeline is None:
                raise RuntimeError("transformers pipeline not available")
            _SUMMARIZER_PIPE = pipeline("summarization", model=SUMMARIZER_MODEL, device=0 if DEVICE == "cuda" else -1)
        except Exception as exc:
            loggerss.warning("[adv] Summarizer init failed: %s", exc)
            loggerss.debug(traceback.format_exc())
            _SUMMARIZER_PIPE = None
    return _SUMMARIZER_PIPE

def summarize_text(text: str, max_len: int = 120):
    s = _get_summarizer()
    if not s:
        return text
    try:
        out = s(text, max_length=max_len, min_length=30, truncation=True)
        return out[0]["summary_text"]
    except Exception:
        loggerss.debug("Summarizer call failed", exc_info=True)
        return text

# ===== FutureNewsPredictor lazy wrapper =====
class FutureNewsPredictor:
    def __init__(self, model_name: str = FUTURE_HEADLINE_LM):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        try:
            if AutoTokenizer is None or AutoModelForCausalLM is None:
                raise RuntimeError("Transformers not available")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=HF_CACHE_ROOT)
            self.model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=HF_CACHE_ROOT).to("cuda" if DEVICE == "cuda" else "cpu")
        except Exception as exc:
            loggerss.warning(f"[adv] FutureNewsPredictor unavailable: {exc}")
            loggerss.debug(traceback.format_exc())
            self.tokenizer = None
            self.model = None

    def predict_headlines(self, past_headlines: List[str], num_pred: int = 2, max_len: int = 60) -> List[str]:
        if self.model is None or not past_headlines:
            return []
        prompt = " ".join(past_headlines[-8:]) + "\nLikely next headlines:\n"
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda" if DEVICE == "cuda" else "cpu")
            outs = self.model.generate(**inputs, max_length=min(200, inputs["input_ids"].shape[1] + max_len), num_return_sequences=num_pred, do_sample=True, temperature=0.9)
            preds = []
            for o in outs:
                decoded = self.tokenizer.decode(o, skip_special_tokens=True)
                tail = decoded[len(prompt) :] if decoded.startswith(prompt) else decoded
                headline = tail.strip().split("\n")[0].strip()
                preds.append(headline)
            return preds
        except Exception as exc:
            loggerss.warning("[adv] Future headline gen failed: %s", exc)
            loggerss.debug(traceback.format_exc())
            return []

# Lazy future predictor holder
_FUTURE_PREDICTOR = None
def get_future_predictor():
    global _FUTURE_PREDICTOR
    if _FUTURE_PREDICTOR is None:
        _FUTURE_PREDICTOR = FutureNewsPredictor()
    return _FUTURE_PREDICTOR

# ===== LSTM skeleton (keeps original behavior) =====
if torch is not None:
    class SentimentLSTM(torch.nn.Module):
        def __init__(self, input_size=1, hidden_size=32, num_layers=1):
            super().__init__()
            self.lstm = torch.nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.fc = torch.nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            out = out[:, -1, :]
            return self.fc(out)
else:
    SentimentLSTM = None

def load_lstm_model():
    if SentimentLSTM is None:
        return None
    if os.path.exists(LSTM_MODEL_PATH):
        try:
            model = SentimentLSTM()
            model.load_state_dict(torch.load(LSTM_MODEL_PATH, map_location="cuda" if DEVICE == "cuda" else "cpu"))
            model.to("cuda" if DEVICE == "cuda" else "cpu")
            model.eval()
            return model
        except Exception:
            loggerss.debug("LSTM load failed", exc_info=True)
            return None
    return None

def predict_future_sentiment(history_scores: List[float]):
    model = load_lstm_model()
    if model is None or len(history_scores) < 5:
        if not history_scores:
            return 0.0
        return float(sum(history_scores[-5:]) / min(5, len(history_scores)))
    try:
        arr = np.array(history_scores[-50:], dtype=np.float32)
        seq = torch.tensor(arr.reshape(1, -1, 1), dtype=torch.float32).to("cuda" if DEVICE == "cuda" else "cpu")
        with torch.no_grad():
            out = model(seq).cpu().numpy().flatten()[0]
        return float(max(-1.0, min(1.0, out)))
    except Exception:
        loggerss.debug("LSTM prediction failed", exc_info=True)
        return 0.0

# ===== Explainability helper =====
def token_mask_importance(pipeline_obj, text: str, top_k: int = 5):
    try:
        toks = text.split()
        base = pipeline_obj(text)[0]
        
        for i, t in enumerate(toks[:40]):
            masked = " ".join(toks[:i] + toks[i + 1 :])
            r = pipeline_obj(masked)[0]
            impact = base_conf - r.get("score", 0.0)
            impacts.append((t, impact))
        impacts.sort(key=lambda x: x[1], reverse=True)
        return impacts[:top_k]
    except Exception:
        loggerss.debug("token_mask_importance failed", exc_info=True)
        return []

def _get_per_model_prediction(model_key: str, model_id: str, text: str, ts_weight: float):
    try:
        p = get_model_cached(model_id)
        r = p(text)[0]
        label = r.get("label", "").upper()
        score = float(r.get("score", 0.0))
        if label in ("POSITIVE", "BULLISH", "LABEL_2", "LABEL_1"):
            norm = score
        elif label in ("NEGATIVE", "BEARISH", "LABEL_0"):
            norm = -score
        else:
            norm = (score - 0.5) * 2.0
        norm *= ts_weight
        return {"key": model_key, "repo": model_id, "label": label, "score": score, "norm_score": float(norm)}
    except Exception as exc:
        loggerss.debug(f"[adv] per-model prediction failed for {model_id}: {exc}")
        loggerss.debug(traceback.format_exc())
        return None

def _normalize_final_score(raw: float):
    return float(max(-1.0, min(1.0, raw)))

def _label_from_score(score: float, thresh: float = 0.05):
    if score > thresh:
        return "BULLISH"
    if score < -thresh:
        return "BEARISH"
    return "NEUTRAL"

def run_ner(text: str):
    entities = []
    if _HAS_SPACY and _SPACY_NLP:
        try:
            doc = _SPACY_NLP(text)
            for ent in doc.ents:
                entities.append({"text": ent.text, "label": ent.label_})
        except Exception:
            loggerss.debug("spaCy NER failed", exc_info=True)
    else:
        keywords = ["CPI", "FOMC", "interest rate", "inflation", "NFP", "unemployment", "rate hike", "rate cut", "Fed", "ECB"]
        for kw in keywords:
            if kw.lower() in text.lower():
                entities.append({"text": kw, "label": "EVENT"})
    return entities

def detect_financial_events(text: str):
    events = {"cpi": False, "fomc": False, "nfp": False, "rate_hike": False}
    t = text.lower()
    if "cpi" in t or "consumer price index" in t:
        events["cpi"] = True
    if "fomc" in t or "fed" in t or "federal reserve" in t:
        events["fomc"] = True
    if "nfp" in t or "nonfarm payroll" in t:
        events["nfp"] = True
    if "rate hike" in t or "raise interest" in t or "rate cut" in t:
        events["rate_hike"] = True
    return events

def compute_atr_like(candles: List[Dict[str, float]]):
    if not candles:
        return 0.0
    trs = [abs(c.get("high", 0.0) - c.get("low", 0.0)) for c in candles]
    return float(np.mean(trs)) if np is not None else 0.0

def impact_score_from_sentiment(score: float, atr: float, volatility: float):
    base = abs(score)
    impact = base * (1 + atr * 10000)
    impact = impact / (1 + volatility * 100)
    return float(max(0.0, min(1.0, impact)))

# ===== Advanced main function (wrapped with debug) =====
def bert_sentiment_analysis_advanced(
    text: Optional[str] = None,
    symbol: Optional[str] = None,
    api_key: Optional[str] = None,
    lstm_signal: Optional[str] = None,
    timestamp: Optional[str] = None,
    candles_for_impact: Optional[List[Dict[str, float]]] = None,
    history_headlines: Optional[List[str]] = None,
) -> Tuple[str, float, Dict[str, Any]]:
    loggerss.debug("[ADV] bert_sentiment_analysis_advanced START")
    try:
        meta: Dict[str, Any] = {
            "per_model": [],
            "summary": None,
            "ner": [],
            "events": {},
            "ensemble_raw": 0.0,
            "ensemble_confidence": 0.0,
            "ensemble_score": 0.0,
            "lstm_forecast": None,
            "future_sentiment": None,
            "impact": {},
            "recommendation": None,
            "sources": {},
            "timestamp": timestamp or datetime.utcnow().isoformat(),
        }

        # Fetch headlines (API first, optional)
        api_headlines = ""
        if symbol and api_key:
            try:
                from_date = (datetime.utcnow() - timedelta(days=7)).strftime("%Y-%m-%d")
                url = f"https://newsapi.org/v2/everything?q={symbol}&from={from_date}&sortBy=publishedAt&apiKey={api_key}"
                loggerss.info("[adv] Fetching news API headlines...")
                resp = requests.get(url, timeout=15)
                resp.raise_for_status()
                news_data = resp.json()
                if news_data.get("articles"):
                    api_headlines = " ".join(a.get("title", "") for a in news_data["articles"][:5])
            except Exception as e:
                loggerss.warning(f"[adv] API fetch failed: {e}")
                loggerss.debug(traceback.format_exc())

        # RSS fallback
        rss_headlines = fetch_rss_headlines(max_articles=5)
        combined_text = ((text or "") + " " + api_headlines + " " + rss_headlines).strip()
        if not combined_text and symbol:
            combined_text = symbol  # last resort

        if not combined_text:
            loggerss.warning("[adv] No headlines available; defaulting NEUTRAL")
            return "NEUTRAL", 0.0, {"reason": "no_data"}

        meta["sources"] = {"api_used": bool(api_headlines), "rss_used": bool(rss_headlines), "total_articles": len(combined_text.split())}
        loggerss.debug(f"[adv] Combined text length: {len(combined_text)}")

        # Summarize
        summarized = summarize_text(combined_text, max_len=120)
        meta["summary"] = summarized

        # NER & events
        meta["ner"] = run_ner(combined_text)
        meta["events"] = detect_financial_events(combined_text)

        # Temporal weight
        ts_w = 1.0
        if timestamp:
            try:
                now = datetime.utcnow()
                ts = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                delta = now - ts
                days = delta.total_seconds() / 86400.0
                ts_w = float(math.exp(-0.5 * days))
            except Exception:
                ts_w = 1.0
        meta["temporal_weight"] = ts_w

        # Per-model predictions
        mem = _read_memory()
        bandit_weights = _BANDIT.get_weights()
        per_results = []
        for key, repo, base_weight in MODEL_CHAIN_ADV:
            try:
                pm = _get_per_model_prediction(key, repo, summarized, ts_w)
                if pm:
                    pm["weight"] = float(base_weight * bandit_weights.get(key, 1.0))
                    per_results.append(pm)
            except Exception:
                loggerss.debug(f"[adv] per-model loop error for {repo}", exc_info=True)
                continue

        # fallback
        if not per_results:
            loggerss.warning("[adv] Primary models failed; trying fallback")
            for fb in ["cardiffnlp/twitter-roberta-base-sentiment-latest", "nlptown/bert-base-multilingual-uncased-sentiment"]:
                fm = _get_per_model_prediction("fallback", fb, summarized, ts_w)
                if fm:
                    fm["weight"] = 0.1
                    per_results.append(fm)

        meta["per_model"] = per_results
        if not per_results:
            meta["reason"] = "no_models"
            return "NEUTRAL", 0.0, meta

        # Ensemble
        weighted_sum = sum(r["norm_score"] * r.get("weight", 1.0) for r in per_results)
        weight_total = sum(abs(r.get("weight", 1.0)) for r in per_results)
        raw_score = weighted_sum / (weight_total + 1e-9)
        conf = sum(abs(r["norm_score"]) * r.get("weight", 1.0) for r in per_results) / (weight_total + 1e-9)
        meta["ensemble_raw"] = float(raw_score)
        meta["ensemble_confidence"] = float(conf)

        # Event overrides
        override_score = raw_score
        if meta["events"].get("cpi") and any(k in combined_text.lower() for k in ["higher than expected", "surprised to the upside", "higher than forecast"]):
            override_score -= 0.5 * ts_w
            meta.setdefault("overrides", []).append("cpi_downweight")
        if meta["events"].get("fomc") and "cut" in combined_text.lower():
            override_score += 0.4 * ts_w
            meta.setdefault("overrides", []).append("fomc_ratecut")

        # Smoothing & history
        prev = mem.get("last_smoothed", 0.0)
        smoothed = prev * (1 - SMOOTH_ALPHA) + override_score * SMOOTH_ALPHA
        mem["last_smoothed"] = smoothed
        _write_memory(mem)

        final_score_raw = _normalize_final_score(smoothed)
        meta["ensemble_score"] = float(final_score_raw)

        # LSTM forecast
        history_scores = [h.get("ensemble_score", 0.0) for h in mem.get("history", []) if isinstance(h, dict)]
        lstm_fore = predict_future_sentiment(history_scores + [final_score_raw])
        meta["lstm_forecast"] = float(lstm_fore)

        # Impact
        atr = compute_atr_like(candles_for_impact or [])
        vol = float(np.std([c.get("close", 0.0) for c in (candles_for_impact or [])])) if candles_for_impact else 0.0
        impact = impact_score_from_sentiment(final_score_raw, atr, vol)
        meta["impact"] = {"atr": float(atr), "volatility": float(vol), "impact_score": impact}

        # Future headlines
        future_sentiment = None
        if history_headlines:
            try:
                predictor = get_future_predictor()
                predicted = predictor.predict_headlines(history_headlines, num_pred=2)
                meta["predicted_headlines"] = predicted
                if predicted:
                    fut_results = []
                    for key, repo, _ in MODEL_CHAIN_ADV:
                        for ph in predicted:
                            fr = _get_per_model_prediction(key, repo, ph, ts_w)
                            if fr:
                                fr["weight"] = 1.0
                                fut_results.append(fr)
                    if fut_results:
                        ws = sum(r["norm_score"] * r.get("weight", 1.0) for r in fut_results)
                        wt = sum(abs(r.get("weight", 1.0)) for r in fut_results)
                        future_sentiment = _normalize_final_score(ws / (wt + 1e-9))
                        meta["future_sentiment"] = float(future_sentiment)
            except Exception as e:
                loggerss.warning(f"[adv] Future headline prediction failed: {e}")
                loggerss.debug(traceback.format_exc())

        # Recommendation
        recommendation = {"action": "HOLD", "reason": "none"}
        pol = "BULL" if final_score_raw > 0.05 else ("BEAR" if final_score_raw < -0.05 else "NEUT")
        if lstm_signal:
            sig_pol = "BULL" if str(lstm_signal).upper() == "BUY" else ("BEAR" if str(lstm_signal).upper() == "SELL" else "NEUT")
            if pol == sig_pol and conf > 0.5:
                recommendation["action"] = "BUY" if pol == "BULL" else "SELL"
                recommendation["reason"] = "model+signal_align"
            elif future_sentiment is not None and ((future_sentiment > 0.2 and sig_pol == "BULL") or (future_sentiment < -0.2 and sig_pol == "BEAR")):
                recommendation["action"] = "BUY" if future_sentiment > 0 else "SELL"
                recommendation["reason"] = "future_sentiment_supports_signal"
            else:
                recommendation["action"] = "HOLD"
                recommendation["reason"] = "no_clear_agreement"
        else:
            if abs(final_score_raw) > 0.5 and conf > 0.3:
                recommendation["action"] = "BUY" if final_score_raw > 0 else "SELL"
                recommendation["reason"] = "strong_pure_sentiment"
            else:
                recommendation["action"] = "HOLD"
                recommendation["reason"] = "low_confidence"
        meta["recommendation"] = recommendation

        # Explainability
        try:
            top_model = max(per_results, key=lambda x: abs(x["norm_score"] * x.get("weight", 1.0)))
            p = get_model_cached(top_model["repo"])
            meta["highlights"] = token_mask_importance(p, summarized, top_k=5)
        except Exception:
            meta["highlights"] = []

        # Persist history
        record = {
            "timestamp": meta["timestamp"],
            "symbol": symbol,
            "text": combined_text[:1000],
            "ensemble_score": final_score_raw,
            "confidence": conf,
            "recommendation": recommendation,
        }
        mem = _read_memory()
        mem.setdefault("history", []).append(record)
        if len(mem["history"]) > 2000:
            mem["history"] = mem["history"][-2000:]
        _write_memory(mem)

        label = _label_from_score(final_score_raw, thresh=0.05)
        return label, float(final_score_raw), meta

    except Exception as e:
        loggerss.error("[ADV] FATAL ERROR in bert_sentiment_analysis_advanced: %s", e)
        loggerss.debug(traceback.format_exc())
        return "NEUTRAL", 0.0, {"error": str(e)}

# ===== Apply outcome update =====
def apply_outcome_update(symbol: str, actual_return: float):
    try:
        mem = _read_memory()
        last = mem.get("history", [])[-1] if mem.get("history") else None
        if not last:
            return False
        pred_score = last.get("ensemble_score", 0.0)
        pred_dir = 1 if pred_score > 0 else (-1 if pred_score < 0 else 0)
        outcome = 1 if actual_return > 0 else (-1 if actual_return < 0 else 0)
        reward = 1.0 * (1 if pred_dir == outcome else -1)
        for k in _BANDIT.keys:
            _BANDIT.update(k, reward * 0.1)
        _BANDIT.persist(BANDIT_WEIGHTS_FILE)
        return True
    except Exception:
        loggerss.debug("apply_outcome_update failed", exc_info=True)
        return False

# End of file

