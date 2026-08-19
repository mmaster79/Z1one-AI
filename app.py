import os
import sys

if sys.platform == "win32" and getattr(sys, "frozen", False):
    _meipass = sys._MEIPASS
    _lib_dir = os.path.join(_meipass, "llama_cpp", "lib")
    os.makedirs(_lib_dir, exist_ok=True)
    os.add_dll_directory(_lib_dir)

import numpy as np
from flask_socketio import SocketIO
from flask import Flask, render_template, Response, request, jsonify
from typing import Any, cast, Optional, Tuple
from urllib.parse import urlparse
import concurrent.futures
import time
import re
import threading
import uuid
import base64
import subprocess
import sqlite3
import io
import flask.cli
import glob
import os
import orjson
import functools
from scipy import signal
import shutil

_db_lock = threading.Lock()
_db_conn: sqlite3.Connection | None = None

def get_db() -> sqlite3.Connection:
    global _db_conn
    if _db_conn is None:
        import sys
        import os
        if getattr(sys, 'frozen', False):
            base_dir = os.path.dirname(sys.executable)
        else:
            base_dir = os.path.abspath(".")
        db_path = os.path.join(base_dir, 'memory.db')
        _db_conn = sqlite3.connect(db_path, timeout=10, check_same_thread=False)
        _db_conn.execute('PRAGMA journal_mode=WAL')
        _db_conn.execute('PRAGMA synchronous=NORMAL')
    return _db_conn

def db_execute(sql, params=(), fetch=None):
    with _db_lock:
        conn = get_db()
        c = conn.cursor()
        c.execute(sql, params)
        conn.commit()
        if fetch == 'one':
            return c.fetchone()
        elif fetch == 'all':
            return c.fetchall()
        return None
import sys
os.environ["CLICK_DISABLE_COLORS"] = "1"
flask.cli.show_server_banner = lambda *args, **kwargs: None

try:
    import nltk
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    import nltk
    nltk.download('vader_lexicon', quiet=True)
except Exception:
    pass

if getattr(sys, 'frozen', False):
    template_folder = os.path.join(sys._MEIPASS, 'templates')
    static_folder = os.path.join(sys._MEIPASS, 'static')
    app = Flask(__name__, template_folder=template_folder, static_folder=static_folder)
else:
    app = Flask(__name__)
    
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', os.urandom(24).hex())

socketio = SocketIO(app, cors_allowed_origins="*",
                    max_http_buffer_size=100000000, ping_timeout=120, ping_interval=60, async_mode='threading')

listening_active = True

audio_dir = os.path.join(app.static_folder, "audio")
if os.path.exists(audio_dir):
    for ext in ("*.wav", "*.webm"):
        for f in glob.glob(os.path.join(audio_dir, ext)):
            try:
                os.remove(f)
            except OSError:
                pass


def get_audio_dir():
    if getattr(sys, 'frozen', False):
        base = os.path.dirname(sys.executable)
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "static", "audio")


@app.route('/static/audio/<path:filename>')
def serve_audio(filename):
    from flask import send_from_directory
    return send_from_directory(get_audio_dir(), filename)


nlp = None
sentence_model = None
model = None
llm = None
faiss_index = None
faiss_link_map = []
models_loaded = False

def init_faiss_index():
    global faiss_index, faiss_link_map
    if not sentence_model: return
    try:
        rows = db_execute('SELECT emotion, platform, url, title FROM emotion_redirects', fetch='all') or []
        if rows:
            texts = [f"{r[3]} {r[1]} {r[0]}".lower() for r in rows]
            embeddings = sentence_model.encode(texts, convert_to_numpy=True)
            dimension = embeddings.shape[1]
            import faiss
            new_index = faiss.IndexFlatL2(dimension)
            new_index.add(embeddings)
            faiss_index = new_index
            faiss_link_map = rows
    except Exception as e:
        print(f"FAISS init failed: {e}")

def get_model_path(relative_path):
    import sys, os
    if getattr(sys, 'frozen', False):
        base_dir = os.path.dirname(sys.executable)
    else:
        base_dir = os.path.abspath(".")
    return os.path.join(base_dir, relative_path)

def load_models_background():
    global nlp, sentence_model, model, llm, models_loaded
    time.sleep(5)
    try:
        import spacy
        time.sleep(1)
        socketio.emit('sys_status', {'status': 'Loading Spacy NLP...'}, namespace='/')
        print("Loading Spacy NLP model...")
        try:
            nlp = spacy.load("en_core_web_sm")
        except Exception as e:
            print(f"Warning: Failed to load Spacy model ({e}). Fallback to dummy NLP.")
            nlp = None

        from sentence_transformers import SentenceTransformer
        time.sleep(1)
        socketio.emit('sys_status', {'status': 'Loading Sentence Transformers...'}, namespace='/')
        print("Loading Sentence Transformers...")
        try:
            sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            init_faiss_index()
        except Exception as e:
            print(f"Warning: Failed to load Sentence Transformers ({e}). Vector search disabled.")
            sentence_model = None

        from faster_whisper import WhisperModel
        time.sleep(1)
        socketio.emit('sys_status', {'status': 'Loading Whisper model (Speech-to-Text)...'}, namespace='/')
        print("Loading Whisper model...")
        model = WhisperModel("tiny.en", device="cpu",
                             compute_type="int8", cpu_threads=2, download_root=get_model_path("models/whisper-tiny-en"))

        from llama_cpp import Llama
        time.sleep(1)
        socketio.emit('sys_status', {'status': 'Loading Qwen model (LLM)...'}, namespace='/')
        print("Loading Qwen model...")
        llm = Llama(
            model_path=get_model_path("models/qwen/Qwen3-1.7B-Q4_K_M.gguf"),
            n_ctx=1024,
            n_threads=3,
            n_batch=64,
            use_mmap=True,
            verbose=False,
            chat_format="chatml"
        )
        print("Models loaded successfully.")
        models_loaded = True
        socketio.emit('sys_status', {'status': 'Ready'}, namespace='/')
        socketio.emit('models_ready', {}, namespace='/')
    except Exception as e:
        print(f"Error loading models: {e}")
        socketio.emit('sys_status', {'status': 'Error loading models'}, namespace='/')


sia = None
llm_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
is_system_busy = False
system_lock = threading.Lock()
cancel_proactive_event = threading.Event()

wakeword_active = threading.Event()
wakeword_active.set()


def _migrate_emotion_redirects(c):
    c.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='emotion_redirects'")
    if not c.fetchone():
        return

    c.execute("PRAGMA table_info(emotion_redirects)")
    columns = {col[1] for col in c.fetchall()}
    c.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='emotion_redirects'")
    row = c.fetchone()
    create_sql = (row[0] or "") if row else ""
    needs_rebuild = (
        "title" not in columns
        or "UNIQUE(emotion, platform, url)" not in create_sql.replace(" ", "")
    )
    if not needs_rebuild:
        return

    c.execute('''
        CREATE TABLE IF NOT EXISTS emotion_redirects_new (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            emotion TEXT,
            platform TEXT,
            url TEXT,
            title TEXT DEFAULT 'Untitled',
            UNIQUE(emotion, platform, url)
        )
    ''')
    if "title" in columns:
        c.execute(
            'SELECT emotion, platform, url, title FROM emotion_redirects')
        for em, plat, url, title in c.fetchall():
            t = (title or "Untitled").strip() or "Untitled"
            c.execute('''
                INSERT OR IGNORE INTO emotion_redirects_new (emotion, platform, url, title)
                VALUES (?, ?, ?, ?)
            ''', (em, plat, url, t))
    else:
        c.execute('SELECT emotion, platform, url FROM emotion_redirects')
        for em, plat, url in c.fetchall():
            c.execute('''
                INSERT OR IGNORE INTO emotion_redirects_new (emotion, platform, url, title)
                VALUES (?, ?, ?, ?)
            ''', (em, plat, url, "Untitled"))
    c.execute('DROP TABLE emotion_redirects')
    c.execute('ALTER TABLE emotion_redirects_new RENAME TO emotion_redirects')


def init_db():
    with _db_lock:
        conn = get_db()
        c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            user_text TEXT,
            ai_text TEXT,
            face_emotion TEXT,
            text_emotion TEXT,
            voice_emotion TEXT,
            emotion_confidence REAL DEFAULT 0.5
        )
    ''')

    c.execute("PRAGMA table_info(conversations)")
    columns = [col[1] for col in c.fetchall()]
    if "emotion_confidence" not in columns:
        c.execute(
            "ALTER TABLE conversations ADD COLUMN emotion_confidence REAL DEFAULT 0.5")
    if "active_suggestion_id" not in columns:
        c.execute("ALTER TABLE conversations ADD COLUMN active_suggestion_id INTEGER")
    c.execute('''
        CREATE TABLE IF NOT EXISTS emotion_suggestions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            emotion TEXT,
            action_type TEXT,
            suggestion TEXT,
            category TEXT,
            characteristic TEXT,
            success_score REAL DEFAULT 1.0
        )
    ''')
    c.execute("PRAGMA table_info(emotion_suggestions)")
    es_columns = [col[1] for col in c.fetchall()]
    if "success_score" not in es_columns:
        c.execute("ALTER TABLE emotion_suggestions ADD COLUMN success_score REAL DEFAULT 1.0")
        
    c.execute('''
        CREATE TABLE IF NOT EXISTS emotion_transitions (
            from_emotion TEXT,
            to_emotion TEXT,
            count INTEGER DEFAULT 1,
            PRIMARY KEY (from_emotion, to_emotion)
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS emotion_redirects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            emotion TEXT,
            platform TEXT,
            url TEXT,
            title TEXT DEFAULT 'Untitled',
            UNIQUE(emotion, platform, url)
        )
    ''')
    _migrate_emotion_redirects(c)
    c.execute("PRAGMA table_info(emotion_redirects)")
    redir_columns = [col[1] for col in c.fetchall()]
    if "title" not in redir_columns:
        try:
            c.execute(
                "ALTER TABLE emotion_redirects ADD COLUMN title TEXT DEFAULT 'Untitled'")
        except sqlite3.OperationalError:
            pass
    conn.commit()

    c.execute('SELECT COUNT(*) FROM emotion_suggestions')
    if c.fetchone()[0] == 0:
        suggestions = [
            ('sad', 'music', 'Listen to calming music or your favorite songs',
             'audio', 'Prefers music when feeling down'),
            ('sad', 'video', 'Watch funny videos or inspirational films',
             'video', 'Enjoys uplifting content'),
            ('sad', 'activity', 'Do activities you enjoy or take a walk',
             'activity', 'Benefits from getting outside'),
            ('angry', 'exercise', 'Exercise or physical activity to release energy',
             'physical', 'Works out anger through physical activity'),
            ('angry', 'meditation', 'Take deep breaths or do brief meditation',
             'mindfulness', 'Calms down with breathing exercises'),
            ('angry', 'creative', 'Write in a journal or create something',
             'creative', 'Channels anger into creative outlets'),
            ('stressed', 'breathing', 'Try the 4-7-8 breathing technique',
             'mindfulness', 'Uses structured breathing to de-stress'),
            ('stressed', 'music', 'Listen to ambient or calming instrumental music',
             'audio', 'Finds peace in soothing soundtracks'),
            ('stressed', 'break', 'Take a break and have a favorite drink',
             'self-care', 'Needs moments of self-care'),
            ('scared', 'distraction', 'Do something that takes your mind off things',
             'activity', 'Uses distractions to cope with fear'),
            ('scared', 'talk', 'Talk to someone you trust',
             'social', 'Needs support from trusted people'),
            ('scared', 'calm', 'Breathe slowly and focus on positive thoughts',
             'mindfulness', 'Finds comfort in positive thinking'),
            ('happy', 'share', 'Share your joy with people you care about',
             'social', 'Loves celebrating with others'),
            ('happy', 'create', 'Create or share something creative',
             'creative', 'Expresses happiness through creativity'),
            ('excited', 'energy', 'Use this energy to accomplish something',
             'productivity', 'Channels excitement into productivity'),
            ('excited', 'celebrate', 'Celebrate this moment in your own way',
             'self-care', 'Celebrates personal victories'),
            ('neutral', 'chat', 'Let us talk about what is on your mind',
             'social', 'Enjoys meaningful conversations'),
            ('neutral', 'learn', 'Want to learn something new or try something?',
             'learning', 'Interested in learning and growth'),
        ]
        for emotion, action_type, suggestion, category, characteristic in suggestions:
            c.execute('''
                INSERT INTO emotion_suggestions (emotion, action_type, suggestion, category, characteristic)
                VALUES (?, ?, ?, ?, ?)
            ''', (emotion, action_type, suggestion, category, characteristic))
    conn.commit()


def save_user_redirect(emotion, platform, url, title="Untitled"):
    if not title or not str(title).strip():
        title = "Untitled Content"
    db_execute('''
        INSERT INTO emotion_redirects (emotion, platform, url, title)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(emotion, platform, url) DO UPDATE SET title = excluded.title
    ''', (emotion.lower().strip(), platform.strip(), url.strip(), str(title).strip()))
    print(
        f"[DB] Saved redirect: {emotion} -> {platform} | Title: {title} ({url})")
    llm_executor.submit(init_faiss_index)


def get_redirect_title(url):
    row = db_execute('SELECT title FROM emotion_redirects WHERE url = ? LIMIT 1', (url.strip(),), fetch='one')
    return row[0] if row and row[0] else None


_SKIP_APP_WORDS = frozenset({
    'redirect', 'open', 'play', 'title', 'link', 'url', 'song',
})

_REDIRECT_CMD_WORDS = frozenset({
    'redirect', 'open', 'play', 'yes', 'okay', 'ok', 'sure', 'please',
})

_EMOTION_KEYWORDS = {
    'sad': 'sad',
    'angry': 'angry',
    'stressed': 'stressed', 'stress': 'stressed',
    'scared': 'scared',
    'happy': 'happy',
    'excited': 'excited'
}


def _extract_content_title(user_text):
    title_match = re.search(
        r'(?:title)\s*(?:this\s*)?[:\-]?\s*(.+)$', user_text, re.IGNORECASE)
    if not title_match:
        title_match = re.search(
            r'(?:song)\s+(?:this\s+)?(?:title)\s+(.+)$', user_text, re.IGNORECASE)
        if not title_match:
            title_match = re.search(
                r'(?:title)\s+(?:song\s+)?(?:this\s+)?(.+)$', user_text, re.IGNORECASE)
    if title_match:
        return title_match.group(1).strip()

    if nlp:
        try:
            clean_for_nlp = re.sub(r'(https?://[^\s]+|www\.[^\s]+)', '', user_text).strip()
            doc = nlp(clean_for_nlp)
            for ent in doc.ents:
                if ent.label_ in ('WORK_OF_ART', 'PERSON', 'ORG', 'PRODUCT'):
                    candidate = ent.text.strip()
                    if len(candidate) > 2:
                        return candidate[:120]
            for chunk in doc.noun_chunks:
                words = [t.text for t in chunk if not t.is_stop and not t.is_punct]
                if words:
                    candidate = ' '.join(words).strip()
                    if len(candidate) > 2:
                        return candidate[:120]
        except Exception as e:
            print(f"[Spacy] Title extraction failed: {e}")

    user_text = re.sub(r'(https?://[^\s]+|www\.[^\s]+)', '', user_text)
    clean = re.sub(r'\b(save|song|link|url|please|open|emotion|when|feeling|for|the|a|this|here|is)\b',
                   '', user_text, flags=re.IGNORECASE)
    clean = re.sub(r'[^\w\s]', '', clean)
    clean = re.sub(r'\s+', ' ', clean).strip()
    return clean[:120] if len(clean) > 2 else "Untitled Content"


def _build_apps_context(user_text):
    all_links = db_execute('SELECT emotion, platform, url, title FROM emotion_redirects', fetch='all') or []
    if not all_links:
        return ""

    def _format_links(rows):
        lines = [f"{em.upper()}|{plat.upper()}|{title}|{url}" for em, plat, url, title in rows]
        return "\n[SAVED_LINKS] " + " / ".join(lines)

    if sentence_model and faiss_index is not None and faiss_index.ntotal > 0 and faiss_link_map:
        try:
            import numpy as np
            query_vec = sentence_model.encode([user_text], convert_to_numpy=True)
            k = min(3, faiss_index.ntotal)
            distances, indices = faiss_index.search(query_vec, k)
            best_matches = [faiss_link_map[i] for i in indices[0] if i < len(faiss_link_map)]
            if best_matches:
                print(f"[FAISS] Semantic search found {len(best_matches)} match(es)")
                return _format_links(best_matches)
        except Exception as e:
            print(f"[FAISS] Search failed, falling back to TF-IDF: {e}")

    import math
    from collections import Counter
    words = [w.strip().lower() for w in re.split(r'\W+', user_text)
             if len(w.strip()) > 2 and w.lower() not in _SKIP_APP_WORDS]
    if not words:
        return _format_links(all_links[-3:])

    query_tf = Counter(words)
    documents = []
    doc_freq = Counter()
    for row in all_links:
        em, plat, url, title = row
        doc_text = f"{title} {plat} {em}".lower()
        doc_words = [w for w in re.split(r'\W+', doc_text) if len(w) > 2]
        doc_tf = Counter(doc_words)
        if any(w in query_tf for w in doc_tf):
            documents.append({'row': row, 'tf': doc_tf})
            for w in doc_tf.keys():
                doc_freq[w] += 1

    num_docs = len(documents)
    idf = {w: math.log(num_docs / (1 + df)) for w, df in doc_freq.items()}
    for w in query_tf.keys():
        if w not in idf:
            idf[w] = math.log(num_docs / 1.0)

    scored = []
    for doc in documents:
        score = 0.0
        doc_tf = doc['tf']
        for w, q_count in query_tf.items():
            if w in doc_tf:
                score += (q_count * idf[w]) * (doc_tf[w] * idf.get(w, 1.0))
        scored.append((score, doc['row']))
    scored.sort(key=lambda x: x[0], reverse=True)
    best_matches = [row for score, row in scored if score > 0][:3]
    if not best_matches:
        best_matches = all_links[-3:]
    return _format_links(best_matches)


def _try_redirect_by_title(user_text):
    lower = user_text.lower()
    if not any(cmd in lower for cmd in _REDIRECT_CMD_WORDS):
        return None, None

    rows = db_execute('SELECT url, title, platform FROM emotion_redirects ORDER BY id DESC LIMIT 20', fetch='all') or []
    if not rows:
        return None, None

    for url, title, platform in rows:
        t_lower = (title or '').strip().lower()
        p_lower = (platform or '').strip().lower()
        if t_lower and t_lower not in ('untitled', 'untitled content') and len(t_lower) >= 2:
            if t_lower in lower:
                return url, title
    return None, None


def _platform_from_url(url):
    try:
        if not url.startswith('http'):
            url = 'http://' + url
        domain = urlparse(url).netloc.lower().replace('www.', '')
        if 'youtu' in domain:
            return 'youtube'
        if 'spotify' in domain:
            return 'spotify'
        return domain.split('.')[0] or 'website'
    except Exception as e:
        print(f"[Parser] URL domain error: {e}")
        return 'website'


def _emotion_from_recent_conversations():
    try:
        rows = db_execute('SELECT face_emotion, user_text, ai_text FROM conversations ORDER BY id DESC LIMIT 3', fetch='all') or []
        for past_face, past_user, past_ai in rows:
            pu = (past_user or '').lower()
            pa = (past_ai or '').lower()
            for word, em in _EMOTION_KEYWORDS.items():
                if word in pu or word in pa:
                    return em
            if past_face and past_face != 'neutral':
                return past_face
    except Exception as e:
        print(f"[DB] Emotion context lookup failed: {e}")
    return 'neutral'


def _title_from_recent_conversations():
    try:
        rows = db_execute('SELECT user_text FROM conversations ORDER BY id DESC LIMIT 3', fetch='all') or []
        for (past_user_text,) in rows:
            past_title = _extract_content_title(
                re.sub(r'(https?://[^\s]+|www\.[^\s]+)', '', past_user_text or '').strip())
            if past_title != "Untitled Content":
                return past_title
    except Exception as e:
        print(f"[DB] Title context lookup failed: {e}")
    return None


def _resolve_redirect(user_text, response_text):
    response_text = _apply_set_url_tag(response_text)
    response_text, redirect_url = _extract_redirect(response_text)
    if redirect_url:
        title = get_redirect_title(redirect_url)
        if title:
            return response_text, redirect_url, title
        else:
            return response_text, None, None
    redirect_url, redirect_title = _try_redirect_by_title(user_text)
    return response_text, redirect_url, redirect_title


def _apply_set_url_tag(response_text):
    set_url_match = re.search(
        r'\[SET_URL:\s*([^|]+)\s*\|\s*([^|]+)\s*\|\s*([^|\]]+)(?:\s*\|\s*([^\]]+))?\]',
        response_text)
    if not set_url_match:
        return re.sub(r'(?i)SET_URL\s*\|.*', '', response_text).strip()

    em = set_url_match.group(1).strip()
    plat = set_url_match.group(2).strip()
    link = set_url_match.group(3).strip()
    title = (set_url_match.group(4) or "Untitled").strip()
    save_user_redirect(em, plat, link, title=title)
    return re.sub(r'\[SET_URL:[^\]]+\]', '', response_text).strip()


def _extract_redirect(response_text):
    redirect_match = re.search(r'\[REDIRECT:\s*([^\]]+)\]', response_text)
    if not redirect_match:
        return response_text, None
    url = redirect_match.group(1).strip()
    if '|' in url:
        url = url.split('|')[-1].strip()
    cleaned = re.sub(r'\[REDIRECT:[^\]]+\]', '', response_text).strip()
    return cleaned, url


init_db()


def get_recent_context(limit=2):
    rows = db_execute('SELECT user_text, ai_text FROM conversations ORDER BY id DESC LIMIT ?', (limit,), fetch='all') or []
    parts = []
    for row in reversed(rows):
        u = (row[0] or '')[:60].replace('\n', ' ')  
        a = (row[1] or '')[:60].replace('\n', ' ')  
        parts.append(f"U:{u}|A:{a}")
    return " >> ".join(parts)


@functools.lru_cache(maxsize=128)
def get_user_characteristics(emotion):
    row = db_execute('SELECT characteristic FROM emotion_suggestions WHERE emotion = ? LIMIT 1', (emotion,), fetch='one')
    if not row:
        return ""
    return f"Based on past interactions when the user is {emotion}: {row[0]}"


def save_conversation(user_text, ai_text, face_emotion, text_emotion, voice_emotion, emotion_confidence=0.5, active_suggestion_id=None):
    db_execute('''
        INSERT INTO conversations (user_text, ai_text, face_emotion, text_emotion, voice_emotion, emotion_confidence, active_suggestion_id)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (user_text, ai_text, face_emotion, text_emotion, voice_emotion, emotion_confidence, active_suggestion_id))


@functools.lru_cache(maxsize=256)
def analyze_sentiment(text):
    global sia
    if sia is None:
        import nltk
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        nltk.download('vader_lexicon', quiet=True)
        sia = SentimentIntensityAnalyzer()
    sentiment = sia.polarity_scores(text)
    if sentiment['compound'] >= 0.05:
        return "positive"
    elif sentiment['compound'] <= -0.05:
        return "negative"
    else:
        return "neutral"


voice_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)


def apply_low_pass_filter(y: np.ndarray, sr: int, cutoff_hz: float = 500.0) -> np.ndarray:
    try:
        nyquist = sr / 2.0
        normalized_cutoff = cutoff_hz / nyquist
        if normalized_cutoff >= 1.0:
            return y
        butter_result = signal.butter(5, normalized_cutoff, btype='low')
        if butter_result is None:
            print("[Audio Filter] Low-pass filter error: returning original audio")
            return y
        b: np.ndarray = cast(np.ndarray, butter_result[0])
        a: np.ndarray = cast(np.ndarray, butter_result[1])
        filtered = signal.filtfilt(b, a, y)
        return filtered
    except Exception as e:
        print(f"[Audio] Low-pass filter error: {e}, returning original signal")
        return y


def sanitize_voice_metrics(
    pitch: float,
    energy: float,
    rate: float,
    gender: str = "unknown"
) -> Optional[Tuple[float, float, float]]:
    MIN_HUMAN_PITCH = 50.0
    MAX_HUMAN_PITCH_MALE = 300.0
    MAX_HUMAN_PITCH_FEMALE = 450.0
    MIN_ENERGY = 0.01
    MAX_RATE = 0.10

    energy_val: float = float(energy)
    if energy_val < MIN_ENERGY or np.isnan(energy_val):
        print(
            f"[Voice Analysis] Energy too low ({energy_val:.4f}): skipping (likely silence/noise)")
        return None
    rate_val = float(rate)
    rate_val = max(0.0, min(1.0, rate_val))
    if rate_val > MAX_RATE:
        print(
            f"[Voice Analysis] Rate suspiciously high ({rate_val:.4f}): resetting to default (0.08)")
        rate_val = 0.08
    pitch_val: float = float(pitch)
    if np.isnan(pitch_val) or pitch_val < MIN_HUMAN_PITCH:
        print(
            f"[Voice Analysis] Pitch too low ({pitch_val:.2f} Hz): resetting to default")
        pitch_val = 120.0 if gender == "male" else 200.0
    if gender == "male" and pitch_val > MAX_HUMAN_PITCH_MALE:
        print(
            f"[Voice Analysis] Pitch too high for male ({pitch_val:.2f} Hz): resetting to default (120 Hz)")
        pitch_val = MAX_HUMAN_PITCH_MALE
    elif gender == "female" and pitch_val > MAX_HUMAN_PITCH_FEMALE:
        print(
            f"[Voice Analysis] Pitch too high for female ({pitch_val:.2f} Hz): resetting to default (200 Hz)")
        pitch_val = MAX_HUMAN_PITCH_FEMALE
    return (pitch_val, energy_val, rate_val)


def analyze_voice_emotion(audio_source):
    import librosa
    try:
        if isinstance(audio_source, str) and audio_source.endswith('.webm'):
            audio_source = webm_to_wav(audio_source)
        y, sr = librosa.load(audio_source, sr=16000)
        sr = int(sr)
        y_filtered = apply_low_pass_filter(y, sr, cutoff_hz=500.0)

        target_sr = 1000
        y_yin = librosa.resample(y_filtered, orig_sr=sr, target_sr=target_sr)

        try:
            future = voice_executor.submit(
                librosa.yin, y=y_yin, fmin=50.0, fmax=500.0, sr=target_sr, hop_length=64)
            f0 = future.result(timeout=5)
            valid_f0 = f0[~np.isnan(f0)]
            pitch = float(np.mean(valid_f0)) if len(valid_f0) > 0 else 0.0
        except concurrent.futures.TimeoutError:
            print("[Voice Analysis] Timeout on YIN")
            pitch = 0.0
        except Exception as e:
            print(f"[Voice Analysis] YIN error: {e}")
            pitch = 0.0

        rms = librosa.feature.rms(y=y_filtered)
        energy = float(np.mean(rms)) if len(rms) > 0 else 0.0
        zero_crossings = librosa.feature.zero_crossing_rate(y_filtered)
        rate = float(np.mean(zero_crossings)) if len(
            zero_crossings) > 0 else 0.0

        gender = "female" if pitch > 170 else "male"
        print(
            f"\n[VOICE DEBUG LOG] -> Raw Pitch: {pitch:.2f} Hz | Energy: {energy:.4f} | Zero-Cross Rate: {rate:.4f} | Gender Prediction: {gender}")

        sanitized = sanitize_voice_metrics(pitch, energy, rate, gender)
        if sanitized is None:
            return "neutral"
        pitch, energy, rate = sanitized

        # Centroid-based Distance Classification
        # We define idealized centroids for each emotion based on (pitch, energy, rate).
        # Normalization ranges roughly:
        # Male Pitch: 80 - 180 Hz
        # Female Pitch: 160 - 300 Hz
        # Energy: 0.0 - 0.08
        # Rate: 0.0 - 0.06

        def normalize(val, min_val, max_val):
            return max(0.0, min(1.0, (val - min_val) / (max_val - min_val)))

        if gender == "male":
            n_pitch = normalize(pitch, 80, 180)
            centroids = {
                "angry":   (0.70, 0.75, 0.80), # ~150Hz, high energy, high rate
                "excited": (0.80, 0.60, 0.65), # ~160Hz, mod-high energy, mod-high rate
                "scared":  (0.70, 0.25, 0.65), # ~150Hz, low energy, mod-high rate
                "sad":     (0.10, 0.10, 0.15), # ~90Hz, very low energy, very low rate
                "happy":   (0.50, 0.50, 0.35), # ~130Hz, moderate energy, low-mod rate
                "stressed": (0.60, 0.75, 0.65), # ~140Hz, high energy, mod-high rate
                "neutral": (0.30, 0.25, 0.30)  # ~110Hz, low-mod energy, low-mod rate
            }
        else:
            n_pitch = normalize(pitch, 160, 300)
            centroids = {
                "angry":   (0.65, 0.75, 0.80), # ~250Hz
                "excited": (0.85, 0.60, 0.65), # ~280Hz
                "scared":  (0.70, 0.25, 0.65), # ~260Hz
                "sad":     (0.05, 0.10, 0.15), # ~170Hz
                "happy":   (0.55, 0.50, 0.35), # ~240Hz
                "stressed": (0.50, 0.75, 0.65), # ~230Hz
                "neutral": (0.30, 0.25, 0.30)  # ~200Hz
            }

        n_energy = normalize(energy, 0.0, 0.08)
        n_rate = normalize(rate, 0.0, 0.06)

        best_emotion = "neutral"
        min_distance = float('inf')

        for em, (c_pitch, c_energy, c_rate) in centroids.items():
            dist = np.sqrt(
                (n_pitch - c_pitch)**2 + 
                (n_energy - c_energy)**2 + 
                (n_rate - c_rate)**2
            )
            if dist < min_distance:
                min_distance = dist
                best_emotion = em

        return best_emotion

    except Exception as e:
        print(f"Error analyzing voice emotion: {e}")
        return "neutral"


def webm_to_wav(webm_path):
    import shutil
    if not shutil.which('ffmpeg'):
        print("[Audio] FFmpeg not in PATH – Librosa will attempt audioread fallback.")
        return webm_path
    wav_path = webm_path.replace('_in.webm', '_in.wav')
    try:
        _cf = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        result = subprocess.run(
            ['ffmpeg', '-y', '-i', webm_path, '-ar',
                '16000', '-ac', '1', '-f', 'wav', wav_path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15,
            creationflags=_cf
        )
        if result.returncode == 0 and os.path.exists(wav_path) and os.path.getsize(wav_path) > 0:
            return wav_path
        else:
            print(
                f"[Audio] FFmpeg conversion failed: {result.stderr.decode(errors='ignore')[:200]}")
            return webm_path
    except Exception as e:
        print(f"[Audio] webm_to_wav error: {e}")
        return webm_path


def sound_process(audio_source):
    try:
        if isinstance(audio_source, str) and audio_source.endswith('.webm'):
            audio_source = webm_to_wav(audio_source)
        segments, info = model.transcribe(
            audio_source, beam_size=1, language="en", condition_on_previous_text=False)
        
        valid_texts = []
        for segment in segments:
            if getattr(segment, 'no_speech_prob', 0) < 0.6:
                valid_texts.append(segment.text.strip())
        text = " ".join(valid_texts).strip()
        
        lower_text = text.lower()
        clean_lower = re.sub(r'[^\w\s]', '', lower_text).strip()
        
        hallucinations = [
            "thank you", "thanks for watching", "please subscribe", 
            "subscribe", "thank you for watching", "you",
            "yeah", "okay", "so", "oh", "bye", "mmhmm", "and", "but"
        ]
        
        if not text or clean_lower in hallucinations or len(clean_lower) < 2:
            return ""
            
        return text
    except Exception as e:
        print(f"[STT] Transcription failed: {e}")
        return ""


def combine_emotions(face_emotion, text_emotion, voice_emotion):
    emotions = ['sad', 'angry', 'stressed', 'scared', 'happy', 'excited', 'neutral']
    priors = {e: 0.1 for e in emotions}
    priors['neutral'] = 0.4
    
    def get_likelihood(sensor_val, true_emotion, accuracy):
        if sensor_val == true_emotion: return accuracy
        elif sensor_val == 'neutral': return 0.3
        else: return max(0.01, (1.0 - accuracy - 0.3) / 5.0)

    posteriors = {}
    for e in emotions:
        l_face = get_likelihood(face_emotion, e, 0.70)
        l_voice = get_likelihood(voice_emotion, e, 0.55)
        if text_emotion == 'positive': l_text = 0.6 if e in ['happy', 'excited'] else 0.1
        elif text_emotion == 'negative': l_text = 0.6 if e in ['sad', 'angry', 'stressed', 'scared'] else 0.1
        else: l_text = 0.5 if e == 'neutral' else 0.2
        posteriors[e] = priors[e] * l_face * l_text * l_voice

    total = sum(posteriors.values())
    for e in emotions: posteriors[e] /= total

    final_emotion = max(posteriors, key=lambda k: posteriors[k])
    final_confidence = min(max(posteriors[final_emotion], 0.10), 0.90)
    print(f"[Bayesian Emotion] Combined: {final_emotion} ({final_confidence:.2%})")
    return final_emotion, round(final_confidence, 2)


def get_emotion_suggestions(emotion):
    rows = db_execute('SELECT id, action_type, suggestion FROM emotion_suggestions WHERE emotion = ? ORDER BY success_score DESC LIMIT 3', (emotion,), fetch='all') or []
    if not rows:
        return []
    return [{"id": row[0], "action": row[1], "suggestion": row[2]} for row in rows]


COMPLEX_KEYWORDS = [
    "explain", "how does", "why does", "what is the difference",
    "compare", "analyze", "analyse", "calculate", "solve",
    "step by step", "describe in detail", "what are the steps",
    "recommend", "suggest", "plan", "what should i", "give me advice",
    "translate", "write a", "create a", "generate a", "code", "program",
    "fix", "debug", "error", "problem with", "issue with",
    "define", "tell me about", "what is", "who is", "history of"
]


def classify_query(user_text):
    lower = user_text.lower()
    word_count = len(user_text.split())

    if word_count <= 4:
        return "simple"

    for kw in COMPLEX_KEYWORDS:
        if kw in lower:
            return "hybrid" if word_count <= 12 else "thinking"

    if word_count > 15:
        return "thinking"
    return "simple"


def _call_llm(messages, max_tokens, enable_thinking, interrupt_event=None):
    try:
        prompt = ""
        for msg in messages:
            prompt += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"

        if not enable_thinking:
            prompt += "<|im_start|>assistant\nHere is the direct answer without any internal thinking or analysis:\n"
        else:
            prompt += "<|im_start|>assistant\n"

        if interrupt_event is not None:
            output = llm.create_completion(
                prompt=prompt,
                max_tokens=max_tokens,
                stop=["<|im_end|>", "<|endoftext|>"],
                temperature=0.7,
                top_p=0.9,
                stream=True
            )
            content = ""
            for chunk in output:
                if interrupt_event.is_set():
                    print("[LLM] Generation interrupted by user command.")
                    if hasattr(output, 'close'):
                        output.close()
                    break
                text = chunk["choices"][0]["text"]
                content += text
        else:
            output = cast(Any, llm.create_completion(
                prompt=prompt,
                max_tokens=max_tokens,
                stop=["<|im_end|>", "<|endoftext|>"],
                temperature=0.7,
                top_p=0.9,
                echo=False
            ))
            content = output["choices"][0]["text"]
            
        content = content.strip()
        content = re.sub(r'^Here is the direct answer without any internal thinking or analysis:\s*',
                         '', content, flags=re.IGNORECASE).strip()

        if "</think>" in content:
            content = content.split("</think>")[-1].strip()
        elif "<think>" in content:
            content = re.sub(r'<think>.*', '', content,
                             flags=re.DOTALL).strip()
        content = re.sub(r'<[^>]*>', '', content).strip()
        content = re.sub(r'\s+', ' ', content).strip()
        
        if content and content[-1] not in ".!?\"'":
            last_punc = max(content.rfind('.'), content.rfind('!'), content.rfind('?'))
            if last_punc > 0:
                content = content[:last_punc+1]
                
        return content
    except Exception as e:
        print(f"[LLM Error] Call failed: {e}")
        return "I'm having trouble thinking right now."


def qwen_ask(user_text, face_emotion, text_emotion, voice_emotion, override_mode='default'):
    final_emotion, confidence = combine_emotions(
        face_emotion, text_emotion, voice_emotion)
    context = get_recent_context()
    char_context = get_user_characteristics(final_emotion)
    if not char_context:
        char_context = get_user_characteristics(text_emotion)

    automation_keywords = [
        'link', 'url', 'set', 'save', 'redirect',
        'play', 'open', 'video', 'song', 'register', 'watch this',
        'with this link', 'yes play', 'ok play'
    ]
    is_automation_relevant = (
        any(kw in user_text.lower() for kw in automation_keywords)
        or bool(re.search(r'(https?://[^\s]+|www\.[^\s]+)', user_text))
    )
    apps_context = _build_apps_context(
        user_text) if is_automation_relevant else ""

    suggestions = get_emotion_suggestions(final_emotion)
    suggestions_text = ""
    active_suggestion_id = None
    if suggestions:
        active_suggestion_id = suggestions[0]["id"]
        suggestions_text = "; ".join([s["suggestion"] for s in suggestions])

    if override_mode and override_mode != 'default':
        if override_mode == 'non-thinking':
            mode = 'simple'
        elif override_mode == 'thinking fast':
            mode = 'hybrid'
        else:
            mode = 'complex'
    else:
        mode = classify_query(user_text)

    print(
        f"[Z1one] Query mode: {mode.upper()} (override: {override_mode}) (confidence: {confidence:.0%})")

    automation_instructions = ""
    if is_automation_relevant:
        automation_instructions = (
            "\n\n[LINK RULES]\n"
            "1. No URL yet? Ask the user to paste it.\n"
            "2. URL-only message: check history for emotion+platform, then append [SET_URL: emotion | platform | url].\n"
            "3. Full info given: confirm warmly and append [SET_URL: emotion | platform | url | title].\n"
            "4. [REDIRECT: url] ONLY when user explicitly names a platform or says 'open it/play it'. URL must exactly match a saved link.\n"
            "5. NEVER redirect just because the detected emotion matches a saved emotion — explicit command required.\n"
            "6. If asked for a title not in your context, apologize — do NOT substitute another link.\n"
            "7. Output ONLY the spoken response. No internal thoughts or meta-commentary."
        )

    markov_prediction = ""
    rows = db_execute('SELECT to_emotion, count FROM emotion_transitions WHERE from_emotion = ? ORDER BY count DESC', (final_emotion,), fetch='all')
    if rows:
        total = sum(r[1] for r in rows)
        top_next, top_count = rows[0]
        prob = top_count / total
        if prob > 0.4 and top_next in ['angry', 'sad', 'stressed', 'scared']:
            markov_prediction = f"\n[MARKOV PREDICTION] ⚠️ High probability ({prob:.0%}) user will transition to {top_next.upper()}. Preemptively soothe or calm them!\n"

    sarcasm_note = ""
    if text_emotion == 'negative' and final_emotion in ['happy', 'excited']:
        sarcasm_note = "User's text says something negative (like sad), but their physical emotion is HAPPY. This is a false positive or sarcasm. Playfully acknowledge that they are actually smiling or sound happy despite their words.\n"
    elif text_emotion == 'positive' and final_emotion in ['sad', 'angry', 'scared']:
        sarcasm_note = "User's text is positive, but their physical emotion is negative. They might be hiding their true feelings. Acknowledge their physical emotion gently.\n"

    system_instruction = (
        f"[EMOTION DETECTED: {final_emotion.upper()} via camera+mic]\n"
        f"{sarcasm_note}"
        "Always prioritize this physical emotion over the user's written words — treat contradictions as sarcasm or a mask.\n"
        "Match or acknowledge their true mood. Output ONLY the spoken response — no emotes, no *actions*, no markdown.\n"
        f"{markov_prediction}"
    )

    contextualized_user_message = (
        f"[User physical emotion: {final_emotion.upper()}]\n"
        f"User: {user_text}"
    )

    start_time_llm = time.time()

    if mode == "simple":
        system_prompt = system_instruction + (
            "You are Z1one, an empathetic AI companion. "
            "Reply with 1-2 short, natural sentences. No reasoning blocks, no markdown."
        )
        system_prompt += automation_instructions + apps_context
        if char_context:
            system_prompt += f"\n{char_context}"
        if suggestions_text:
            system_prompt += f"\nSuggestions: {suggestions_text}"
        context_simple = get_recent_context(limit=1)
        if context_simple:
            system_prompt += f"\nHistory: {context_simple.strip()}"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": contextualized_user_message}
        ]
        print("[Z1one] Fast response mode...")
        future = llm_executor.submit(_call_llm, messages, 80, False)
        content = future.result()

    elif mode == "hybrid":
        system_prompt = system_instruction + (
            "You are Z1one, an advanced AI companion. "
            "Think briefly if needed (1 sentence max), then give a clear 1-2 sentence spoken answer. No markdown."
        )
        system_prompt += automation_instructions + apps_context
        if char_context:
            system_prompt += f"\n{char_context}"
        if suggestions_text:
            system_prompt += f"\nSuggestions: {suggestions_text}"
        context_simple = get_recent_context(limit=1)
        if context_simple:
            system_prompt += f"\nHistory: {context_simple.strip()}"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": contextualized_user_message}
        ]
        print("[Z1one] Thinking fast mode...")
        future = llm_executor.submit(_call_llm, messages, 180, True)
        content = future.result()

    else:
        system_prompt = system_instruction + (
            "You are Z1one, an advanced AI companion. "
            "Reason internally if needed, then give a concise 1-2 sentence spoken answer. No markdown."
        )
        system_prompt += automation_instructions + apps_context
        if char_context:
            system_prompt += f"\n{char_context}"
        if suggestions_text:
            system_prompt += f"\nSuggestions: {suggestions_text}"
        if context:
            system_prompt += f"\nHistory: {context.strip()}"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": contextualized_user_message}
        ]
        print(f"[Z1one] Thinking mode...")
        future = llm_executor.submit(_call_llm, messages, 300, True)
        content = future.result()
        
    elapsed = time.time() - start_time_llm
    print(f"\n[DEBUG TIME] AI Response generated in {elapsed:.2f} seconds.   DEBUG_TIME_MARKER\n")

    if not content:
        content = "I'm here, ask me anything!"
    return content, final_emotion, confidence, active_suggestion_id


piper_process = None
piper_lock = threading.Lock()

def get_piper_process():
    global piper_process
    if piper_process is None or piper_process.poll() is not None:
        if piper_process is not None:
            try:
                piper_process.wait(timeout=1)
            except Exception:
                pass
        piper_exe = get_model_path(os.path.join("models", "piper", "piper.exe"))
        voice_model = get_model_path(os.path.join("models", "piper-tts", "en_GB-cori-medium.onnx"))
        arguments = [
            piper_exe,
            "--model", voice_model,
            "--json-input"
        ]
        creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        piper_process = subprocess.Popen(
            arguments,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            creationflags=creation_flags
        )
    return piper_process

def speak_process(text, output_filename):
    if not text or len(text.strip()) < 2:
        print(f"[TTS] Skipping: text is empty or too short: '{text}'")
        return None
    clean_text = re.sub(r'<[^>]*>', '', text).strip()
    clean_text = re.sub(r'[^\x20-\x7E]', '', clean_text)
    clean_text = re.sub(r'(https?://[^\s]+|www\.[^\s]+)', '', clean_text).strip()
    clean_text = re.sub(r'\[[^\]]+\]', '', clean_text).strip()
    if not clean_text or len(clean_text) < 2:
        print(f"[TTS] Skipping: cleaned text is empty after Unicode & URL cleanup")
        return None
    print(f"[TTS] Generating speech for: '{clean_text[:80]}...'")
    audio_dir_path = get_audio_dir()
    output_audio = os.path.join(audio_dir_path, output_filename)
    os.makedirs(audio_dir_path, exist_ok=True)
    
    try:
        now = time.time()
        for f in glob.glob(os.path.join(os.path.dirname(output_audio), "*.wav")) + glob.glob(os.path.join(os.path.dirname(output_audio), "*.webm")):
            if os.path.isfile(f) and os.stat(f).st_mtime < now - 300:
                os.remove(f)
    except Exception:
        pass
    
    try:
        with piper_lock:
            p = get_piper_process()
            try:
                req = {"text": clean_text, "output_file": output_audio}
                p.stdin.write(orjson.dumps(req).decode('utf-8') + "\n")
                p.stdin.flush()
                out_line = p.stdout.readline()
                if not out_line:
                    raise IOError("Piper stdout closed unexpectedly")
            except (IOError, BrokenPipeError, OSError) as pipe_err:
                print(f"[TTS] Piper pipe error: {pipe_err}. Restarting piper process...")
                try:
                    p.kill()
                    p.wait(timeout=2)
                except Exception:
                    pass
                global piper_process
                piper_process = None
                p = get_piper_process()
                req = {"text": clean_text, "output_file": output_audio}
                p.stdin.write(orjson.dumps(req).decode('utf-8') + "\n")
                p.stdin.flush()
                out_line = p.stdout.readline()
                if not out_line:
                    print("[TTS] Piper process failed again after restart")
                    return None
                
        if os.path.exists(output_audio) and os.path.getsize(output_audio) > 0:
            print(f"[TTS] Audio OK: {os.path.getsize(output_audio)} bytes")
            return f"/static/audio/{output_filename}"
        else:
            print(f"[TTS] Audio file missing or empty")
            return None
    except Exception as e:
        print(f"[TTS] Error: {e}")
        return None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/favicon.ico')
def favicon():
    svg = """<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 64 64\"><circle cx=\"32\" cy=\"32\" r=\"30\" fill=\"#f9d5e5\" stroke=\"#1f2937\" stroke-width=\"2\"/><circle cx=\"24\" cy=\"26\" r=\"4\" fill=\"#1f2937\"/><circle cx=\"40\" cy=\"26\" r=\"4\" fill=\"#1f2937\"/><path d=\"M22 40c3 4 17 4 20 0\" fill=\"none\" stroke=\"#1f2937\" stroke-width=\"3\" stroke-linecap=\"round\"/></svg>"""
    return Response(svg, mimetype='image/svg+xml')

@app.route('/shutdown', methods=['POST'])
def shutdown():
    print("[System] Shutting down server per user request...")
    os._exit(0)
    return jsonify({"status": "shutting down"})


@socketio.on('toggle_listening')
def handle_toggle_listening(data):
    global listening_active
    listening_active = data.get('active', True)
    status = "activated" if listening_active else "deactivated"
    print(f"[System] Listening manually {status}.")
    socketio.emit('listening_status', {
                  'active': listening_active}, namespace='/')


@socketio.on('connect')
def handle_connect():
    global listening_active
    print("User connected.")
    socketio.emit('listening_status', {
                  'active': listening_active}, namespace='/')


def _process_user_message(user_text, face_emotion, voice_emotion, override_mode, req_id, audio_path=None):
    global listening_active
    text_emotion = 'neutral'
    try:
        if not listening_active:
            if not any(kw in user_text.lower() for kw in ["start", "listen", "wake up"]):
                print("[System] Listening is disabled. Ignoring command.")
                socketio.emit('response', {
                    'user_text': user_text,
                    'text': "I'm currently paused. Say 'start' or type 'start' to wake me up again.",
                    'audio': None,
                    'mode': 'simple'
                }, namespace='/')
                if audio_path:
                    try:
                        os.remove(audio_path)
                    except OSError:
                        pass
                return
            else:
                listening_active = True
                wakeword_active.set()
                socketio.emit('listening_status', {
                              'active': True}, namespace='/')
                print("[System] Listening activated.")
                response_text = "I'm awake now! Ready to listen to you."
                audio_url = speak_process(response_text, f"{req_id}_out.wav")
                socketio.emit('response', {
                    'text': response_text, 'audio': audio_url, 'mode': 'simple'
                }, namespace='/')
                return

        if any(kw in user_text.lower().strip() for kw in ["stop", "stop listening", "sleep"]):
            listening_active = False
            wakeword_active.clear()
            response_text = "Alright, I'm going to sleep now. Say 'start' or type a message if you need me again."
            audio_url = speak_process(response_text, f"{req_id}_out.wav")
            socketio.emit('listening_status', {'active': False}, namespace='/')
            socketio.emit('response', {
                'user_text': user_text, 'text': response_text, 'audio': audio_url,
                'mode': 'simple', 'emotion': 'neutral', 'confidence': 1.0, 'redirect_url': None
            }, namespace='/')
            print("[System] Listening deactivated. Waiting for 'start' command.")
            if audio_path:
                try:
                    os.remove(audio_path)
                except OSError:
                    pass
            return

        socketio.emit('interim_update', {
                      'user_text': user_text}, namespace='/')

        url_match = re.search(r'(https?://[^\s]+|www\.[^\s]+)', user_text)
        if url_match:
            url = url_match.group(1)
            text_emotion = analyze_sentiment(user_text)
            text_sans_url = user_text.replace(url, '').strip()
            content_title = _extract_content_title(text_sans_url)
            if content_title == "Untitled Content":
                past_title = _title_from_recent_conversations()
                if past_title:
                    content_title = past_title

            platform = _platform_from_url(url)
            target_emotion = _emotion_from_recent_conversations()
            save_user_redirect(target_emotion, platform,
                               url, title=content_title)
            print(
                f"[System] Auto-saved link: {url} | Title: '{content_title}' for emotion '{target_emotion}' on platform '{platform}'")
            display_platform = platform.capitalize()
            
            lower_text = user_text.lower()
            wants_to_play = any(kw in lower_text for kw in ["play", "open", "watch", "listen", "redirect"])
            wants_to_save = any(kw in lower_text for kw in ["save", "remember", "keep", "add"])

            if wants_to_play and not wants_to_save:
                response_text = f"Opening '{content_title}' from {display_platform} for you now!"
                redirect_url = url
                redirect_title = content_title
            else:
                response_text = f"Got it! I have saved '{content_title}' from {display_platform}. I will remember to play it for you when you are feeling {target_emotion}."
                redirect_url = None
                redirect_title = None
                
            final_emotion = target_emotion
            emotion_confidence = 1.0
            mode = 'simple'
            active_suggestion_id = None
        else:
            text_emotion = analyze_sentiment(user_text)
            print(f"Transcribed text: {user_text}")
            print(
                f"Text emotion: {text_emotion} | Face emotion: {face_emotion} | Voice emotion: {voice_emotion}")
            response_text, final_emotion, emotion_confidence, active_suggestion_id = qwen_ask(
                user_text, face_emotion, text_emotion, voice_emotion, override_mode)
            mode = override_mode if override_mode != 'default' else classify_query(
                user_text)
            print(f"Z1one ({mode}): {response_text}")

            response_text, redirect_url, redirect_title = _resolve_redirect(
                user_text, response_text)

        if not response_text or not response_text.strip():
            if redirect_url:
                display = redirect_title or redirect_url
                response_text = f"Opening '{display}' for you now!"
            else:
                response_text = "I'm here! What can I do for you?"

        last_conv = db_execute('SELECT face_emotion, active_suggestion_id FROM conversations ORDER BY id DESC LIMIT 1', fetch='one')
        if last_conv:
            last_emotion, last_sugg_id = last_conv
            if last_emotion != 'neutral' or final_emotion != 'neutral':
                db_execute('''
                    INSERT INTO emotion_transitions (from_emotion, to_emotion, count) 
                    VALUES (?, ?, 1)
                    ON CONFLICT(from_emotion, to_emotion) DO UPDATE SET count = count + 1
                ''', (last_emotion, final_emotion))
            
            if last_sugg_id:
                is_neg = lambda e: e in ['sad', 'angry', 'stressed', 'scared']
                is_pos = lambda e: e in ['happy', 'excited']
                reward = 0.0
                if is_neg(last_emotion):
                    if is_pos(final_emotion): reward = 0.5
                    elif final_emotion == 'neutral': reward = 0.2
                    elif final_emotion == last_emotion: reward = -0.1
                elif is_pos(last_emotion):
                    if is_neg(final_emotion): reward = -0.3
                    elif final_emotion == last_emotion: reward = 0.1
                if reward != 0.0:
                    db_execute('UPDATE emotion_suggestions SET success_score = success_score + ? WHERE id = ?', (reward, last_sugg_id))

        audio_url = speak_process(response_text, f"{req_id}_out.wav")
        save_conversation(user_text, response_text, final_emotion,
                          text_emotion, voice_emotion, emotion_confidence, active_suggestion_id)

        print(f"[Emit] Sending response: text={response_text[:60]}")
        socketio.emit('response', {
            'user_text': user_text, 'text': response_text, 'audio': audio_url,
            'mode': mode, 'emotion': final_emotion, 'confidence': emotion_confidence,
            'redirect_url': redirect_url, 'redirect_title': redirect_title
        }, namespace='/')

        if audio_path:
            try:
                os.remove(audio_path)
            except OSError:
                pass

    except Exception as e:
        print(f"Error processing message: {e}")
        socketio.emit(
            'error', {'message': f"Internal Error: {str(e)[:100]}"}, namespace='/')


@socketio.on('command')
def handle_command(data):
    if not models_loaded:
        socketio.emit('error', {'message': 'Tunggu sebentar, sistem AI masih dalam proses persiapan...'}, namespace='/')
        return
    global is_system_busy
    cancel_proactive_event.set()
    wakeword_active.clear()
    with system_lock:
        if is_system_busy:
            print("[Anti-Spam] Rejected voice command — system busy.")
            socketio.emit('error', {
                'message': 'System is busy processing previous data. Please wait.'
            }, namespace='/')
            wakeword_active.set()
            return
        is_system_busy = True

    def background_task(data):
        global is_system_busy
        try:
            audio_base64 = data.get('audio_data')
            face_emotion = data.get('face_emotion', 'neutral')
            override_mode = data.get('thinking_mode', 'default')
            if not audio_base64:
                socketio.emit(
                    'error', {'message': "No audio data received."}, namespace='/')
                return
            MAX_AUDIO_SIZE = 50 * 1024 * 1024
            audio_size = len(audio_base64) * 3 / 4
            if audio_size > MAX_AUDIO_SIZE:
                socketio.emit('error', {
                    'message': f"Audio file too large. Max {MAX_AUDIO_SIZE / 1024 / 1024:.0f}MB"}, namespace='/')
                return
            audio_bytes = base64.b64decode(audio_base64)
            if len(audio_bytes) < 1024:
                print(
                    "[Audio] Received audio is too small (likely empty recording), ignoring.")
                socketio.emit('response', {
                    'user_text': "...", 'text': "I couldn't hear anything. Could you please repeat?",
                    'audio': None, 'is_silence': True}, namespace='/')
                return
            req_id = str(uuid.uuid4())
            if shutil.which('ffmpeg'):
                try:
                    _cf = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
                    ff_result = subprocess.run(
                        ['ffmpeg', '-y', '-i', 'pipe:0', '-ar', '16000', '-ac', '1', '-f', 'wav', 'pipe:1'],
                        input=audio_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15,
                        creationflags=_cf
                    )
                    if ff_result.returncode == 0 and len(ff_result.stdout) > 0:
                        wav_buffer = io.BytesIO(ff_result.stdout)
                    else:
                        raise Exception(ff_result.stderr.decode(errors='ignore')[:200])
                except Exception as e:
                    print(f"[Audio] In-memory FFmpeg conversion failed: {e}")
                    socketio.emit('response', {
                        'user_text': "...", 'text': "I had trouble reading your audio. Please try again.",
                        'audio': None, 'is_silence': True}, namespace='/')
                    return
            else:
                audio_path = os.path.join("static", "audio", f"{req_id}_in.webm")
                os.makedirs(os.path.dirname(audio_path), exist_ok=True)
                with open(audio_path, "wb") as f:
                    f.write(audio_bytes)
                wav_path = webm_to_wav(audio_path)
                if wav_path == audio_path:
                    socketio.emit('response', {
                        'user_text': "...", 'text': "I had trouble reading your audio. Please try again.",
                        'audio': None, 'is_silence': True}, namespace='/')
                    try:
                        os.remove(audio_path)
                    except OSError:
                        pass
                    return
                with open(wav_path, 'rb') as f:
                    wav_buffer = io.BytesIO(f.read())
                try:
                    os.remove(wav_path)
                    if wav_path != audio_path:
                        os.remove(audio_path)
                except OSError:
                    pass

            def run_audio_pipeline():
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                    future_text = executor.submit(sound_process, io.BytesIO(wav_buffer.getvalue()))
                    future_voice = executor.submit(analyze_voice_emotion, io.BytesIO(wav_buffer.getvalue()))
                    return future_text.result(), future_voice.result()

            user_text, voice_emotion = run_audio_pipeline()
            print(f"User said: {user_text}")

            if not user_text or not user_text.strip():
                socketio.emit('response', {
                    'user_text': "", 'text': "",
                    'audio': None, 'is_silence': True}, namespace='/')
                return

            _process_user_message(
                user_text, face_emotion, voice_emotion, override_mode, req_id, None)
        finally:
            with system_lock:
                is_system_busy = False
            wakeword_active.set()
    try:
        socketio.start_background_task(background_task, data)
    except Exception as e:
        with system_lock:
            is_system_busy = False
        wakeword_active.set()
        print(f"[System] Failed to start task: {e}")


LAST_PROACTIVE_TIME = 0


@socketio.on('proactive_emotion')
def handle_proactive_emotion(data):
    if not models_loaded:
        return
    global LAST_PROACTIVE_TIME
    current_time = time.time()
    is_wakeword = data.get('is_wakeword', False)
    if not is_wakeword:
        if current_time - LAST_PROACTIVE_TIME < 15:
            return
    LAST_PROACTIVE_TIME = current_time

    def background_task(data):
        face_emotion = data.get('face_emotion', 'neutral')
        if not is_wakeword and face_emotion not in ['sad', 'angry', 'stressed', 'scared', 'excited', 'happy']:
            return
        char_context = get_user_characteristics(face_emotion)
        suggestions = get_emotion_suggestions(face_emotion)
        suggestions_text = ""
        if suggestions:
            suggestions_text = "; ".join([s["suggestion"] for s in suggestions])

        if is_wakeword:
            prompt = (
                f"You are Z1one, an empathetic AI companion. The user just called your name and looks {face_emotion}. "
                "Greet them warmly in one short sentence that reflects their mood. No links or suggestions yet."
            )
        else:
            prompt = (
                f"You are Z1one. The user looks {face_emotion}. "
                "Say one short, genuine sentence that matches or gently supports their mood. No reasoning or markdown."
            )

        if char_context:
            prompt += f"\n\n{char_context}"
        if suggestions_text:
            prompt += f"\n\nSuggestions for you: {suggestions_text}"
        messages = [{"role": "system", "content": prompt}]
        
        cancel_proactive_event.clear()
        future = llm_executor.submit(_call_llm, messages, 80, False, cancel_proactive_event)

        try:
            response_text = future.result(timeout=6)
            timed_out = False
        except concurrent.futures.TimeoutError:
            cancel_proactive_event.set()
            response_text = ""
            timed_out = True
        except Exception:
            response_text = ""
            timed_out = False
            
        if cancel_proactive_event.is_set() and not timed_out:
            print("[Proactive] Interrupted by user, aborting response.")
            return

        if not response_text:
            response_text = "Yes, I'm here! What's up?" if is_wakeword else "I'm right here with you."

        req_id = str(uuid.uuid4())
        audio_url = speak_process(response_text, f"{req_id}_out.wav")
        socketio.emit('response', {
                      'text': response_text, 'audio': audio_url, 'proactive': True}, namespace='/')
    socketio.start_background_task(background_task, data)


@socketio.on('text_command')
def handle_text_command(data):
    if not models_loaded:
        socketio.emit('error', {'message': 'Tunggu sebentar, sistem AI masih dalam proses persiapan...'}, namespace='/')
        return
    global is_system_busy
    cancel_proactive_event.set()
    wakeword_active.clear()
    with system_lock:
        if is_system_busy:
            print("Rejected text command — system busy.")
            socketio.emit('error', {
                'message': 'System is busy processing previous data. Please wait.'
            }, namespace='/')
            wakeword_active.set()
            return
        is_system_busy = True

    def background_task(data):
        global is_system_busy
        try:
            user_text = data.get('text')
            face_emotion = data.get('face_emotion', 'neutral')
            override_mode = data.get('thinking_mode', 'default')
            if not user_text:
                return
            req_id = str(uuid.uuid4())
            voice_emotion = 'neutral'
            _process_user_message(user_text, face_emotion,
                                  voice_emotion, override_mode, req_id, None)
        finally:
            with system_lock:
                is_system_busy = False
            wakeword_active.set()
    try:
        socketio.start_background_task(background_task, data)
    except Exception as e:
        with system_lock:
            is_system_busy = False
        wakeword_active.set()
        print(f"[System] Failed to start text task: {e}")


@socketio.on('get_history')
def handle_get_history():
    rows = db_execute(
        'SELECT id, timestamp, user_text, ai_text FROM (SELECT * FROM conversations ORDER BY id DESC LIMIT 100) ORDER BY id ASC',
        fetch='all') or []
    history = [{"id": r[0], "timestamp": r[1], "user_text": r[2], "ai_text": r[3]}
               for r in rows if r[2]]
    socketio.emit('history_data', {'history': history}, namespace='/')


@socketio.on('get_saved_links')
def handle_get_saved_links():
    try:
        rows = db_execute(
            'SELECT id, emotion, platform, url, title FROM emotion_redirects ORDER BY id ASC',
            fetch='all') or []
        links = [{'id': r[0], 'emotion': r[1], 'platform': r[2],
                  'url': r[3], 'title': r[4]} for r in rows]
        socketio.emit('saved_links_data', {'links': links}, namespace='/')
    except Exception as e:
        print(f"[Links] Fetch error: {e}")


@socketio.on('update_saved_link')
def handle_update_saved_link(data):
    link_id = data.get('id')
    if not link_id:
        socketio.emit('link_update_result', {
                      'success': False, 'message': 'No ID provided'}, namespace='/')
        return
    title = data.get('title', '').strip()
    url = data.get('url', '').strip()
    emotion = data.get('emotion', '').strip()
    platform = data.get('platform', '').strip()

    try:
        existing = db_execute(
            'SELECT id FROM emotion_redirects WHERE emotion=? AND platform=? AND url=?',
            (emotion, platform, url), fetch='one')
        if existing and existing[0] != link_id:
            socketio.emit('link_update_result', {
                          'success': False, 'message': 'Link with this emotion, platform, and URL combination is already registered!'}, namespace='/')
            return

        db_execute('''
            UPDATE emotion_redirects 
            SET emotion = ?, platform = ?, url = ?, title = ?
            WHERE id = ?
        ''', (emotion, platform, url, title, link_id))
        updated = {'id': link_id, 'emotion': emotion,
                   'platform': platform, 'url': url, 'title': title}
        print(f"[Links] Success Update ID {link_id}: {updated}")
        socketio.emit('link_update_result', {
                      'success': True, 'link': updated}, namespace='/')

    except sqlite3.IntegrityError:
        print(f"[Links] Update error: UNIQUE constraint failed")
        socketio.emit('link_update_result', {
            'success': False,
            'message': 'Link with this emotion, platform, and URL combination is already registered!'
        }, namespace='/')
    except Exception as e:
        print(f"[Links] Update error: {e}")
        socketio.emit('link_update_result', {
                      'success': False, 'message': str(e)}, namespace='/')


@socketio.on('delete_saved_link')
def handle_delete_saved_link(data):
    link_id = data.get('id')
    if not link_id:
        return
    try:
        db_execute('DELETE FROM emotion_redirects WHERE id = ?', (link_id,))
        print(f"[Links] Deleted link ID {link_id}")
        socketio.emit('link_deleted', {'id': link_id}, namespace='/')
    except Exception as e:
        print(f"[Links] Delete error: {e}")



def wakeword_listener():
    import time
    try:
        import pyaudio
        from openwakeword.model import Model
        
        import sys, os
        if getattr(sys, 'frozen', False):
            base_dir = os.path.dirname(sys.executable)
        else:
            base_dir = os.path.abspath(".")
        wakeword_path = os.path.join(base_dir, "models", "zee_on.onnx")
        
        oww_model = Model(
            wakeword_models=[wakeword_path], inference_framework="onnx")
    except Exception as e:
        print(f"Wakeword initialization error: {e}")
        return

    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 16000
    CHUNK = 1280

    while True:
        try:
            audio = pyaudio.PyAudio()
            mic_stream = audio.open(
                format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK)
            print("Wakeword listener successfully started on Mic")
            
            while True:
                if not wakeword_active.is_set():
                    time.sleep(0.1)
                    continue
                
                audio_data = np.frombuffer(mic_stream.read(
                    CHUNK, exception_on_overflow=False), dtype=np.int16)

                prediction = oww_model.predict(audio_data)
                for mdl in oww_model.prediction_buffer.keys():
                    score = oww_model.prediction_buffer[mdl][-1]
                    if score > 0.10:
                        print(
                            f"[Wakeword Debug] Heard something similar... Score: {score:.3f}")
                    if score > 0.25:
                        print(
                            f"*** Wakeword '{mdl}' DETECTED! Score: {score:.3f} ***")
                        socketio.emit('wakeword_detected', {
                            'message': 'Wake word detected'}, namespace='/')
                        oww_model.reset()
        except Exception as e:
            print(
                f"Wakeword listener error (ensure PyAudio and OpenWakeWord are installed): {e}. Retrying in 5 seconds...")
            time.sleep(5)


_app_hwnd = None

def _find_app_hwnd():
    import ctypes
    import ctypes.wintypes
    pid = os.getpid()
    found = []

    WNDENUMPROC = ctypes.WINFUNCTYPE(
        ctypes.c_bool,
        ctypes.wintypes.HWND,
        ctypes.wintypes.LPARAM
    )

    def callback(hwnd, lParam):
        win_pid = ctypes.c_ulong(0)
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(win_pid))
        if win_pid.value == pid and ctypes.windll.user32.IsWindowVisible(hwnd):
            found.append(int(hwnd))
        return True

    ctypes.windll.user32.EnumWindows(WNDENUMPROC(callback), 0)
    if found:
        user32 = ctypes.windll.user32
        def area(h):
            r = ctypes.wintypes.RECT()
            user32.GetWindowRect(h, ctypes.byref(r))
            return (r.right - r.left) * (r.bottom - r.top)
        best = max(found, key=area)
        print(f"[Window] Found HWND: {best}")
        return best
    print("[Window] WARNING: No HWND found!")
    return None


def _set_window_state(minimized: bool):
    global _app_hwnd
    try:
        import ctypes
        if not _app_hwnd:
            _app_hwnd = _find_app_hwnd()
        hwnd = _app_hwnd
        if not hwnd:
            return

        user32 = ctypes.windll.user32
        user32.SetWindowRgn(hwnd, None, True)

        sw = user32.GetSystemMetrics(0)
        sh = user32.GetSystemMetrics(1)

        if minimized:
            orb_w, orb_h = 420, 460
            x = sw - orb_w
            y = sh - orb_h
            HWND_TOPMOST = -1
            user32.SetWindowPos(hwnd, HWND_TOPMOST, x, y, orb_w, orb_h, 0x0050)
            print(f"[Window] Minimized to orb: x={x}, y={y}")
        else:
            HWND_NOTOPMOST = -2
            user32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, sw, sh, 0x0050)
            print("[Window] Restored to full-screen")
    except Exception as e:
        print(f"[Window] State change error: {e}")

@socketio.on('window_minimize')
def handle_window_minimize():
    _set_window_state(True)

@socketio.on('window_restore')
def handle_window_restore():
    _set_window_state(False)

class JSAPI:
    def __init__(self):
        self._window = None

    def minimize(self):
        if self._window:
            _set_window_state(True)

    def restore(self):
        if self._window:
            _set_window_state(False)

    def exit(self):
        if self._window:
            self._window.destroy()
        os._exit(0)

if __name__ == '__main__':
    os.makedirs(os.path.join(app.static_folder, "audio"), exist_ok=True)
    threading.Thread(target=wakeword_listener, daemon=True).start()
    
    def start_server():
        print("Starting Z1one backend server...")
        socketio.run(app, debug=False, host="127.0.0.1",
                     port=5000, use_reloader=False, allow_unsafe_werkzeug=True)
                     
    server_thread = threading.Thread(target=start_server, daemon=True)
    server_thread.start()

    time.sleep(2)
    
    try:
        import webview
        api = JSAPI()

        threading.Thread(target=load_models_background, daemon=True).start()
        
        import ctypes
        user32 = ctypes.windll.user32
        sw = user32.GetSystemMetrics(0)
        sh = user32.GetSystemMetrics(1)
        
        window = webview.create_window(
            'Z1one Desktop', 
            'http://127.0.0.1:5000', 
            fullscreen=True,
            width=sw, 
            height=sh,
            x=0,
            y=0,
            frameless=True,
            transparent=True,
            background_color='#000000',
            js_api=api
        )
        api._window = window
        webview.start()
    except ImportError:
        print("[Warning] 'pywebview' not installed. Running as standard background server...")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass