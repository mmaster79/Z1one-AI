# Z1one — Your Personal AI Companion
#### Video Demo:

https://drive.google.com/file/d/1kgqSA3-nRDll1Wb9bGH-DJ5BJj6QIYOe/view?usp=drivesdk

---

#### Description:

Z1one is a fully offline, multimodal AI companion that runs entirely on your own computer. No cloud, no API keys, no subscriptions, just a local AI that can hear you, see your face, and respond to how you're actually feeling.

---

## What Is Z1one?

Most AI chatbots only read your words. Z1one also watches your face through the webcam and listens to how you sound. It fuses all three signals, face, voice, and text to figure out your real emotional state, then responds accordingly.

If you say "I'm fine" but look sad and sound low-energy, Z1one ignores the words and responds to the sadness. It's built to read between the lines.

It also has memory. You can save URLs tied to specific emotions (like a Spotify playlist for when you're sad), and Z1one will open them automatically when the moment feels right.

---

## Project Files

### `app.py`

The backend — a Flask + Socket.IO server that ties everything together.

- **Speech-to-text**: Browser audio (WebM) is decoded and converted to WAV via FFmpeg, then transcribed using `faster-whisper` (Whisper tiny.en). A filter removes common hallucinations like "thank you for watching."

- **Text sentiment**: NLTK's VADER lexicon scores each message as positive, negative, or neutral. Results are cached with `lru_cache` so repeated phrases don't re-compute.

- **Voice emotion**: Librosa extracts pitch (via YIN), RMS energy, and zero-crossing rate from the audio. A low-pass Butterworth filter cleans up noise first. The three features are normalized and matched to the nearest emotion centroid (from 7 emotions) by Euclidean distance. Gender-adjusted thresholds are used because pitch ranges differ between speakers.

- **Facial emotion**: Handled client-side by `face-api.js` (CNN-based). The label is sent to the server with every message.

- **Emotion fusion** (`combine_emotions()`): The three signals don't get averaged, they're combined using Bayes' Theorem. Each sensor contributes a likelihood score per emotion, multiplied by a prior (neutral is the most common baseline). The highest posterior wins, along with a confidence score.

- **Markov mood prediction**: Every emotion transition is logged in `emotion_transitions`. Before generating a reply, the system checks if the current emotion tends to lead somewhere negative. If yes, Z1one gets a heads-up in its system prompt so it can be proactive.

- **Language model** (`llama-cpp-python`, Qwen3 1.7B, 4-bit quantized): Four thinking modes:
  - *Non-Thinking* — fastest, no reasoning chain, 120 tokens
  - *Thinking Fast* — brief internal monologue, 256 tokens
  - *Thinking* — full reasoning, 512 tokens
  - *Default* — `classify_query()` picks automatically based on query complexity

- **Wake-word detection** (`zee_on.onnx`): A custom-trained ONNX model runs on a dedicated background thread and listens to the microphone continuously. It is trained to recognize three natural pronunciations of the name: *"zion"*, *"zeeon"*, and *"zee one"*. When a match is detected above the confidence threshold, Z1one activates automatically.

- **Text-to-speech**: Piper TTS runs as a persistent background process. Z1one pipes JSON requests to it and reads the output WAV directly — no subprocess spawning per request. If Piper crashes, it restarts automatically. Old audio files are cleaned up after 5 minutes to keep disk usage in check.

- **Database** (`memory.db`, SQLite): Four tables — `conversations`, `emotion_redirects`, `emotion_suggestions`, and `emotion_transitions`. WAL journal mode is enabled. All queries go through a thread-safe `db_execute()` helper with a lock to prevent concurrent write conflicts.

- **Smart redirect**: When you paste a link during chat, the LLM outputs a `[SET_URL: ...]` tag that gets parsed and saved. Retrieving links later uses a 3-layer search: first FAISS vector search (semantic, via `sentence-transformers`), then TF-IDF scoring (keyword-based), then a plain title substring match. A safety check ensures the AI can only open links that are actually saved — not fabricate redirects.

- **spaCy**: Used to extract meaningful titles from save-link commands (named entity recognition), before falling back to regex.

- **Concurrency**: LLM runs on a single-worker thread pool. A `is_system_busy` flag prevents overlapping requests. Both socket handlers wrap `start_background_task` in try/except so the busy flag always resets, even if something fails.

- **Memory safety**: Chat history is capped at the last 100 messages per request to prevent OOM on long-running sessions.

All voice and text commands go through a single `_process_user_message()` function to keep behavior consistent.

---

### `static/js/main.js`

The main frontend script. Handles the push-to-talk orb (MediaRecorder API with noise suppression), text chat form, audio playback, thinking mode selector, history modal, and saved links modal. The "Clear History" button doesn't delete anything — it just hides entries older than the current session using a `lastClearedId` tracker. The minimize button persists state in `sessionStorage`.

### `static/js/vision.js`

Loads face-api.js models from disk and runs a face expression detection loop every 500ms when the camera is active. Normalizes label names (e.g. "happiness" → "happy") and sends the current emotion with every server message. Cleans up properly on page close.

### `templates/index.html`

Single-page app layout: glassmorphism nav bar, animated mic orb, text display areas, chat input, and two modals (history + saved links). Uses Material Symbols icons and Hanken Grotesk from Google Fonts.

### `static/css/style.css`

Vanilla CSS with a dark theme, glassmorphism effects, animated orb gradients, and CSS custom properties for the color system.

### `models/`
- `qwen/Qwen3-1.7B-Q4_K_M.gguf` — language model (Qwen3 1.7B, 4-bit quantized)
- `whisper-tiny-en/` — speech recognition (Whisper tiny.en)
- `piper/` + `piper-tts/` — TTS engine + voice model
- `zee_on.onnx` — custom-trained wake-word detector.

### `memory.db`
Auto-created on first run. Four tables:
- `conversations` — chat history with emotion signals and timestamps
- `emotion_redirects` — saved links mapped to emotion + platform
- `emotion_suggestions` — activity suggestions per emotion, ranked by `success_score`
- `emotion_transitions` — Markov chain data for mood prediction

---

## Design Decisions

**Everything runs locally.** Privacy was the main reason. No API keys, no external calls. That forced smaller models, Whisper tiny.en, Qwen3 1.7B at 4-bit, Piper TTS, but they're all surprisingly capable for their size.

**Four thinking modes.** A single response speed doesn't work for everyone. Sometimes you want a quick answer; sometimes you need the AI to actually reason through something. The `classify_query()` function handles the default selection automatically, but you can override it manually.

**Bayesian emotion fusion instead of weighted averaging.** Simple averaging falls apart when sensors disagree. Bayes handles that properly — the face has 70% accuracy and naturally dominates, but a strong voice signal can still shift the result. It also gives a confidence score, not just a label.

**History clearing without deletion.** Clearing your history in the UI doesn't touch the database. It just filters out old entries client-side using the last-seen message ID. Your data stays intact.

**Markov mood tracking is passive.** Every conversation updates the transition table automatically. Over time Z1one learns your personal emotional patterns without any explicit training — it just accumulates data in the background.

## Minimum System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **OS** | Windows 10 64-bit | Windows 11 64-bit |
| **CPU** | 4-core x86-64 (e.g. Intel i5-8th gen / Ryzen 5 2600) | 6+ core CPU |
| **RAM** | 6 GB | 8 GB or more |
| **Storage** | 4 GB free (models + app) | 6 GB free |
| **Webcam** | Optional (face emotion disabled if absent) | 720p or higher |
| **Microphone** | Required (voice & wake word) | Any USB/headset mic |
| **Python** | 3.10+ | 3.11 |

> **Note:** Z1one runs entirely on CPU. No GPU is required. The LLM (Qwen3 1.7B Q4) uses ~1 GB RAM, Whisper tiny.en uses ~200 MB, and sentence-transformers (all-MiniLM-L6-v2) uses ~90 MB. Budget at least 2 GB RAM headroom for the OS and browser.

---

## Download (Pre-packaged Windows App)

> **No Python or installation required.** Just download, extract, and run.

**[⬇️ Download Z1one for Windows (Google Drive)](https://drive.google.com/file/d/1Q4shKXsmKSFyxSIINu22LlVE97rnSmF5/view?usp=sharing)**

This ZIP contains the fully packaged application including all AI models (Qwen3, Whisper, Piper TTS, wake-word detector). Just extract the folder and double-click `Z1one.exe`.

---

## How to Run (From Source)

1. `pip install -r requirements.txt`
2. `python -m spacy download en_core_web_sm`
3. Install FFmpeg and make sure it's in your system PATH.
4. Download the AI models from the [Google Drive link above](https://drive.google.com/file/d/1Q4shKXsmKSFyxSIINu22LlVE97rnSmF5/view?usp=sharing) and extract the `models/` folder into the project directory.
5. Run `python app.py` and open `http://localhost:5000` in your browser.
