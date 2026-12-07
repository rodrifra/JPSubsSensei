# 🎌 JPSubsSensei

Local pipeline to translate Japanese movies, generate dual subtitles (JP + ES) and **study Japanese with each movie**: for every title and level it produces grammar, vocabulary and quizzes, which you browse in a web viewer.

Everything runs locally: Whisper (faster-whisper) on the GPU and the LLMs through Ollama in Docker. The only network access is the synopsis lookup in `traducir_srt.py` (TMDB web page, no API key); if it fails or there is no connection, the script asks you to paste the synopsis by hand.

> Language note: translations, explanations and the viewer interface are currently in Spanish.

## Studying Japanese

For each movie and level (A1, A2.1, A2.2, A2B1…, Marugoto/JLPT vocabulary levels) the pipeline generates:

- 🧩 **Grammar**: patterns of the level with real sentences from the movie, an explanation, a translation and a reference to the block and minute of the scene.
- 📚 **Vocabulary**: words and expressions with reading, translation, level, notes and references to the scenes where they appear.
- 📝 **Movie README**: summary and themes.
- 🎯 **Quizzes** for grammar and vocabulary.
- 💬 **Dual subtitles** (JP on top, ES below) with the Japanese adapted to the level: kanji outside the level are converted to hiragana.

The web viewer (**Subs Sensei**) lets you study all of it:

- 🖥️ Sidebar with the movies (with their poster) and a level selector.
- 📑 README, Grammar and Vocabulary tabs, with search and expandable examples.
- 🔍 Filters by category in grammar (verbal, conditional, adjectival, passive…) and by level in vocabulary.
- ⏱️ A button to copy the timestamp of each example so you can find the scene in the movie.
- 🧠 **Grammar and vocabulary quiz.** If a model is available in Ollama, questions are generated on the fly; otherwise the pre-generated ones from the `quiz_*.json` file are used; if neither exists, the viewer says so. The vocabulary quiz has five modes: Kanji → Hiragana + Translation, Hiragana → Kanji + Translation, Translation → Kanji + Hiragana, Hiragana → Translation, and Mixed. The number of questions is configurable.

## 🚀 Pipeline

```
video ─► analyze_audio.py ─► extraer_srt.py ─► limpiar_srt.py ─► traducir_srt.py ─► generar_quiz.py ─► web viewer
         (profile + audio)   (Japanese SRT)    (cleaned SRT)     (dual SRT + study)   (pre-generated quiz)
```

## 💻 Test machine

- MSI Vector 16 HX AI A2XW: Intel Core Ultra 9 275HX, 64 GB RAM.
- GPU: RTX 5090 with 24 GB VRAM (mobile variant).
- Debian Linux Forky, Python 3.14.6, CUDA 13 (installed in `/usr/local/cuda-13`).

## ⚙️ Requirements

- Debian Linux and an NVIDIA GPU with drivers (plus `nvidia-container-toolkit` for Ollama in Docker).
- `ffmpeg` (`sudo apt install ffmpeg`).
- Python 3.14.6 (reference version; not tested on others).
- Docker with an Ollama server reachable at `localhost:11434` (see below).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 📂 Repository layout

| Path | Contents |
|---|---|
| `models/` | faster-whisper Whisper models: `large-v3`, `large-v3-turbo` and `distil-medium-int8`, each in its own folder with the model files (e.g. `config.json`, `model.bin`, `tokenizer.json`, `vocabulary.json`). |
| `niveles/` | Grammar and vocabulary files for each level: `gramatica_<level>.txt` and `vocabulario_<level>.txt`. |
| `web_estudio/` | The web viewer (`subs_sensei.html`, `parsers.js`, `quiz.js`, `loader.js`) and, in subfolders, one folder per movie with its study files. The subfolders are not versioned. |

Whisper models are downloaded from HuggingFace and placed in `models/<name>`. The scripts always load them from there, without network access (`HF_HUB_OFFLINE=1`).

## Usage by stage

### 1. 🎛️ Audio analysis and preparation: `analyze_audio.py`

```bash
python analyze_audio.py movie.mkv [--tmp-dir /tmp] [--pista N]
```

Checks that `ffmpeg` is installed (required) and `demucs` (optional). Extracts the audio to stereo FLAC, analyzes it and proposes parameters for Whisper. It interactively asks whether to apply Demucs (voice/music separation) and normalization (`dynaudnorm`); after each step it analyzes the resulting audio again. Both questions are always asked. For Demucs, Enter accepts the analysis' recommendation (computed on the original audio): yes when it recommends it, no when it does not; if the music could not be measured there is no recommendation and the default is no. Normalization has no recommendation: the default is always no and the decision is left to the user (see Known limitations).

`--pista N` selects the audio track: the Nth audio stream of the file in the order `ffprobe` lists them (0 is the first). Without it, ffmpeg chooses. List the tracks with `ffprobe -v error -select_streams a -show_entries stream=index,channels:stream_tags=language -of csv=p=0 movie.mkv`.

Analysis: inaVAMOS (speech and music), Silero VAD (speech fragmentation and silence), RMS (energy) and the level of the voice against the background. If inaVAMOS or Silero fail, the measurement is flagged as unknown and a warning is shown, instead of assuming a value.

Metrics saved in `perfil.json`:

| Metric | Meaning |
|---|---|
| `pct_musica`, `pct_voz_musica` | % of the audio that is music / speech over music (inaVAMOS) |
| `fragmentacion` | Average duration of a speech segment, in seconds (Silero) |
| `silencio_medio_s` | Average silence between speech segments, in seconds |
| `pct_rms` | % of 0.25 s windows above -32 dBFS |
| `nivel_voz_dbfs`, `nivel_fondo_dbfs` | Median level of the windows with speech / without speech |
| `relacion_voz_ruido_db` | Difference between the two |
| `fondo_fuerte_pct` | % of the windows without speech that are louder than the median speech level (music, effects) |

They are stored twice: `analisis_original` (the full mix) and `analisis_final` (after Demucs/normalization, if applied). To characterize a movie use `analisis_original`: after Demucs the background is almost silent, so the voice/noise ratio is no longer comparable. Absolute levels in dBFS depend on the stereo downmix done by ffmpeg, so the voice/noise ratio is the more reliable figure when comparing movies. For now the voice/noise metrics are only recorded: they do not change the profile.

Profile rules (`parametros_whisper`):

| Parameter | Value |
|---|---|
| `vad_filter` | enabled, threshold 0.35 (in tests on five movies it recovered the same or more dialogue than 0.5; 0.25 was not better) |
| `min_silence_duration_ms` / `speech_pad_ms` | 500 / 400; if the average speech duration is < 2 s, 300 / 600 |
| `no_speech_threshold` | 0.6 |
| `condition_on_previous_text` | enabled |
| Demucs | recommended with more than 20 % music or more than 5 % speech over music; if it could not be measured, the user is asked |

The profile can also carry other Whisper parameters, edited by hand in `parametros_whisper` (accepted keys in stage 2).

Output goes to `<tmp-dir>/JPSubsSensei_<name>/`: `01_original.flac`, `02_vocals.wav` (if Demucs was applied), `audio_final.flac` (if normalized) or `audio_final.wav`/`.flac` (a copy of the last processed audio, in its real format), `perfil.json` and the `demucs/` folder.

`perfil.json` also contains `tramos_comparacion`: 10 segments of 15 s spread across the movie (10 equal zones after discarding the first and last 15 %; in each zone, the window with the most speech), computed on the final audio. They are used by `extraer_srt.py --comparar`. Music is deliberately not filtered out: if it overlaps, it will show up in the comparison.

### 2. 🎙️ Transcription: `extraer_srt.py`

```bash
python extraer_srt.py /tmp/JPSubsSensei_<name>/perfil.json [--modelo large-v3-turbo|large-v3|distil-medium] [--beam 5] [--compute float16|int8_float16|int8]
python extraer_srt.py /tmp/JPSubsSensei_<name>/perfil.json --desde 00:20:00 --hasta 00:30:00
python extraer_srt.py /tmp/JPSubsSensei_<name>/perfil.json --comparar [--detalle]
```

Transcribes the profile's `audio_final` using the parameters in its `parametros_whisper` block. Output: `<name>.srt` next to `perfil.json`.

Accepted keys of `parametros_whisper` (edit them by hand to tune a movie):

| Key | Meaning |
|---|---|
| `vad_filter`, `vad_parameters` | VAD on/off and its options: `threshold`, `neg_threshold`, `min_speech_duration_ms`, `max_speech_duration_s`, `min_silence_duration_ms`, `speech_pad_ms` |
| `no_speech_threshold` | Whisper's threshold to discard segments without speech (default 0.6) |
| `condition_on_previous_text` | Whether each chunk is conditioned on the previous text (default true) |
| `log_prob_threshold` | Average log-probability below which a chunk is considered failed (Whisper default -1.0) |
| `compression_ratio_threshold` | Gzip compression ratio above which a chunk is considered failed, i.e. a repetition loop (Whisper default 2.4) |
| `no_repeat_ngram_size` | Prevents repeating n-grams of this size (default 0 = off) |
| `hallucination_silence_threshold` | Seconds; skips long silences where a hallucination is suspected (default off) |
| `chunk_length` | Duration of the audio chunks in seconds (Whisper default 30) |

A missing or `null` key uses Whisper's default. Unknown keys produce a warning and are ignored; a value of the wrong type, or an invalid `vad_parameters` key, stops the run before the model is loaded. `aplicar_demucs`, `aplicar_normalizacion` and `demucs_incierto` are written by `analyze_audio.py` and ignored here.

`--desde` / `--hasta` (hh:mm:ss, either one can be used alone) transcribe only part of the movie, to try parameters quickly. The result is a **trial**: it is saved as `<name>_prueba_<from>_<to>.srt` (e.g. `<name>_prueba_00-20-00_00-30-00.srt`), never overwrites the full SRT, and its timestamps are those of the movie, so you can check them in the player. The audio is cut with ffmpeg into `franja_prueba.wav` in the profile's directory and deleted afterwards (faster-whisper ignores the VAD when `clip_timestamps` is used, so it is not used here). Since the VAD only sees the slice, segmentation near its edges can differ slightly from the full transcription. Running the same range again overwrites the previous trial; to keep several, copy `perfil.json` to another directory named `JPSubsSensei_<name>_<variant>/` (`audio_final` is an absolute path, so the copy works). They cannot be combined with `--comparar`.

`--comparar` transcribes the profile's segments with `large-v3` and `large-v3-turbo`, applying the profile's parameters, and shows, per segment, the number of segments each model produced and the text differences (ignoring spaces and punctuation; differing parts are wrapped in ⟦ ⟧), plus transcription times and a summary. `--detalle` adds every line with its timestamps. The audio of each segment is written to the profile's directory (`tramo_<n>.wav`) and deleted when the comparison ends, even if it fails or is interrupted. The 15 s segments give Whisper little context and can differ from what the same scene gives in a longer slice (a segment that returned noise gave coherent lines inside a 5-minute `--desde/--hasta` trial), so to evaluate parameters prefer slices.

### 3. 🧹 Cleaning: `limpiar_srt.py`

```bash
python limpiar_srt.py input.srt [-o output.srt] [--speed slow|fast] [--action review|delete] [--chunk 20] [--context 5]
```

An LLM flags blocks to remove (background music, songs, background TV, noise, sound annotations) and blocks to fix (character labels at the start of a line). Fixes are always reviewed manually; removals depend on `--action` (default `review`). Default output: `<name>_limpio.srt`.

A fix whose text is not a cut of the original block is marked `⚠`; `[at]` (accept the rest) applies the fixes without `⚠` and keeps asking about the marked ones. If the LLM answer is invalid or Ollama fails, the chunk is retried twice; if it still fails it is reported as not analyzed and its blocks are kept untouched. Progress is saved in `<output>.ckpt.json` after each chunk, so a repeated run only analyzes the pending chunks (the file is deleted when no chunk is left unanalyzed). Three chunks in a row without analysis stop the run. Smaller chunks give the model less context: in one test with `--chunk 5`, gemma flagged 8 of the 10 spurious blocks that it flagged all of with the default 20 (one run each).

### 4. 🌐 Translation and study material: `traducir_srt.py`

```bash
python traducir_srt.py movie_limpio.srt --pelicula "Title" --anio 1985 [--nivel auto|A1|A2.1|A2.2|A2B1] [--speed slow|fast|qwen] [--solo-jp]
python traducir_srt.py movie_limpio.srt --analyze
```

Looks up the synopsis and genre of the film or series on TMDB (`--pelicula`, `--anio`) as context, or asks you to paste the synopsis, translates in chunks, adapts the Japanese to the level and generates the study files using the contents of `niveles/`. Additional options: `--output`, `--chunk` (10), `--context` (5), `--import-es`, `--analyze-bilingual`, `--solo-srt-es`. The full reference is in the script's docstring and in `--help`.

Generated files (in the SRT's directory or in `--output`):

| File | Contents |
|---|---|
| `<name>_<level>.srt` | Dual SRT: JP on top (`{\an8}`) and ES at the bottom (`{\an2}`) |
| `<name>_<level>_es.srt` | Spanish only |
| `<name>_<level>_jp.srt` | Adapted Japanese only (with `--solo-jp`) |
| `gramatica_<name>_<level>.txt` | Grammar patterns with examples and block/timestamp references |
| `vocabulario_<name>_<level>.txt` | Vocabulary and expressions of the level |
| `readme_<name>_<level>.txt` | Summary, themes and recommendation; its first line is `# Title (Year)` |

Checkpoints (`.ckpt_<name>_<stage>.json`) allow resuming after a failure and are deleted when the dual SRT is finished. If `<name>_<level>.srt` already exists, the script skips translation and hiragana adaptation and only regenerates the study files.

### 5. 🎲 Pre-generated quiz: `generar_quiz.py`

Generates the pre-computed quiz files for the web viewer. It reads the grammar and vocabulary files and uses the local LLM (Ollama) to create the questions. **The LLM is prompted to generate plausible distractors (similar kanji, close meanings, confusable readings) rather than random choices**, making the quiz pedagogically useful. If the LLM is unavailable, it creates an empty quiz file so the pipeline doesn't break. It outputs quiz_<name>_<level>.json (the questions) and categorias_<name>_<level>.json (the categories used by the grammar filters).
```
python3 generar_quiz.py <folder> --nivel <level>
```

## 📺 Web viewer

**Zero-backend / client-side:** The web viewer is pure static files (HTML/JS/CSS). Open `subs_sensei.html` in a browser; no server is needed. The only external dependencies are Google Fonts (for typography) and Ollama (for the interactive quiz, optional; if unavailable, it falls back to the pre-generated `quiz_*.json` files).

Files: `web_estudio/subs_sensei.html`, `parsers.js`, `quiz.js`, `loader.js`.

Open it in a browser and pick a folder: either a single movie's folder, or a root folder with one subfolder per movie. The viewer detects files named `gramatica|vocabulario|readme|quiz|categorias_<name>_<level>.(txt|json)`; a level is only valid if it has at least grammar and vocabulary. As the poster it uses the first image in the folder (preferably one named `poster`, `cover` or `folder`).

Notes:

- Quiz source: if the viewer detects Ollama (`http://localhost:11434`, model `gemma4:26b`), it generates the questions on the fly; otherwise it uses the pre-generated `quiz_*.json`. Opened directly from disk (`file://`), the browser blocks the request (Ollama answers 403, shown as a CORS error), so the pre-generated questions are used. To use the LLM, serve the viewer over HTTP, e.g. `python3 -m http.server 8000 --bind 127.0.0.1` inside `web_estudio/`, and open `http://localhost:8000`. Live generation works, but you wait for the LLM on each question, so the pre-generated quiz is the practical mode.
- Fonts are loaded from Google Fonts. If the system does not have the right fonts installed (or the browser has not cached them), the viewer needs a network connection to fetch them; otherwise, it works fully offline.

### 📸 Screenshots

| Start | README |
| :---: | :---: |
| ![Start tab](docs/WebIni.png) | ![README tab](docs/WebPelis.png) |
| **Grammar** | **Vocabulary** |
| ![Grammar tab](docs/WebGram.png) | ![Vocabulary tab](docs/WebVocab.png) |
| **Vocabulary quiz** | **Grammar quiz** |
| ![Vocabulary Quiz tab](docs/WebQuizV.png) | ![Grammar Quiz modal](docs/WebQuizG.png) |


## 🧠 LLMs: Ollama in Docker

The scripts assume Ollama at `http://localhost:11434`, with the port published by Docker. It is deployed with `docker-compose.yml`; the `red_ollama` network is external and must exist (`docker network create red_ollama`). Open WebUI, if wanted, goes separately (`open-webui-compose.yml`, outside the repo).

Models used by the code:

| Model | Use |
|---|---|
| `gemma4:31b` | `--speed slow` (default) in `limpiar_srt.py` and `traducir_srt.py` |
| `gemma4:26b` | `--speed fast`, `--analyze` and the viewer's quiz |
| `qwen3.8:27b` | `--speed qwen`, only in `traducir_srt.py` |

Pull the models you are going to use before the first run, e.g. `docker exec ollama ollama pull gemma4:31b`. If one is missing, `limpiar_srt.py`, `traducir_srt.py` and `generar_quiz.py` stop with a message saying which model to pull.

## ⚠️ Known limitations

Found during code review or testing; unless stated otherwise, they are not fixed.

- `limpiar_srt.py`: when chunks stay unanalyzed, the run has to be repeated to retry them, and the reviews already made are asked again (the output is rebuilt from the original SRT). With a real model (gemma4:31b) it has only been tested on two short ranges of one film: it flagged the digit bursts and `ご視聴ありがとうございました` and removed no dialogue. The fix path (labels, `⚠`) and invalid LLM answers have only been tested with simulated responses.
- `extraer_srt.py`: `fijar_ld_library_path_nvidia()` has no effect on the test machine (the pip files live in `nvidia/cu13/lib` and cuBLAS is resolved by the system CUDA).
- The profile only partially adapts to the type of movie (drama, action…): Demucs and the VAD pad/silence (decided from a single metric, the average speech duration) are the only things that vary. The VAD threshold (0.35), `no_speech_threshold` and `condition_on_previous_text` are fixed in the generated profile (the other parameters can be added by hand, see stage 2): no audio metric has been found that predicts a better value for a given movie. In one test, `no_speech_threshold` 1.0 recovered the same text as 0.6. The voice/noise metrics are being collected but not used yet; the plan is to tie parameters to the type of movie once enough movies have been measured. The 2 s threshold is compared against an average duration measured with Silero at 100 ms of silence, while the parameters it decides act at 300-500 ms; in the five tested movies the average was always below 2 s, so the other option (500/400) has never been tested.
- Normalization: there is no automatic criterion (it is always asked, default no). The old rule (fewer than 10 % of windows above -32 dBFS) did not predict whether normalizing helps: with Demucs it recovered quiet speech at VAD threshold 0.5 in two films, added nothing at 0.35, and worsened segmentation in an action film at 0.5 and 0.35. The voice level after Demucs does not order the results.
- `analyze_audio.py`: `perfil.json` stores `audio_final` as an absolute path, so the work folder cannot be moved or mounted elsewhere without editing it. The Demucs output is not validated beyond its exit code and the existence of `vocals.wav`.
- Whisper writes text over passages with music or songs (e.g. `ご視聴ありがとうございました`, `おわり` or katakana renderings of lyrics) whatever the VAD threshold, though not over a speech-less scene in one film; at 0.35 it also wrote a burst of very short blocks with digits at the end of a test range in one film. Removing them is left to `limpiar_srt.py`.
- `extraer_srt.py`: an interrupted run cannot be resumed; the SRT is written while transcribing, but the run has to start over.
- Model choice: `large-v3` is the default. In `--comparar` runs on three films (10 tracks of 15 s each, no reference subtitles), `large-v3-turbo` was 4-5 times faster, but neither model was consistently more accurate by manual reading; `large-v3` was clearly better on the Kansai-dialect film, and turbo produced one repetition loop. Not scored against a reference; `analyze` does not recommend a model.
- `parsers.js`: `vocabValido` discards single-character words without a note (e.g. 目, 手, 水). `parseReadmeMarkdown` does not escape HTML.
