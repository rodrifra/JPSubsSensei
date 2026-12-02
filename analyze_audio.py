#!/usr/bin/env python3
import os
os.environ["HF_HUB_OFFLINE"] = "1" # Evitar descargas de HF, usar caché local

import sys
import subprocess
import warnings
import json
import glob
import shutil
import argparse
import numpy as np
import torch
import librosa

warnings.filterwarnings("ignore", category=FutureWarning)

# --- Selección de tramos para `extraer_srt.py --comparar` ---
TRAMOS_N = 10               # número de zonas = número de tramos
TRAMOS_VENTANA_S = 15.0     # duración de cada tramo
TRAMOS_MARGEN_PCT = 0.15    # se descarta este % al inicio y al final (intro, créditos)
TRAMOS_MIN_VOZ_S = 3.0      # por debajo de esto se avisa (el tramo se usa igualmente)
# Separación mínima entre tramos: la mitad del ancho de una zona (derivada).


def seleccionar_tramos(speech_ts, duracion):
    """
    Elige un tramo de TRAMOS_VENTANA_S segundos por cada una de TRAMOS_N zonas iguales
    (tras descartar márgenes). En cada zona gana la ventana, iniciada en un segmento de
    voz, con más segundos de voz dentro. Se respeta una separación mínima con los tramos
    ya elegidos; si ningún candidato de la zona la cumple, se relaja para esa zona.
    Devuelve (tramos ordenados por tiempo, avisos). No filtra música a propósito.
    """
    ini = duracion * TRAMOS_MARGEN_PCT
    fin = duracion * (1 - TRAMOS_MARGEN_PCT)
    ancho = (fin - ini) / TRAMOS_N
    sep = ancho / 2

    segs = sorted(speech_ts, key=lambda t: t['start'])
    candidatos = []
    for i, ts in enumerate(segs):
        a = ts['start']
        b = a + TRAMOS_VENTANA_S
        if a < ini or a >= fin or b > duracion:
            continue
        voz = 0.0
        for t in segs[i:]:
            if t['start'] >= b:
                break
            voz += min(t['end'], b) - t['start']
        candidatos.append({"start": a, "end": b, "dur": b - a, "voz": voz})

    def distancia(c, e):
        return max(c['start'] - e['end'], e['start'] - c['end'])

    elegidos = []
    avisos = {"sin_habla": [], "separacion_relajada": []}
    for z in range(TRAMOS_N):
        z0 = ini + z * ancho
        z1 = z0 + ancho
        zona = sorted((c for c in candidatos if z0 <= c['start'] < z1),
                      key=lambda c: (-c['voz'], c['start']))
        if not zona:
            avisos["sin_habla"].append(z + 1)
            continue
        elegido = next((c for c in zona if all(distancia(c, e) >= sep for e in elegidos)), None)
        if elegido is None:
            elegido = zona[0]
            avisos["separacion_relajada"].append(z + 1)
        elegidos.append(elegido)
    return sorted(elegidos, key=lambda c: c['start']), avisos


def mostrar_tramos(tramos, avisos):
    """Muestra los tramos elegidos. Se llama una vez, con los del análisis final."""
    print(f"=== TRAMOS PARA COMPARAR MODELOS ({len(tramos)}/{TRAMOS_N}, ventanas de {TRAMOS_VENTANA_S:.0f}s) ===")
    for t in tramos:
        print(f"  min {t['start']/60:6.1f}  ({t['voz']:.1f}s de voz)")
    if avisos:
        if avisos["sin_habla"]:
            print(f"[AVISO] Zonas sin habla, sin tramo: {avisos['sin_habla']}")
        if avisos["separacion_relajada"]:
            print(f"[AVISO] Zonas donde no se pudo respetar la separación mínima: {avisos['separacion_relajada']}")
    pocos = [i + 1 for i, t in enumerate(tramos) if t['voz'] < TRAMOS_MIN_VOZ_S]
    if pocos:
        print(f"[AVISO] Tramos con menos de {TRAMOS_MIN_VOZ_S:.0f}s de voz: {pocos}")
    print()


def medir_voz_ruido(rms_db, paso_s, speech_ts):
    """
    Nivel de la voz frente al fondo. `rms_db` es la energía en dBFS por ventanas de `paso_s`
    segundos (ventana i centrada en i*paso_s) y `speech_ts` los segmentos de voz de Silero.
    Una ventana cuenta como voz si su centro cae dentro de un segmento.
    Devuelve None si no hay ventanas de voz o de fondo con las que medir.
    """
    if not speech_ts:
        return None
    segs = sorted(speech_ts, key=lambda t: t['start'])
    starts = np.array([t['start'] for t in segs])
    ends = np.array([t['end'] for t in segs])
    t = np.arange(len(rms_db)) * paso_s
    idx = np.searchsorted(starts, t, side='right') - 1
    en_voz = (idx >= 0) & (t < ends[np.clip(idx, 0, None)])
    voz, fondo = rms_db[en_voz], rms_db[~en_voz]
    if len(voz) == 0 or len(fondo) == 0:
        return None
    nivel_voz = float(np.median(voz))
    nivel_fondo = float(np.median(fondo))
    return {
        "nivel_voz_dbfs": nivel_voz,
        "nivel_fondo_dbfs": nivel_fondo,
        "relacion_voz_ruido_db": nivel_voz - nivel_fondo,
        "fondo_fuerte_pct": float((fondo > nivel_voz).sum() / len(fondo) * 100),
    }


def ejecutar(cmd, descripcion):
    """Ejecuta un comando capturando su salida. Si falla, muestra el final de stderr y termina."""
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, errors="replace")
    except FileNotFoundError:
        print(f"[ERROR] {descripcion}: no se encuentra el ejecutable '{cmd[0]}'.")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        cola = "\n".join((e.stderr or "").strip().splitlines()[-15:])
        print(f"[ERROR] {descripcion} falló (código {e.returncode}).\n{cola}")
        sys.exit(1)

def comprobar_herramientas():
    """ffmpeg es imprescindible. demucs es opcional: solo se necesita si se separa la voz."""
    if shutil.which("ffmpeg") is None:
        print("[ERROR] ffmpeg no está instalado o no está en el PATH (sudo apt install ffmpeg).")
        sys.exit(1)
    demucs_ok = shutil.which("demucs") is not None
    if not demucs_ok:
        print("[AVISO] 'demucs' no está en el PATH (¿venv sin activar?). No se podrá separar la voz.")
    return demucs_ok

def extraer_flac(ruta_entrada, ruta_salida, pista=None):
    """Extrae el audio a FLAC estéreo. `pista` es el índice (desde 0) entre las pistas de
    audio del fichero; si es None, ffmpeg elige la que considere por defecto."""
    cmd = ["ffmpeg", "-y", "-i", ruta_entrada, "-vn"]
    if pista is not None:
        cmd += ["-map", f"0:a:{pista}"]
    cmd += ["-acodec", "flac", "-ac", "2", ruta_salida]
    ejecutar(cmd, "Extracción de audio (ffmpeg)")

def normalizar_audio(ruta_entrada, ruta_salida):
    print("[Normalización] Aplicando dynaudnorm...")
    cmd = ["ffmpeg", "-y", "-i", ruta_entrada, "-af", "dynaudnorm=f=150:g=15", ruta_salida]
    ejecutar(cmd, "Normalización (ffmpeg dynaudnorm)")

def aplicar_demucs(ruta_audio, dir_salida):
    print("[Demucs] Separando voz de música...")
    cmd = ["demucs", "--two-stems=vocals", "-o", dir_salida, ruta_audio]
    ejecutar(cmd, "Separación de voz (demucs)")
    
    track_stem = os.path.splitext(os.path.basename(ruta_audio))[0]
    patron = os.path.join(glob.escape(dir_salida), "*", glob.escape(track_stem), "vocals.wav")
    candidatos = glob.glob(patron)
    if not candidatos:
        raise FileNotFoundError("No se encontró vocals.wav tras Demucs")
    return candidatos[0]

def analizar(ruta_audio):
    print(f"Analizando {ruta_audio}...\n")
    wav, sr = librosa.load(ruta_audio, sr=None, mono=False)
    wav_mono = librosa.to_mono(wav) if wav.ndim > 1 else wav
    
    duracion = len(wav_mono) / sr
    print("=== INFO BÁSICA ===")
    print(f"Duración total: {int(duracion // 60)}m {int(duracion % 60)}s")
    print(f"Sample rate: {sr} Hz\n")

    metricas = {"inavamos_ok": False, "silero_ok": False, "silencio_medio_s": None}

    print("=== INAVAMOS (Voz vs Música) ===")
    try:
        from inavamos import Segmenter
        seg = Segmenter()
        timeline = seg(ruta_audio)
        duraciones = {"speech": 0.0, "music": 0.0, "speech+music": 0.0, "other": 0.0}
        for label, start, stop in timeline:
            duraciones[label] += (stop - start)
        total = sum(duraciones.values())
        if total > 0:
            metricas['pct_musica'] = duraciones['music'] / total * 100
            metricas['pct_voz_musica'] = duraciones['speech+music'] / total * 100
            metricas['inavamos_ok'] = True
            print(f"Voz:         {duraciones['speech'] / total * 100:.1f}%")
            print(f"Música:      {metricas['pct_musica']:.1f}%")
            print(f"Voz+Música:  {metricas['pct_voz_musica']:.1f}%")
            print(f"Otros:       {duraciones['other'] / total * 100:.1f}%")
        else:
            raise ValueError("inaVAMOS no devolvió segmentos con duración")
    except Exception as e:
        print(f"[AVISO] inaVAMOS falló ({e}). La proporción de música es DESCONOCIDA, no 0.")
        metricas['pct_musica'] = None
        metricas['pct_voz_musica'] = None
    print()

    print("=== SILERO VAD (Silencios y fragmentación) ===")
    speech_ts = []
    try:
        from silero_vad import load_silero_vad, get_speech_timestamps
        model_vad = load_silero_vad()
        wav_16k = librosa.resample(wav_mono, orig_sr=sr, target_sr=16000) if sr != 16000 else wav_mono
        speech_ts = get_speech_timestamps(torch.from_numpy(wav_16k), model_vad, sampling_rate=16000, return_seconds=True)
        if speech_ts:
            num_segmentos = len(speech_ts)
            duracion_voz = sum([ts['end'] - ts['start'] for ts in speech_ts])
            avg_voz = duracion_voz / num_segmentos
            
            silencios = [speech_ts[i+1]['start'] - speech_ts[i]['end'] for i in range(len(speech_ts)-1) if speech_ts[i+1]['start'] - speech_ts[i]['end'] > 0]
            avg_silencio = sum(silencios) / len(silencios) if silencios else 0
            metricas['silencio_medio_s'] = float(avg_silencio)
            
            metricas['fragmentacion'] = avg_voz
            metricas['silero_ok'] = True
            print(f"Segmentos de voz:       {num_segmentos}")
            print(f"Duración media de voz:  {avg_voz:.1f}s")
            print(f"Silencio medio:         {avg_silencio:.1f}s")
            print(f"Fragmentación:          {'Alta' if avg_voz < 2 else 'Normal'}")

            tramos, avisos = seleccionar_tramos(speech_ts, duracion)
            metricas['tramos_comparacion'] = tramos
            metricas['_avisos_tramos'] = avisos
        else:
            print("[AVISO] Silero no detectó voz. Fragmentación DESCONOCIDA; se usan parámetros VAD por defecto.")
            metricas['fragmentacion'] = None
            metricas['tramos_comparacion'] = []

    except Exception as e:
        print(f"[AVISO] Silero falló ({e}). Fragmentación DESCONOCIDA; se usan parámetros VAD por defecto.")
        metricas['fragmentacion'] = None
        metricas['tramos_comparacion'] = []
    print()

    print("=== RMS (Energía media) ===")
    frame_length = int(0.25 * sr)
    rms = librosa.feature.rms(y=wav_mono, frame_length=frame_length, hop_length=frame_length)[0]
    rms_db = librosa.amplitude_to_db(rms, ref=1.0)
    pct_rms = float((rms_db > -32).sum() / len(rms_db) * 100)
    metricas['pct_rms'] = pct_rms
    print(f"Ventanas (0.25s) con energía > -32 dBFS: {pct_rms:.1f}%\n")

    print("=== NIVEL DE VOZ Y RUIDO ===")
    rms_db_raw = librosa.amplitude_to_db(rms, ref=1.0, top_db=None)
    vr = medir_voz_ruido(rms_db_raw, frame_length / sr, speech_ts)
    if vr:
        metricas.update(vr)
        print(f"Voz (mediana):       {vr['nivel_voz_dbfs']:.1f} dBFS")
        print(f"Fondo (mediana):     {vr['nivel_fondo_dbfs']:.1f} dBFS")
        print(f"Relación voz/ruido:  {vr['relacion_voz_ruido_db']:.1f} dB")
        print(f"Fondo fuerte:        {vr['fondo_fuerte_pct']:.1f}% de las ventanas sin voz superan el nivel de la voz\n")
    else:
        metricas.update({"nivel_voz_dbfs": None, "nivel_fondo_dbfs": None,
                         "relacion_voz_ruido_db": None, "fondo_fuerte_pct": None})
        print("[AVISO] Sin segmentos de voz de Silero: no se puede medir el nivel de voz y de fondo.\n")

    return metricas

def generar_perfil(metricas):
    perfil = {
        "vad_filter": True,
        "vad_parameters": {
            "threshold": 0.35,
            "min_silence_duration_ms": 500,
            "speech_pad_ms": 400
        },
        "no_speech_threshold": 0.6,
        "condition_on_previous_text": True
    }
    pct_musica = metricas.get('pct_musica')
    pct_voz_musica = metricas.get('pct_voz_musica')
    if pct_musica is None or pct_voz_musica is None:
        # Medida no disponible: no asumir "sin música"; se pregunta al usuario.
        perfil["aplicar_demucs"] = True
        perfil["demucs_incierto"] = True
    else:
        perfil["aplicar_demucs"] = bool(pct_musica > 20 or pct_voz_musica > 5)
    frag = metricas.get('fragmentacion')
    if frag is not None and frag < 2.0:
        perfil["vad_parameters"]["speech_pad_ms"] = 600
        perfil["vad_parameters"]["min_silence_duration_ms"] = 300

    return perfil

def preguntar(msg, defecto):
    """Pregunta s/n; Enter (o respuesta no reconocida) = defecto."""
    sufijo = "[S/n]" if defecto else "[s/N]"
    resp = input(f"{msg} {sufijo}: ").strip().lower()
    if resp in ("s", "si", "sí", "y", "yes"):
        return True
    if resp in ("n", "no"):
        return False
    return defecto

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analiza y prepara el audio para Whisper.")
    parser.add_argument("entrada", help="Vídeo o audio original")
    parser.add_argument("--tmp-dir", default="/tmp", help="Directorio base para los archivos temporales (default: /tmp)")
    parser.add_argument("--pista", type=int, default=None, metavar="N",
                        help="Índice (desde 0) de la pista de audio a usar entre las del fichero "
                             "(default: la que elija ffmpeg). Ver pistas: ffprobe -show_entries "
                             "stream=index,channels:stream_tags=language -select_streams a")
    parser.add_argument("--keep", action="store_true", help="(Opcional) No hace nada especial, los archivos ya se conservan siempre.")
    args = parser.parse_args()
    if args.pista is not None and args.pista < 0:
        parser.error("--pista debe ser 0 o mayor")

    if not os.path.exists(args.entrada):
        print(f"Error: No existe {args.entrada}")
        sys.exit(1)

    demucs_ok = comprobar_herramientas()

    nombre_base = os.path.splitext(os.path.basename(args.entrada))[0]
    
    # Directorio de trabajo determinista
    dir_trabajo = os.path.join(args.tmp_dir, f"JPSubsSensei_{nombre_base}")
    os.makedirs(dir_trabajo, exist_ok=True)

    ruta_orig = os.path.join(dir_trabajo, "01_original.flac")
    ruta_actual = ruta_orig
    metricas_originales = {}
    
    try:
        pista_txt = f" (pista de audio {args.pista})" if args.pista is not None else ""
        print(f"Extrayendo audio a FLAC (estéreo, sin pérdida){pista_txt}: {ruta_orig}")
        extraer_flac(args.entrada, ruta_orig, args.pista)
        
        # PASO 1: Análisis inicial
        metricas_originales = analizar(ruta_orig)
        perfil = generar_perfil(metricas_originales)
        print("=== PERFIL DE EXTRACCIÓN INICIAL ===")
        print(json.dumps(perfil, indent=2))
        print()

        procesos = {"demucs": False, "normalizacion": False}

        # PASO 2: Demucs (se pregunta siempre; defecto = recomendación)
        if demucs_ok:
            incierto = bool(perfil.get("demucs_incierto"))
            rec_demucs = bool(perfil.get("aplicar_demucs")) and not incierto
            if incierto:
                print("No se pudo medir la música (inaVAMOS falló): sin recomendación.")
            else:
                print("Recomendación: " + ("aplicar" if rec_demucs else "no aplicar") + " Demucs.")
            if preguntar("¿Aplicar Demucs (separar voz de música)?", rec_demucs):
                dir_demucs = os.path.join(dir_trabajo, "demucs")
                ruta_vocals = aplicar_demucs(ruta_actual, dir_demucs)

                ruta_actual = os.path.join(dir_trabajo, "02_vocals.wav")
                shutil.copy(ruta_vocals, ruta_actual)
                procesos["demucs"] = True

                print("\n--- RE-ANALIZANDO EL STEM DE VOZ (TRAS DEMUCS) ---")
                metricas_actuales = analizar(ruta_actual)
                perfil = generar_perfil(metricas_actuales)
            else:
                print("Demucs no aplicado.")
                metricas_actuales = metricas_originales
        else:
            print("Demucs no disponible: se omite.")
            metricas_actuales = metricas_originales

        # PASO 3: Normalización (se pregunta siempre; defecto = no)
        # Sin recomendación automática: no hay criterio fiable, decide el usuario (defecto: no)
        if preguntar("¿Aplicar normalización (dynaudnorm)?", False):
            ruta_norm = os.path.join(dir_trabajo, "audio_final.flac")
            normalizar_audio(ruta_actual, ruta_norm)
            ruta_actual = ruta_norm
            procesos["normalizacion"] = True

            print("\n--- RE-ANALIZANDO AUDIO FINAL NORMALIZADO ---")
            metricas_actuales = analizar(ruta_actual)
        else:
            print("Normalización no aplicada.")

        # Sin normalización: copia con su extensión real (sin reconvertir) como audio_final
        if not procesos["normalizacion"]:
            ruta_final = os.path.join(dir_trabajo, "audio_final" + os.path.splitext(ruta_actual)[1])
            shutil.copy(ruta_actual, ruta_final)
            ruta_actual = ruta_final

        # Guardar JSON final
        salida_json = os.path.join(dir_trabajo, "perfil.json")
        
        # Extraer los tramos ANTES de limpiar los diccionarios
        tramos_finales = metricas_actuales.get("tramos_comparacion", [])
        mostrar_tramos(tramos_finales, metricas_actuales.get("_avisos_tramos"))
        
        # Limpiar los tramos de los diccionarios de análisis para no duplicarlos
        metricas_originales.pop("tramos_comparacion", None)
        metricas_actuales.pop("tramos_comparacion", None)
        metricas_originales.pop("_avisos_tramos", None)
        metricas_actuales.pop("_avisos_tramos", None)
        # Los flags reflejan lo realmente aplicado, no la recomendación del último análisis
        perfil["aplicar_demucs"] = procesos["demucs"]
        perfil["aplicar_normalizacion"] = procesos["normalizacion"]
        perfil.pop("demucs_incierto", None)

        datos_finales = {
            "audio_final": os.path.abspath(ruta_actual),
            "procesos_aplicados": procesos,
            "analisis_original": metricas_originales,
            "analisis_final": metricas_actuales,
            "tramos_comparacion": tramos_finales,
            "parametros_whisper": perfil
        }
        with open(salida_json, "w", encoding="utf-8") as f:
            json.dump(datos_finales, f, indent=2, ensure_ascii=False)
            
        print(f"\n[✓] Perfil guardado en: {salida_json}")
        print(f"[✓] Audio final para Whisper en: {ruta_actual}")

    except KeyboardInterrupt:
        print("\nCancelado.")
