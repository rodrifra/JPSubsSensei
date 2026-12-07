#!/usr/bin/env python3
"""
extraer_srt.py
Extrae subtítulos en japonés de un audio ya procesado usando faster-whisper.

Usa el perfil generado por analyze_audio.py. Tiene tres modos:
  - Transcripción completa (por defecto).
  - Prueba sobre una franja de la película (--desde / --hasta, en hh:mm:ss).
  - Comparación rápida de modelos sobre los tramos del perfil (--comparar).

Uso:
    python extraer_srt.py <ruta_al_perfil.json> [opciones]

Opciones:
    --modelo MODELO       Modelo para la transcripción: large-v3, large-v3-turbo (default),
                          distil-medium. (Ignorado con --comparar.)
    --desde HH:MM:SS      Transcribe solo desde este instante de la película.
    --hasta HH:MM:SS      Transcribe solo hasta este instante. Con --desde y/o --hasta el
                          resultado es una PRUEBA: se guarda en
                          <nombre>_prueba_<desde>_<hasta>.srt, sin tocar el SRT completo, y
                          sus tiempos son los de la película (para verlos en el reproductor).
    --comparar            Transcribe los tramos del perfil con large-v3 y large-v3-turbo y
                          muestra solo las diferencias de texto. No se combina con
                          --desde/--hasta.
    --detalle             Con --comparar, imprime también todas las líneas con tiempos.

Parámetros de Whisper (clave "parametros_whisper" del perfil, editables a mano):
    condition_on_previous_text, no_speech_threshold, log_prob_threshold,
    compression_ratio_threshold, no_repeat_ngram_size, hallucination_silence_threshold,
    chunk_length, vad_filter y vad_parameters (threshold, neg_threshold,
    min_speech_duration_ms, max_speech_duration_s, min_silence_duration_ms, speech_pad_ms).
    Si una clave falta o vale null, Whisper usa su valor por defecto. Las claves
    desconocidas se avisan; los valores de tipo incorrecto detienen la ejecución antes de
    cargar el modelo.

Ejemplos:
    # Transcripción completa (usa turbo por defecto)
    python extraer_srt.py /tmp/JPSubsSensei_Peli/perfil.json

    # Probar los parámetros del perfil en una franja de 10 minutos
    python extraer_srt.py /tmp/JPSubsSensei_Peli/perfil.json --desde 00:20:00 --hasta 00:30:00

    # Comparar V3 vs Turbo en los tramos del perfil
    python extraer_srt.py /tmp/JPSubsSensei_Peli/perfil.json --comparar
"""

import os
import sys
import time
import json
import argparse
import subprocess
import re
import difflib
import wave

# Bloqueo de red para HuggingFace Hub (modelo ya descargado localmente)
os.environ["HF_HUB_OFFLINE"] = "1"

from dataclasses import fields as campos_dataclass, is_dataclass

from faster_whisper import WhisperModel
try:
    from faster_whisper.vad import VadOptions
except ImportError:  # sin ese módulo no se validan las claves de vad_parameters
    VadOptions = None

def fijar_ld_library_path_nvidia():
    """
    Detecta y fija LD_LIBRARY_PATH usando las rutas que reporta pip
    para los paquetes de NVIDIA instalados en el venv.
    """
    try:
        import nvidia.cublas.lib
        import nvidia.cudnn.lib
        
        cublas_path = os.path.dirname(nvidia.cublas.lib.__file__)
        cudnn_path = os.path.dirname(nvidia.cudnn.lib.__file__)
        
        os.environ["LD_LIBRARY_PATH"] = f"{cublas_path}:{cudnn_path}:" + os.environ.get("LD_LIBRARY_PATH", "")
        return
    except ImportError:
        pass

    # Fallback por si los imports fallan (menos fiable)
    venv_base = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv")
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    cudnn_path = os.path.join(venv_base, "lib", py_ver, "site-packages", "nvidia", "cudnn", "lib")
    cublas_path = os.path.join(venv_base, "lib", py_ver, "site-packages", "nvidia", "cublas", "lib")

    if os.path.exists(cudnn_path) and os.path.exists(cublas_path):
        os.environ["LD_LIBRARY_PATH"] = cudnn_path + ":" + cublas_path + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    else:
        print("ADVERTENCIA: No se pudieron localizar las librerías NVIDIA por import ni por ruta fija.")


# === MODELOS DISPONIBLES ===
# Rutas relativas al directorio del script, no al directorio de trabajo.
DIR_MODELOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODELOS = {
    "large-v3":       os.path.join(DIR_MODELOS, "large-v3"),
    "large-v3-turbo": os.path.join(DIR_MODELOS, "large-v3-turbo"),
    "distil-medium":  os.path.join(DIR_MODELOS, "distil-medium-int8"),
}


def format_timestamp(seconds: float) -> str:
    """Convierte segundos (float) a HH:MM:SS,mmm sin bug de truncado."""
    total_ms  = int(round(seconds * 1000))
    millis    = total_ms % 1000
    total_seg = total_ms // 1000
    secs      = total_seg % 60
    total_min = total_seg // 60
    mins      = total_min % 60
    hours     = total_min // 60
    return f"{hours:02}:{mins:02}:{secs:02},{millis:03}"


def es_musica(seg, umbral_no_speech: float, min_duracion: float = 10.0) -> bool:
    duracion = seg.end - seg.start
    return seg.no_speech_prob > umbral_no_speech and duracion > min_duracion


# Claves de `parametros_whisper` que se pasan a model.transcribe, con su tipo esperado.
# Si una clave falta o vale null, Whisper usa su valor por defecto.
PARAMS_PERFIL = {
    "condition_on_previous_text": bool,
    "no_speech_threshold": (int, float),
    "log_prob_threshold": (int, float),
    "compression_ratio_threshold": (int, float),
    "no_repeat_ngram_size": int,
    "hallucination_silence_threshold": (int, float),
    "chunk_length": int,
}
# Claves que analyze_audio.py guarda en el mismo bloque y que no son de Whisper.
CLAVES_META = {"aplicar_demucs", "aplicar_normalizacion", "demucs_incierto"}


def _tipo_ok(valor, tipo):
    if isinstance(valor, bool):  # bool es subclase de int: solo vale donde se espera bool
        return tipo is bool
    return isinstance(valor, tipo)


def _nombre_tipo(tipo):
    if isinstance(tipo, tuple):
        return "un número"
    return {"bool": "true/false", "int": "un entero"}.get(tipo.__name__, tipo.__name__)


def construir_params(params_json, beam):
    """
    Traduce `parametros_whisper` del perfil a argumentos de model.transcribe.
    Valida los tipos y las claves de vad_parameters (termina con error si algo es inválido,
    antes de cargar el modelo) y avisa de las claves desconocidas.
    """
    errores = []
    params = {
        "language": "ja",
        "task": "transcribe",
        "beam_size": beam,
        "condition_on_previous_text": True,
        "word_timestamps": True,
    }

    for clave, tipo in PARAMS_PERFIL.items():
        valor = params_json.get(clave)
        if valor is None:
            continue
        if not _tipo_ok(valor, tipo):
            errores.append(f"'{clave}' = {valor!r}: se esperaba {_nombre_tipo(tipo)}")
            continue
        params[clave] = valor

    vad_filter = params_json.get("vad_filter")
    if vad_filter is not None:
        if not isinstance(vad_filter, bool):
            errores.append(f"'vad_filter' = {vad_filter!r}: se esperaba true/false")
        else:
            params["vad_filter"] = vad_filter
            vad_params = params_json.get("vad_parameters")
            if vad_filter and vad_params:
                if not isinstance(vad_params, dict):
                    errores.append("'vad_parameters' debe ser un objeto")
                else:
                    if VadOptions is not None and is_dataclass(VadOptions):
                        validas = {c.name for c in campos_dataclass(VadOptions)}
                        malas = sorted(set(vad_params) - validas)
                        if malas:
                            errores.append(f"'vad_parameters' tiene claves no válidas {malas}. "
                                           f"Válidas: {sorted(validas)}")
                    params["vad_parameters"] = vad_params

    desconocidas = sorted(set(params_json) - set(PARAMS_PERFIL) - CLAVES_META - {"vad_filter", "vad_parameters"})
    if desconocidas:
        print(f"[AVISO] Claves de parametros_whisper no reconocidas (se ignoran): {desconocidas}")

    if errores:
        print("[ERROR] Parámetros del perfil no válidos:")
        for e in errores:
            print(f"  - {e}")
        sys.exit(1)
    return params


def parsear_hms(texto):
    """hh:mm:ss (opcionalmente con .mmm) -> segundos. Para argparse."""
    m = re.fullmatch(r"(\d{1,3}):([0-5]?\d):([0-5]?\d)(\.\d{1,3})?", texto.strip())
    if not m:
        raise argparse.ArgumentTypeError(f"formato inválido '{texto}': usa hh:mm:ss (p. ej. 00:20:30)")
    h, mi, sec, frac = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(sec) + (float(frac) if frac else 0.0)


def formatear_hms(seconds, sep=":"):
    total = int(round(seconds))
    return f"{total // 3600:02d}{sep}{(total % 3600) // 60:02d}{sep}{total % 60:02d}"


def cortar_audio(ruta_audio, inicio, fin, destino):
    """Extrae [inicio, fin] (segundos; fin=None = hasta el final) a WAV mono de 16 kHz."""
    cmd = ["ffmpeg", "-y", "-ss", str(inicio)]
    if fin is not None:
        cmd += ["-to", str(fin)]
    cmd += ["-i", ruta_audio, "-ar", "16000", "-ac", "1", destino]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, errors="replace")
    except FileNotFoundError:
        print("[ERROR] ffmpeg no está instalado o no está en el PATH (sudo apt install ffmpeg).")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        cola = "\n".join((e.stderr or "").strip().splitlines()[-15:])
        print(f"[ERROR] ffmpeg falló al extraer el audio (código {e.returncode}).\n{cola}")
        sys.exit(1)
    try:
        with wave.open(destino) as w:
            vacio = w.getnframes() == 0
    except (wave.Error, EOFError, FileNotFoundError):
        vacio = True
    if vacio:
        print(f"[ERROR] No hay audio en [{formatear_hms(inicio)} - "
              f"{formatear_hms(fin) if fin is not None else 'fin'}]: ¿está fuera de la duración?")
        sys.exit(1)


def cargar_modelo(nombre_modelo, compute_type="float16"):
    fijar_ld_library_path_nvidia()
    model_path = MODELOS[nombre_modelo]
    print(f"[whisper] Cargando modelo '{nombre_modelo}' desde '{model_path}'...")
    return WhisperModel(model_path, device="cuda", compute_type=compute_type)


_RE_PUNT = re.compile(r"[\s、。，,.!！?？…・「」『』（）()~〜\-]")


def marcar_diferencias(a, b):
    """Compara dos textos carácter a carácter. Devuelve (a_marcado, b_marcado, similitud 0-1),
    con las partes que difieren entre ⟦ ⟧."""
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    ra, rb = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            ra.append(a[i1:i2])
            rb.append(b[j1:j2])
        else:
            if i2 > i1:
                ra.append("⟦" + a[i1:i2] + "⟧")
            if j2 > j1:
                rb.append("⟦" + b[j1:j2] + "⟧")
    return "".join(ra), "".join(rb), sm.ratio()


def mostrar_comparacion(tramos, res_a, res_b, t_a, t_b, detalle=False,
                        nombre_a="large-v3", nombre_b="large-v3-turbo"):
    """
    Muestra la comparación por tramo: nº de segmentos de cada modelo y diferencias de texto
    (ignorando espacios y puntuación). Cada resultado es una lista de (inicio, fin, texto).
    Con detalle=True imprime además todas las líneas con sus tiempos.
    """
    print("\n" + "=" * 80)
    print("=== RESULTADOS DE LA COMPARACIÓN ===")
    print("=" * 80)
    print(f"Tiempo de transcripción: {nombre_a} {t_a:.1f}s | {nombre_b} {t_b:.1f}s")
    print("(Texto comparado sin espacios ni puntuación; ⟦ ⟧ marca lo que difiere)\n")

    con_dif, sims, seg_a, seg_b = 0, [], 0, 0
    for i, t in enumerate(tramos):
        a, b = res_a[i], res_b[i]
        seg_a += len(a)
        seg_b += len(b)
        ta = _RE_PUNT.sub("", "".join(x[2] for x in a))
        tb = _RE_PUNT.sub("", "".join(x[2] for x in b))
        ma, mb, sim = marcar_diferencias(ta, tb)
        sims.append(sim)
        print(f"--- TRAMO {i+1} (min {t['start']/60:.1f}) --- "
              f"segmentos: {nombre_a}={len(a)} {nombre_b}={len(b)} | similitud {sim:.0%}")
        if ta == tb:
            print(f"  Texto idéntico: {ta if ta else '(sin texto)'}")
        else:
            con_dif += 1
            print(f"  [{nombre_a}] {ma}")
            print(f"  [{nombre_b}] {mb}")
        if detalle:
            for nombre, segs in ((nombre_a, a), (nombre_b, b)):
                print(f"\n  Líneas de {nombre}:")
                for ini, fin, texto in segs:
                    print(f"    [{format_timestamp(ini)} -> {format_timestamp(fin)}] {texto}")
        print()

    if tramos:
        print("-" * 80)
        print(f"Resumen: {con_dif}/{len(tramos)} tramos con diferencias de texto | "
              f"similitud media {sum(sims)/len(sims):.0%} | "
              f"segmentos totales {nombre_a}={seg_a} {nombre_b}={seg_b}")


def comparar_modelos(perfil, args):
    ruta_audio = perfil["audio_final"]
    tramos = perfil.get("tramos_comparacion", [])
    
    if not tramos:
        print("Error: No hay 'tramos_comparacion' en el perfil. Ejecuta analyze_audio.py primero.")
        sys.exit(1)

    print(f"=== MODO COMPARACIÓN ===")
    print(f"Audio: {ruta_audio}")
    print(f"Tramos a comparar: {len(tramos)}\n")

    params_base = construir_params(perfil.get("parametros_whisper", {}), args.beam)
    print(f"[whisper] Parámetros (los del perfil): {params_base}\n")

    # Los WAV de los tramos se crean junto al perfil y se borran siempre al terminar,
    # también si la comparación falla o se interrumpe.
    dir_perfil = os.path.dirname(os.path.abspath(args.perfil))
    rutas_temporales = []
    try:
        # Extraer los fragmentos (16 kHz) al directorio del perfil; se borran al terminar
        print("Extrayendo fragmentos de audio...")
        for i, t in enumerate(tramos):
            ruta_tmp = os.path.join(dir_perfil, f"tramo_{i}.wav")
            rutas_temporales.append(ruta_tmp)
        
            cortar_audio(ruta_audio, t["start"], t["end"], ruta_tmp)

        # Función auxiliar para transcribir los 5 tramos con un modelo
        def procesar_con_modelo(nombre_modelo):
            model = cargar_modelo(nombre_modelo, args.compute)
            resultados = []
            t0 = time.time()
        
            for i, ruta_tmp in enumerate(rutas_temporales):
                print(f"  [{nombre_modelo}] Procesando tramo {i+1}/{len(tramos)} (seg {tramos[i]['start']:.1f} - {tramos[i]['end']:.1f})...")
                segments, _ = model.transcribe(ruta_tmp, **params_base)
            
                texto_tramo = []
                for seg in segments:
                    if seg.text.strip():
                        inicio = seg.words[0].start if seg.words else seg.start
                        texto_tramo.append((inicio, seg.end, seg.text.strip()))
            
                resultados.append(texto_tramo)
        
            t_trans = time.time() - t0

            # Liberar VRAM
            del model
            import torch
            torch.cuda.empty_cache()
        
            return resultados, t_trans

        print("\n--- PROCESANDO CON large-v3 ---")
        res_v3, t_v3 = procesar_con_modelo("large-v3")

        print("\n--- PROCESANDO CON large-v3-turbo ---")
        res_turbo, t_turbo = procesar_con_modelo("large-v3-turbo")

        mostrar_comparacion(tramos, res_v3, res_turbo, t_v3, t_turbo, args.detalle)
    finally:
        for ruta in rutas_temporales:
            if os.path.exists(ruta):
                os.remove(ruta)


def transcribir_completo(perfil, args):
    ruta_audio = perfil["audio_final"]
    params_json = perfil.get("parametros_whisper", {})
    params = construir_params(params_json, args.beam)  # valida antes de cargar el modelo

    # Franja de prueba (--desde / --hasta): se corta el audio y los tiempos del SRT se
    # desplazan para que coincidan con los de la película.
    modo_franja = args.desde is not None or args.hasta is not None
    desde = args.desde or 0.0
    hasta = args.hasta

    # Determinar ruta de salida del SRT
    dir_perfil = os.path.dirname(os.path.abspath(args.perfil))
    nombre_base = os.path.basename(dir_perfil)
    if nombre_base.startswith("JPSubsSensei_"):
        nombre_base = nombre_base.replace("JPSubsSensei_", "")
    if modo_franja:
        fin_txt = formatear_hms(hasta, "-") if hasta is not None else "fin"
        sufijo = f"_prueba_{formatear_hms(desde, '-')}_{fin_txt}"
    else:
        sufijo = ""
    ruta_salida = os.path.join(dir_perfil, f"{nombre_base}{sufijo}.srt")

    print(f"[INFO] Audio: {ruta_audio}")
    print(f"[INFO] SRT de salida: {ruta_salida}")
    if modo_franja:
        print(f"[INFO] PRUEBA sobre la franja {formatear_hms(desde)} - "
              f"{formatear_hms(hasta) if hasta is not None else 'fin'} "
              f"(los tiempos del SRT son los de la película)")

    ruta_franja = None
    try:
        if modo_franja:
            ruta_franja = os.path.join(dir_perfil, "franja_prueba.wav")
            print("[INFO] Extrayendo la franja de audio...")
            cortar_audio(ruta_audio, desde, hasta, ruta_franja)

        model = cargar_modelo(args.modelo, args.compute)

        print(f"[whisper] Parámetros finales: {params}")
        print(f"[whisper] Procesando...")

        t_inicio = time.time()
        segments, info = model.transcribe(ruta_franja or ruta_audio, **params)
        print(f"[whisper] Idioma detectado: {info.language} (probabilidad: {info.language_probability:.2%})")

        idx = 1
        descartados = 0
        no_speech_umbral = params_json.get("no_speech_threshold", 1.0)

        with open(ruta_salida, "w", encoding="utf-8") as f:
            for seg in segments:
                texto = seg.text.strip()
                if not texto:
                    continue

                if no_speech_umbral < 1.0 and es_musica(seg, no_speech_umbral):
                    descartados += 1
                    continue

                inicio_real = seg.words[0].start if seg.words else seg.start
                f.write(f"{idx}\n")
                f.write(f"{format_timestamp(inicio_real + desde)} --> {format_timestamp(seg.end + desde)}\n")
                f.write(f"{texto}\n\n")
                idx += 1

                if idx % 20 == 1:
                    elapsed = time.time() - t_inicio
                    print(f"  [{elapsed:6.1f}s] {idx-1} segmentos escritos...")

        t_total = time.time() - t_inicio
        print(f"\n[✓] Transcripción completada en {t_total:.1f}s")
        print(f"[✓] {idx-1} segmentos → '{ruta_salida}'")
        if descartados:
            print(f"[✓] {descartados} segmentos descartados")
    finally:
        if ruta_franja and os.path.exists(ruta_franja):
            os.remove(ruta_franja)


def parsear_args():
    p = argparse.ArgumentParser(description="Extrae SRT o compara modelos usando el perfil.")
    p.add_argument("perfil", help="Ruta al fichero perfil.json")
    p.add_argument("--modelo", "-m", default="large-v3", choices=list(MODELOS.keys()),
        help="Modelo Whisper para transcripción completa (default: large-v3)")
    p.add_argument("--beam", type=int, default=5, help="Beam size (default: 5)")
    p.add_argument("--compute", default="float16", choices=["float16", "int8_float16", "int8"],
        help="Tipo de cómputo (default: float16)")
    p.add_argument("--comparar", action="store_true", 
        help="En lugar de transcribir todo, compara large-v3 y turbo en los tramos del perfil.")
    p.add_argument("--detalle", action="store_true",
        help="Con --comparar, imprime además todas las líneas de cada modelo con sus tiempos.")
    p.add_argument("--desde", type=parsear_hms, default=None, metavar="HH:MM:SS",
        help="Transcribe solo desde este instante (modo prueba; no sobrescribe el SRT completo).")
    p.add_argument("--hasta", type=parsear_hms, default=None, metavar="HH:MM:SS",
        help="Transcribe solo hasta este instante (modo prueba).")
    return p.parse_args()


def main():
    args = parsear_args()

    if not os.path.exists(args.perfil):
        print(f"Error: No existe el perfil '{args.perfil}'")
        sys.exit(1)

    with open(args.perfil, "r", encoding="utf-8") as f:
        perfil = json.load(f)

    if not perfil.get("audio_final") or not os.path.exists(perfil["audio_final"]):
        print(f"Error: No se encuentra el audio final '{perfil.get('audio_final')}'.")
        sys.exit(1)

    if args.comparar and (args.desde is not None or args.hasta is not None):
        print("Error: --comparar no se combina con --desde/--hasta; usa uno u otro.")
        sys.exit(1)
    if args.desde is not None and args.hasta is not None and args.hasta <= args.desde:
        print("Error: --hasta debe ser posterior a --desde.")
        sys.exit(1)

    if args.comparar:
        comparar_modelos(perfil, args)
    else:
        transcribir_completo(perfil, args)


if __name__ == "__main__":
    main()
