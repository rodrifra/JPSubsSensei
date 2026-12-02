#!/usr/bin/env python3
"""
traducir_srt.py - Pipeline de traducción y estudio de SRT japonés con LLM local (Ollama)

USO BÁSICO:
  python3 traducir_srt.py pelicula.srt

PARÁMETROS:
  input                  SRT japonés limpio de entrada (obligatorio)

  --speed slow|fast      Modelo LLM a usar en todas las operaciones (excepto --analyze):
                           slow = gemma4:31b (default, mayor calidad)
                           fast = gemma4:26b (más rápido)

  --nivel A1|A2.1|A2.2|A2B1|auto
                         Nivel de adaptación kanji→hiragana:
                           auto = el script estima el nivel automáticamente (default)
                           A1/A2.1/A2.2/A2B1 = nivel forzado manualmente

  --output DIR           Directorio donde guardar los ficheros generados
                         (default: mismo directorio que el SRT de entrada)

  --chunk N              Número de bloques SRT por llamada al LLM durante la traducción
                         (default: 10). Valores menores = más llamadas pero más estables.

  --context N            Bloques previos que se pasan como contexto en cada chunk
                         para mantener coherencia de traducción (default: 5)

  --analyze              SOLO estima el nivel de la película usando gemma4:26b.
                         No genera ningún fichero. Útil para decidir el nivel antes
                         de lanzar la traducción completa.

  --analyze-bilingual    Genera los ficheros de estudio cruzando JP+ES para ejemplos
                         bilingües. Requiere --import-es.

  --import-es FILE.srt   Importa una traducción al español ya existente (SRT).
                         Usa los timestamps del SRT español. No traduce, solo:
                           - Adapta el japonés al nivel (kanji→hiragana)
                           - Genera el SRT dual y los ficheros de estudio

  --solo-jp              Genera adicionalmente un SRT solo en japonés adaptado al nivel
                         (kanjis del nivel mantenidos, resto en hiragana).
                         Fichero: <nombre>_<nivel>_jp.srt

  --pelicula TITULO      Titulo de la pelicula para buscar la sinopsis en Wikipedia.
                         Se usa como contexto en la traduccion para mejorar coherencia
                         de nombres, lugares y tono.
                         Default: nombre del fichero SRT sin extension (con aviso).

  --anio ANIO            Anio de estreno para afinar la busqueda en Wikipedia y evitar
                         colisiones con peliculas del mismo titulo.
                         Default: ninguno (con aviso).

FICHEROS GENERADOS (según modo):
  <nombre>_<nivel>.srt              SRT dual JP (arriba) + ES (abajo)
  <nombre>_<nivel>_es.srt           SRT solo español (generado siempre)
  <nombre>_<nivel>_jp.srt           SRT solo japonés adaptado (con --solo-jp)
  gramatica_<nombre>_<nivel>.txt    Patrones gramaticales del nivel encontrados
  vocabulario_<nombre>_<nivel>.txt  Vocabulario y giros especiales del nivel
  readme_<nombre>_<nivel>.txt       Resumen del nivel, temática y recomendación

EJEMPLOS:
  # Estimar nivel antes de traducir
  python3 traducir_srt.py pelicula.srt --analyze

  # Traduccion completa con nivel automatico y sinopsis de Wikipedia
  python3 traducir_srt.py Tampopo.srt --pelicula "Tampopo" --anio 1985

  # Importar traduccion existente, generar SRT dual y solo-JP
  python3 traducir_srt.py pelicula.srt --import-es pelicula_es.srt --solo-jp

  # Traduccion rapida forzando nivel A2.1
  python3 traducir_srt.py pelicula.srt --speed fast --nivel A2.1 --pelicula "Mi pelicula" --anio 2020

  # Solo analisis bilingue (ya tienes JP y ES)
  python3 traducir_srt.py pelicula.srt --import-es pelicula_es.srt --analyze-bilingual

  # Sin parametros de pelicula (busca por nombre de fichero, muestra aviso)
  python3 traducir_srt.py TokyoStory.srt
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

# ─────────────────────────── Configuración ───────────────────────────

OLLAMA_URL   = "http://localhost:11434/api/generate"
MODEL_SLOW   = "gemma4:31b"
MODEL_FAST   = "gemma4:26b"
MODEL_QWEN   = "qwen3.8:27b"
MODEL_ANALYZE = "gemma4:26b"  # --analyze siempre usa el modelo rápido

# Ficheros de referencia en subdirectorio niveles/ junto al script
SCRIPT_DIR = Path(__file__).parent
REF_DIR    = SCRIPT_DIR / "niveles"

def ref_vocab(nivel: str) -> Path:
    """Ruta al fichero de vocabulario (+ kanjis) del nivel exacto."""
    return REF_DIR / f"vocabulario_{nivel}.txt"

def ref_grammar(nivel: str) -> Path:
    """Ruta al fichero de gramática del nivel exacto."""
    return REF_DIR / f"gramatica_{nivel}.txt"

# Orden de niveles (para cortes acumulativos)
NIVELES = ["A1", "A2.1", "A2.2", "A2B1"]

# Wikipedia
WIKIPEDIA_API_EN  = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_API_ES  = "https://es.wikipedia.org/w/api.php"
WIKIPEDIA_HEADERS = {"User-Agent": "traducir-srt/1.0 (subtitulos-local@local)"}


# ─────────────────────────── SRT parsing ───────────────────────────

def parse_srt(path: Path) -> list[dict]:
    """Parsea un fichero SRT y devuelve lista de bloques {num, ts, lines}."""
    text = path.read_text(encoding="utf-8-sig")
    blocks = []
    for chunk in re.split(r"\n{2,}", text.strip()):
        chunk = chunk.strip()
        if not chunk:
            continue
        lines = chunk.splitlines()
        if len(lines) < 2:
            continue
        num = lines[0].strip()
        ts  = lines[1].strip()
        txt = "\n".join(lines[2:]).strip()
        if not re.match(r"\d+:\d+:\d+", ts):
            continue
        blocks.append({"num": num, "ts": ts, "lines": txt})
    return blocks


def write_srt_dual(bloques_jp: list[dict], traducciones: list[str],
                   timestamps: list[str], nums: list[str], path: Path):
    """
    Escribe SRT dual: cada bloque se repite dos veces con el mismo número.
    JP arriba con {\\an8}, ES abajo con {\\an2} (posición default).
    Kodi y reproductores compatibles muestran ambas líneas simultáneamente.
    """
    out = []
    for jp_b, es_text, ts, num in zip(bloques_jp, traducciones, timestamps, nums):
        # Bloque japonés - arriba
        out.extend([num, ts, r"{\an8}" + jp_b["lines"], ""])
        # Mismo número - español abajo
        out.extend([num, ts, r"{\an2}" + es_text, ""])
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"[OK] SRT dual: {path}")


def write_srt_jp(bloques_jp: list[dict], path: Path):
    """Escribe SRT solo japonés adaptado al nivel, sin tags de posición."""
    out = []
    for b in bloques_jp:
        out.extend([b["num"], b["ts"], b["lines"], ""])
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"[OK] SRT solo JP: {path}")


def write_srt_es(traducciones: list[str], timestamps: list[str],
                 nums: list[str], path: Path):
    """Escribe SRT solo en español, para uso sin estudio de japonés."""
    out = []
    for es_text, ts, num in zip(traducciones, timestamps, nums):
        out.extend([num, ts, es_text, ""])
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"[OK] SRT solo ES: {path}")


def _leer_es_de_srt_dual(path_dual: Path, bloques_jp_orig: list[dict]) -> list[dict]:
    """
    Lee un SRT dual ya generado y extrae los bloques en español.
    El SRT dual tiene bloques alternos: JP (con {\\an8}) y ES (con {\\an2}).
    Devuelve lista de bloques {num, ts, lines} con el texto español.
    Si no cuadra el número de bloques con bloques_jp_orig, avisa y usa lo que haya.
    """
    todos = parse_srt(path_dual)
    # Los bloques ES son los que NO tienen {\an8}
    bloques_es = [b for b in todos if not b["lines"].startswith(r"{\an8}")]
    if len(bloques_es) != len(bloques_jp_orig):
        print(
            f"[WARN] Bloques ES en SRT dual ({len(bloques_es)}) != "
            f"bloques JP originales ({len(bloques_jp_orig)}). "
            f"Puede haber desajuste en los ficheros de estudio.",
            file=sys.stderr
        )
    return bloques_es


# ─────────────────────────── Checkpoint ───────────────────────────

def checkpoint_path(output_dir: Path, nombre: str, etapa: str) -> Path:
    """Devuelve la ruta del fichero de checkpoint para una etapa."""
    return output_dir / f".ckpt_{nombre}_{etapa}.json"


def load_checkpoint(path: Path) -> dict | None:
    """Carga un checkpoint si existe."""
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            print(f"[INFO] Checkpoint encontrado: {path.name} ({len(data.get('data', []))} entradas)")
            return data
        except Exception:
            pass
    return None


def save_checkpoint(path: Path, data: list, meta: dict = None):
    """Guarda progreso parcial en disco."""
    payload = {"data": data}
    if meta:
        payload["meta"] = meta
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def clear_checkpoint(path: Path):
    """Elimina el fichero de checkpoint al terminar correctamente."""
    if path.exists():
        path.unlink()


# ─────────────────────────── Ficheros de referencia ───────────────────────────

def load_ref(path: Path) -> str:
    """
    Carga un fichero de referencia por nivel (vocabulario_<nivel>.txt o gramatica_<nivel>.txt).
    Devuelve el contenido completo como string, o string vacío si no existe.
    """
    if not path.exists():
        print(f"[WARN] Fichero de referencia no encontrado: {path}", file=sys.stderr)
        return ""
    return path.read_text(encoding="utf-8")


def load_ref_vocab(path: Path) -> str:
    """
    Igual que load_ref pero filtra las líneas sin traducción.
    Las líneas kanji|hiragana| (sin tercer campo) son solo para hiragana,
    no deben pasarse al prompt de vocabulario.
    """
    text = load_ref(path)
    lines = []
    for line in text.splitlines():
        if line.startswith("###") or not line.strip():
            lines.append(line)
            continue
        campos = line.split("|")
        if len(campos) >= 3 and campos[2].strip():
            lines.append(line)
        elif "|" not in line:
            lines.append(line)  # líneas sin pipes (comentarios, etc.)
    return "\n".join(lines)


def kanjis_del_nivel(nivel: str) -> set[str]:
    """
    Devuelve el conjunto de palabras con kanji permitidos en el nivel indicado.
    Lee únicamente vocabulario_<nivel>.txt — ese fichero ya incluye los kanjis
    de niveles anteriores como entradas sin traducción (kanji|kana|).
    Formato de cada línea: kanji|hiragana|traduccion  o  |kana|traduccion (sin kanji)
    """
    kanjis = set()
    text = load_ref(ref_vocab(nivel))
    for line in text.splitlines():
        if line.startswith("###") or not line.strip():
            continue
        campos = line.split("|")
        if len(campos) < 2:
            continue
        kanji = campos[0].strip()
        if kanji:
            kanjis.add(kanji)
    return kanjis



# ─────────────────────────── Wikipedia ───────────────────────────

def obtener_plot_wikipedia(pelicula: str, anio: int | None) -> tuple[str, str]:
    """
    Busca la sinopsis y el género de la pelicula en Wikipedia (EN primero, ES si no encuentra).
    Devuelve (plot, genero). Cualquiera puede ser string vacío si no se encuentra.
    """
    query = f"{pelicula} {anio} film" if anio else f"{pelicula} film"

    for api_url, lang in [(WIKIPEDIA_API_EN, "en"), (WIKIPEDIA_API_ES, "es")]:
        try:
            # Buscar pagina
            r = requests.get(api_url, params={
                "action":   "query",
                "list":     "search",
                "srsearch": query,
                "format":   "json",
                "srlimit":  1,
            }, headers=WIKIPEDIA_HEADERS, timeout=15)
            resultados = r.json().get("query", {}).get("search", [])
            if not resultados:
                continue

            titulo = resultados[0]["title"]

            # Obtener wikitext de la página completa (para extraer infobox con género)
            r_full = requests.get(api_url, params={
                "action": "parse",
                "page":   titulo,
                "prop":   "wikitext|sections",
                "format": "json",
            }, headers=WIKIPEDIA_HEADERS, timeout=15)
            parse_data  = r_full.json().get("parse", {})
            wikitext_full = parse_data.get("wikitext", {}).get("*", "")
            secciones     = parse_data.get("sections", [])

            # Extraer género de la infobox
            genero = ""
            m_genre = re.search(
                r"\|\s*(?:genre|genres|género|genero)\s*=\s*([^\n|}{]+)",
                wikitext_full, re.IGNORECASE
            )
            if m_genre:
                raw = m_genre.group(1)
                # Limpiar markup: [[Drama romántico|Drama romántico]] → Drama romántico
                raw = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", raw)
                raw = re.sub(r"\{\{[^}]*\}\}", "", raw)
                raw = re.sub(r"<[^>]+>", "", raw)
                raw = re.sub(r"'{2,3}", "", raw)
                # Normalizar separadores (*, <br>, saltos) a coma
                raw = re.sub(r"\s*[*<br>]\s*|\s*\n\s*", ", ", raw)
                genero = re.sub(r",\s*,", ",", raw).strip().strip(",").strip()
                if genero:
                    print(f"[INFO] Género extraído de Wikipedia: {genero}")

            # Buscar seccion Plot / Argumento / Synopsis / Sinopsis
            seccion_idx = None
            for sec in secciones:
                if sec.get("line", "").lower() in ("plot", "argumento", "synopsis", "sinopsis"):
                    seccion_idx = sec["index"]
                    break

            if seccion_idx is None:
                if genero:
                    # Al menos tenemos el género, devolver sin plot
                    print(f"[WARN] No se encontró sección Plot en Wikipedia ({lang})", file=sys.stderr)
                    return "", genero
                continue

            # Obtener texto de la seccion Plot
            r = requests.get(api_url, params={
                "action":  "parse",
                "page":    titulo,
                "prop":    "wikitext",
                "section": seccion_idx,
                "format":  "json",
            }, headers=WIKIPEDIA_HEADERS, timeout=15)
            wikitext = r.json().get("parse", {}).get("wikitext", {}).get("*", "")

            # Limpiar markup basico
            texto = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", wikitext)
            texto = re.sub(r"\{\{[^}]*\}\}", "", texto)
            texto = re.sub(r"'{2,3}", "", texto)
            texto = re.sub(r"<[^>]+>", "", texto)
            texto = re.sub(r"\n{3,}", "\n\n", texto).strip()

            if len(texto) > 200:
                print(f"[INFO] Plot Wikipedia obtenido ({lang}, {len(texto)} chars): {titulo}")
                return texto, genero

        except Exception as e:
            print(f"[WARN] Wikipedia ({lang}): {e}", file=sys.stderr)
            continue

    print("[WARN] No se encontro plot en Wikipedia — continuando sin contexto", file=sys.stderr)
    return "", ""


def resumir_plot(plot: str, pelicula: str, genero: str = "") -> tuple[str, str]:
    """
    Resume el plot de Wikipedia en 3-4 frases utiles como contexto de traduccion.
    Devuelve (resumen, genero). El género se pasa tal cual si ya viene de Wikipedia;
    si no, el LLM lo infiere del plot.
    Usa siempre MODEL_FAST (gemma4:26b) — tarea simple que no requiere maxima calidad.
    """
    if not plot and not genero:
        return "", ""

    if not plot:
        return "", genero

    print(f"[INFO] Generando resumen de sinopsis con {MODEL_FAST}...")
    genero_instruccion = (
        f"El género de la película es: {genero}. Inclúyelo en el resumen." if genero
        else "Incluye el género de la película en el resumen."
    )
    prompt = (
        f"Resume el siguiente argumento de la pelicula '{pelicula}' en 3-4 frases. "
        f"Incluye: titulo exacto, tono, personajes principales y contexto temporal/cultural. "
        f"{genero_instruccion} "
        f"El resumen se usara como contexto para un traductor de subtitulos. "
        f"Escribe siempre en español de España (léxico, expresiones y ortografía peninsulares). "
        f"Responde solo con el resumen, sin explicaciones adicionales.\n\n"
        f"ARGUMENTO:\n{plot[:3000]}"
    )
    try:
        resumen = llm(prompt, MODEL_FAST)
        print(f"[INFO] Resumen generado ({len(resumen)} chars)")
        # Si no había género de Wikipedia, intentar extraerlo del resumen generado
        genero_final = genero
        if not genero_final:
            m = re.search(r"(?:género|genero|es (?:un|una))\s+([^.,;]+)", resumen, re.IGNORECASE)
            if m:
                genero_final = m.group(1).strip()
        return resumen, genero_final
    except Exception as e:
        print(f"[WARN] Error generando resumen: {e} — continuando sin resumen", file=sys.stderr)
        return "", genero


# ─────────────────────────── LLM ───────────────────────────

def llm(prompt: str, model: str) -> str:
    """
    Llama a Ollama con think:false para evitar el modo de razonamiento extendido.
    Devuelve la respuesta completa como string.
    """
    payload = {
        "model":  model,
        "prompt": prompt,
        "stream": False,
        "think":  False,      # desactiva chain-of-thought interno (campo de primer nivel)
        "keep_alive": 0,
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=300)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        print("[ERROR] No se puede conectar con Ollama. ¿Está en marcha?", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] LLM ({model}): {e}", file=sys.stderr)
        sys.exit(1)


def reparar_json(texto: str) -> str:
    """
    Intenta reparar JSON malformado producido por LLMs.
    Casos cubiertos:
      1. Salto de línea dentro de una clave  → se elimina
      2. Salto de línea dentro de un valor   → se reemplaza por espacio
      3. Coma final antes de ] o }           → se elimina
      4. Cadena sin cerrar al final          → se cierra con comilla + corchete/llave
    """
    # 1 y 2: saltos de línea dentro de cadenas JSON
    # Recorremos carácter a carácter para saber si estamos dentro de una cadena
    resultado = []
    dentro_cadena = False
    es_clave = False       # True si la cadena que estamos leyendo es una clave
    i = 0
    ultimo_dos_puntos = False  # para detectar si acabamos de abrir un valor

    while i < len(texto):
        c = texto[i]

        if c == '\\' and dentro_cadena:
            # Secuencia de escape: copiar tal cual (carácter + siguiente)
            resultado.append(c)
            if i + 1 < len(texto):
                resultado.append(texto[i + 1])
                i += 2
            else:
                i += 1
            continue

        if c == '"':
            if not dentro_cadena:
                dentro_cadena = True
                es_clave = not "".join(resultado).rstrip().endswith(":")
                inicio_cadena = len(resultado) + 1  # posición del primer char dentro de la cadena
            else:
                dentro_cadena = False
                if es_clave:
                    # Hacer strip del contenido de la clave (eliminar espacios sobrantes)
                    contenido = "".join(resultado[inicio_cadena:])
                    del resultado[inicio_cadena:]
                    resultado.extend(list(contenido.strip()))
            resultado.append(c)
            i += 1
            continue

        if dentro_cadena and c == '\n':
            if es_clave:
                # Caso 1: salto dentro de clave → eliminar
                i += 1
                continue
            else:
                # Caso 2: salto dentro de valor → espacio
                resultado.append(' ')
                i += 1
                continue

        resultado.append(c)
        i += 1

    reparado = "".join(resultado)

    # 3: comas finales antes de ] o }
    reparado = re.sub(r",\s*([}\]])", r"\1", reparado)

    # 4: cadena sin cerrar al final — buscar si hay comillas sin parear al final
    # Contar comillas no escapadas para ver si hay una cadena abierta
    sin_escape = re.sub(r'\\.',  '', reparado)  # eliminar escapes
    n_comillas = sin_escape.count('"')
    if n_comillas % 2 != 0:
        # Cadena abierta: cerrarla e intentar cerrar arrays/objetos abiertos
        reparado = reparado.rstrip()
        reparado += '"'
        # Contar llaves y corchetes sin cerrar
        abiertos = []
        for c in sin_escape:
            if c in ('{', '['):
                abiertos.append(c)
            elif c == '}' and abiertos and abiertos[-1] == '{':
                abiertos.pop()
            elif c == ']' and abiertos and abiertos[-1] == '[':
                abiertos.pop()
        for apertura in reversed(abiertos):
            reparado += '}' if apertura == '{' else ']'

    return reparado


def parse_json_response(resp: str, context: str = "") -> dict | None:
    """Intenta parsear JSON de la respuesta del LLM, limpiando fences y reparando malformados."""
    clean = re.sub(r"```(?:json)?|```", "", resp).strip()
    try:
        return json.loads(clean)
    except Exception:
        pass
    # Primer intento fallido — intentar reparar
    reparado = reparar_json(clean)
    try:
        return json.loads(reparado)
    except Exception as e:
        print(f"[WARN] Error parseando JSON {context}: {e}", file=sys.stderr)
        print(f"[WARN] Respuesta (primeros 300 chars): {resp[:300]}", file=sys.stderr)
        return None


# ─────────────────────────── Estimación de nivel ───────────────────────────

# Mapeo JLPT → Marugoto para niveles con mapeo directo (sin segunda llamada)
JLPT_A_MARUGOTO = {
    "N5": "A1",
    "N3": "A2B1",
    "N1": None,   # por encima de Marugoto disponible
}


ANALYZE_CHUNK_SIZE = 50  # bloques por chunk en --analyze (sin contexto)


def _parsear_jlpt(resp: str) -> str | None:
    """Extrae el nivel JLPT (N1-N5) de la respuesta del LLM."""
    for nivel in ["N1", "N2", "N3", "N4", "N5"]:
        if nivel in resp:
            return nivel
    return None


def _moda(valores: list[str]) -> str:
    """Devuelve el valor más frecuente de la lista. En caso de empate, el más alto (más difícil)."""
    if not valores:
        return "N3"
    orden = ["N1", "N2", "N3", "N4", "N5"]
    conteo = {v: valores.count(v) for v in set(valores)}
    max_count = max(conteo.values())
    candidatos = [v for v, c in conteo.items() if c == max_count]
    # En empate, devolver el más difícil (más bajo en el orden N1..N5)
    return min(candidatos, key=lambda x: orden.index(x) if x in orden else 99)


def _afinar_nivel(bloques: list[dict], niveles_candidatos: list[str]) -> str:
    """
    Afina entre dos niveles Marugoto próximos procesando el SRT por chunks de ANALYZE_CHUNK_SIZE.
    Devuelve el nivel Marugoto ganador por moda.
    """
    candidato_a, candidato_b = niveles_candidatos

    vocab_a   = load_ref(ref_vocab(candidato_a))
    grammar_a = load_ref(ref_grammar(candidato_a))

    vocab_b   = load_ref(ref_vocab(candidato_b))
    grammar_b = load_ref(ref_grammar(candidato_b))

    prompt_tpl = f"""Eres un experto en japonés y en el método Marugoto.
Decide si este fragmento de diálogo japonés corresponde al nivel {candidato_a} o al nivel {candidato_b}.

REFERENCIA NIVEL {candidato_a}:
Vocabulario: {vocab_a}
Gramática: {grammar_a}

REFERENCIA NIVEL {candidato_b}:
Vocabulario: {vocab_b}
Gramática: {grammar_b}

FRAGMENTO:
{{chunk_text}}

Responde ÚNICAMENTE con uno de estos dos valores exactos: {candidato_a} o {candidato_b}
No escribas nada más.
Nivel:"""

    votos = []
    total = len(bloques)
    total_chunks = -(-total // ANALYZE_CHUNK_SIZE)
    for i in range(0, total, ANALYZE_CHUNK_SIZE):
        chunk = bloques[i:i + ANALYZE_CHUNK_SIZE]
        chunk_text = "\n".join(b["lines"] for b in chunk)
        chunk_num = i // ANALYZE_CHUNK_SIZE + 1
        print(f"  [afinar] chunk {chunk_num}/{total_chunks} [{time.strftime('%H:%M:%S')}]")
        resp = llm(prompt_tpl.format(chunk_text=chunk_text), MODEL_ANALYZE).strip()
        if candidato_b in resp:
            votos.append(candidato_b)
        elif candidato_a in resp:
            votos.append(candidato_a)
        else:
            print(f"  [WARN] Afinado no concluyente en '{resp[:50]}', ignorando chunk",
                  file=sys.stderr)

    if not votos:
        print(f"[WARN] Afinado sin votos válidos, usando {candidato_a} como fallback",
              file=sys.stderr)
        return candidato_a

    # Moda de votos
    conteo_a = votos.count(candidato_a)
    conteo_b = votos.count(candidato_b)
    resultado = candidato_b if conteo_b > conteo_a else candidato_a
    print(f"  [afinar] votos: {candidato_a}={conteo_a} {candidato_b}={conteo_b} → {resultado}")
    return resultado


def estimar_nivel(bloques: list[dict]) -> tuple[str, str, str]:
    """
    Estima el nivel del SRT procesando por chunks de ANALYZE_CHUNK_SIZE bloques.
    Por cada chunk hace una llamada JLPT; el nivel final es la moda de todos los chunks.

    Fase 1: chunks → votos JLPT → moda → nivel JLPT global
    Fase 2: mapeo JLPT → Marugoto:
              N5 → A1        (directo)
              N4 → _afinar_nivel chunks A2.1 vs A2.2
              N3 → A2B1      (directo)
              N2 → _afinar_nivel chunks B1.1 vs B1.2 (si existen ficheros)
              N1 → A2B1 (máximo disponible, con aviso)

    Devuelve tupla (jlpt, marugoto, justificacion).
    """
    prompt_jlpt = """Eres un experto en japonés y en el examen JLPT.
Analiza este fragmento de diálogo japonés y estima su nivel JLPT.

Los niveles JLPT van de N5 (más fácil) a N1 (más difícil):
  N5 → vocabulario y gramática muy básicos
  N4 → elemental, estructuras simples
  N3 → intermedio, conversación cotidiana
  N2 → intermedio-alto, textos complejos
  N1 → avanzado, casi nativo

FRAGMENTO:
{chunk_text}

Responde en este formato exacto (dos líneas, sin nada más):
JLPT: N?
JUSTIFICACIÓN: (1-2 frases explicando qué vocabulario o gramática determina el nivel)"""

    votos_jlpt = []
    justificaciones = []
    total = len(bloques)
    total_chunks = -(-total // ANALYZE_CHUNK_SIZE)

    print(f"[INFO] Analizando {total_chunks} chunks de {ANALYZE_CHUNK_SIZE} bloques...")
    for i in range(0, total, ANALYZE_CHUNK_SIZE):
        chunk = bloques[i:i + ANALYZE_CHUNK_SIZE]
        chunk_text = "\n".join(b["lines"] for b in chunk)
        chunk_num = i // ANALYZE_CHUNK_SIZE + 1
        print(f"  [analyze] chunk {chunk_num}/{total_chunks} [{time.strftime('%H:%M:%S')}]")

        resp = llm(prompt_jlpt.format(chunk_text=chunk_text), MODEL_ANALYZE).strip()
        jlpt_chunk = _parsear_jlpt(resp)
        if jlpt_chunk:
            votos_jlpt.append(jlpt_chunk)
            # Extraer justificación del chunk
            for linea in resp.splitlines():
                if linea.upper().startswith("JUSTIFICACIÓN:") or linea.upper().startswith("JUSTIFICACION:"):
                    justificaciones.append(linea.split(":", 1)[1].strip())
                    break
        else:
            print(f"  [WARN] JLPT no reconocido en chunk {chunk_num}: '{resp[:50]}'",
                  file=sys.stderr)

    if not votos_jlpt:
        print("[WARN] Sin votos JLPT válidos, usando N3 como fallback", file=sys.stderr)
        votos_jlpt = ["N3"]

    jlpt = _moda(votos_jlpt)

    # Resumen de votos
    from collections import Counter
    conteo = Counter(votos_jlpt)
    resumen_votos = " ".join(f"{k}={v}" for k, v in sorted(conteo.items()))
    print(f"[INFO] Votos JLPT: {resumen_votos} → moda: {jlpt}")

    # Justificación: la del nivel ganador o la más frecuente
    justificacion = justificaciones[0] if justificaciones else "Sin justificación disponible."

    # ── Mapeo JLPT → Marugoto ──
    if jlpt == "N5":
        marugoto = "A1"
        print(f"[INFO] N5 → A1 (mapeo directo)")

    elif jlpt == "N4":
        print(f"[INFO] N4 → afinando A2.1 vs A2.2 por chunks...")
        marugoto = _afinar_nivel(bloques, ["A2.1", "A2.2"])
        print(f"[INFO] Afinado: {marugoto}")

    elif jlpt == "N3":
        marugoto = "A2B1"
        print(f"[INFO] N3 → A2B1 (mapeo directo)")

    elif jlpt == "N2":
        b1_disponible = ref_vocab("B1.1").exists() or ref_vocab("B1.2").exists()
        if b1_disponible:
            print(f"[INFO] N2 → afinando B1.1 vs B1.2 por chunks...")
            marugoto = _afinar_nivel(bloques, ["B1.1", "B1.2"])
            print(f"[INFO] Afinado: {marugoto}")
        else:
            marugoto = "A2B1"
            print(f"[WARN] N2 pero ficheros B1 no disponibles, usando A2B1 como aproximación",
                  file=sys.stderr)

    else:  # N1
        marugoto = "A2B1"
        print(f"[WARN] N1: por encima de los niveles Marugoto disponibles, "
              f"usando A2B1 (máximo disponible)", file=sys.stderr)

    return jlpt, marugoto, justificacion


# ─────────────────────────── Traducción ───────────────────────────

def traducir_chunk(bloques: list[dict], contexto: list[dict], model: str,
                   resumen: str = "", titulo: str = "", genero: str = "") -> list[str]:
    """
    Traduce un chunk de bloques JP→ES usando el modelo indicado.
    resumen: sinopsis resumida de la película (contexto narrativo)
    titulo:  título de la película (activa conocimiento previo del LLM)
    genero:  género(s) de la película (calibra el registro)
    Devuelve lista de traducciones en el mismo orden que bloques.
    """
    ctx_text = ""
    if contexto:
        ctx_text = "BLOQUES ANTERIORES (contexto):\n"
        for b in contexto:
            ctx_text += f"JP: {b['lines']}\n"
        ctx_text += "\n"

    bloques_text = "\n".join(
        f"[{b['num']}] {b['lines'].replace(chr(10), ' ⏎ ')}" for b in bloques
    )

    # Construir bloque de contexto de película
    pelicula_lines = []
    if titulo:
        pelicula_lines.append(f"Título: {titulo}")
    if genero:
        pelicula_lines.append(f"Género: {genero}")
    if resumen:
        pelicula_lines.append(f"Sinopsis: {resumen}")
    pelicula_text = ""
    if pelicula_lines:
        pelicula_text = "CONTEXTO DE LA PELÍCULA:\n" + "\n".join(pelicula_lines) + "\n\n"

    prompt = f"""Eres un traductor profesional de japones a espanol especializado en subtitulos de cine.
Traduce los bloques al espanol natural y fluido, manteniendo tono, registro y expresiones idiomaticas.
Traduce siempre en español de España: léxico, expresiones y ortografía peninsulares; usa «vosotros» donde corresponda; evita americanismos.
Si los tiempos entre una frase y la siguiente son cortos whisper pudo cortar la frase, analíza en ese caso la frase junta por si la traducción fuese mejor que por separado.
Ajusta el lenguaje coloquial al tono y género de la película: evita expresiones malsonantes salvo que el original sea claramente vulgar o agresivo.

{pelicula_text}{ctx_text}BLOQUES A TRADUCIR:
{bloques_text}

Responde ÚNICAMENTE en este formato, una línea por bloque, sin explicaciones ni texto adicional:
NUMERO_BLOQUE|traduccion aqui
Si un bloque contiene el símbolo ⏎, tradúcelo respetando ese mismo símbolo ⏎ en el mismo lugar dentro de tu traducción, como separador entre las dos líneas del subtítulo.
Todos los bloques deben aparecer. NUMERO_BLOQUE no puede ir vacío y la traducción tampoco."""

    resp = llm(prompt, model)
    #print(f"[DEBUG] Respuesta llm: {resp}")

    # Parsear formato num|texto — robusto frente a cualquier carácter en la traducción
    traducciones_map = {}
    for linea in resp.splitlines():
        linea = linea.strip()
        if not linea:
            continue
        # Separar solo por el PRIMER pipe para que el texto pueda contener pipes
        idx = linea.find("|")
        if idx == -1:
            continue
        num_raw = linea[:idx].strip()
        texto   = linea[idx+1:].strip()
        texto   = texto.replace(" ⏎ ", "\n").replace("⏎", "\n")
        # El num puede venir con corchetes [531] o sin ellos 531
        num = num_raw.strip("[]")
        if num and texto:
            traducciones_map[num] = texto

    if not traducciones_map:
        print(f"[WARN] Sin traducciones parseadas en bloque {bloques[0]['num']}", file=sys.stderr)
        print(f"[WARN] Respuesta (primeros 300 chars): {resp[:300]}", file=sys.stderr)
        return [""] * len(bloques)

    return [traducciones_map.get(b["num"], "") for b in bloques]


def traducir_completo(bloques_jp: list[dict], model: str, chunk_size: int,
                      context_size: int, output_dir: Path, nombre: str,
                      resumen: str = "", titulo: str = "", genero: str = "") -> tuple[list[str], Path]:
    """
    Traduce todos los bloques JP→ES con checkpoint para reanudar si hay error.
    El resumen, título y género se pasan a cada chunk para mantener coherencia.
    Guarda progreso cada chunk en .ckpt_<nombre>_traduccion.json
    """
    ckpt_file = checkpoint_path(output_dir, nombre, "traduccion")
    ckpt = load_checkpoint(ckpt_file)

    traducciones = []
    inicio = 0

    if ckpt:
        traducciones = ckpt["data"]
        inicio = len(traducciones)
        print(f"[INFO] Reanudando traduccion desde bloque {inicio + 1}")

    total_chunks = -(-len(bloques_jp) // chunk_size)

    for i in range(inicio, len(bloques_jp), chunk_size):
        chunk     = bloques_jp[i:i + chunk_size]
        ctx_start = max(0, i - context_size)
        contexto  = bloques_jp[ctx_start:i]
        chunk_num = i // chunk_size + 1

        print(f"[INFO] Traduciendo chunk {chunk_num}/{total_chunks} [{time.strftime('%H:%M:%S')}]"
              f" (bloques {i+1}-{min(i+len(chunk), len(bloques_jp))})")

        ts = traducir_chunk(chunk, contexto, model, resumen, titulo, genero)
        traducciones.extend(ts)
        save_checkpoint(ckpt_file, traducciones)

    # NO borrar el checkpoint aquí — se borra en main tras escribir el SRT dual
    return traducciones, ckpt_file


# ─────────────────────────── Hiragana selectivo ───────────────────────────

def aplicar_hiragana(bloques_jp: list[dict], nivel: str, model: str,
                     output_dir: Path, nombre: str) -> list[dict]:
    """
    Convierte kanjis no permitidos en el nivel a hiragana.
    Los kanjis que sí pertenecen al nivel (y anteriores) se mantienen.
    Usa checkpoint para reanudar si hay error.
    """
    kanjis_ok  = kanjis_del_nivel(nivel)
    kanjis_list = "\n".join(sorted(kanjis_ok))
    ckpt_file  = checkpoint_path(output_dir, nombre, f"hiragana_{nivel}")
    ckpt       = load_checkpoint(ckpt_file)

    resultado  = []
    inicio_i   = 0
    chunk_size = 15

    if ckpt:
        resultado = ckpt["data"]
        inicio_i  = ckpt.get("meta", {}).get("ultimo_i", 0) + chunk_size
        print(f"[INFO] Reanudando hiragana desde bloque {inicio_i + 1}")

    total_chunks = -(-len(bloques_jp) // chunk_size)

    for i in range(inicio_i, len(bloques_jp), chunk_size):
        chunk     = bloques_jp[i:i + chunk_size]
        chunk_num = i // chunk_size + 1
        print(f"[INFO] Hiragana chunk {chunk_num}/{total_chunks} [{time.strftime('%H:%M:%S')}]")

        bloques_text = "\n".join(
            f"[{b['num']}] {b['lines'].replace(chr(10), ' ⏎ ')}" for b in chunk
        )

        prompt = f"""Eres un experto en japonés. Adapta estos subtítulos al nivel {nivel}.

REGLA ESTRICTA:
- Para cada kanji que aparezca en el texto, comprueba si ese kanji individual está en la lista Y si su lectura en esa palabra concreta (on'yomi o kun'yomi según el contexto) coincide con la lectura que figura en la lista.
  - Si coincide: mantén ese kanji.
  - Si no coincide: conviértelo a hiragana.
- Ejemplo: 「花」(はな) está en la lista. En「花火」la lectura de「花」es「はな」→ coincide → mantener「花」; la lectura de「火」es「び」y no está en la lista → convertir →「花び」.
- Ejemplo: 「車」(くるま) está en la lista. En「電車」la lectura de「車」es「しゃ」→ no coincide con「くるま」→ convertir →「でんしゃ」.
- No cambies nada más: puntuación, partículas, kana ya existente, orden de palabras.

LISTA DE KANJIS PERMITIDOS (kanji|lectura):
{kanjis_list}

Responde ÚNICAMENTE con JSON válido, sin markdown.

BLOQUES:
{bloques_text}

Si un bloque contiene el símbolo ⏎, mantenlo en el mismo lugar dentro de "texto", como separador entre las dos líneas del subtítulo.

Formato:
{{"bloques": [{{"num": "NUMERO", "texto": "texto adaptado"}}, ...]}}"""

        resp = llm(prompt, model)
        data = parse_json_response(resp, context=f"hiragana chunk {chunk_num}")

        if data:
            adaptados = {
                b["num"]: b["texto"].replace(" ⏎ ", "\n").replace("⏎", "\n")
                for b in data.get("bloques", [])
            }
            for b in chunk:
                nuevo = dict(b)
                nuevo["lines"] = adaptados.get(b["num"], b["lines"])
                resultado.append(nuevo)
        else:
            resultado.extend(chunk)  # fallback: mantener original

        save_checkpoint(ckpt_file, resultado, meta={"ultimo_i": i})

    # NO borrar el checkpoint aquí — se borra en main tras escribir el SRT dual
    return resultado, ckpt_file


# ─────────────────────────── Ficheros de estudio ───────────────────────────

def _ts_a_hhmmss(ts: str) -> str:
    """Extrae HH:MM:SS de un timestamp SRT (HH:MM:SS,mmm --> HH:MM:SS,mmm)."""
    m = re.match(r"(\d{2}:\d{2}:\d{2})", ts)
    return m.group(1) if m else ts


def _fusionar_gramatica(chunks: list[str], model: str, ref_texto: str = "") -> str:
    """
    Fusiona los resultados de gramática de todos los chunks.

    Invariantes de salida:
    - Un mismo patrón aparece una sola vez.
    - Explicaciones semánticamente equivalentes fusionadas en una sola.
    - Explicaciones genuinamente distintas conservadas (sin tope numérico).
    - Máximo 5 ejemplos por explicación (los más representativos y variados).
    - Estructura siempre: explicación → sus ejemplos → siguiente explicación → sus ejemplos.

    Consolidación LLM (cuando hay > 2 explicaciones O alguna tiene > 5 ejemplos):
    - Fusiona explicaciones que digan lo mismo o sean variantes menores.
    - Mantiene separadas las que describan usos genuinamente distintos.
    - Selecciona los 5 mejores ejemplos por explicación resultante.
    - Reasigna ejemplos a la explicación que mejor ilustran.
    """
    MAX_EJEMPLOS = 5   # máximo ejemplos por explicación en el fichero final
    RESERVA_EJ   = 12  # ejemplos acumulados por explicación antes de pasar al LLM

    # ── Construir mapa canónico: número → nombre exacto del patrón ──
    # El fichero de referencia tiene líneas como "3. めいししゅうしょく ..."
    canon_map: dict[int, str] = {}   # {3: "めいししゅうしょく Noun-modifier: ..."}
    re_ref_linea = re.compile(r"^\s*(\d+)\.\s+(.+)")
    for linea in ref_texto.splitlines():
        m = re_ref_linea.match(linea)
        if m:
            canon_map[int(m.group(1))] = m.group(2).strip()

    def _canonizar_clave(num: int, nombre_llm: str) -> str:
        """Devuelve el nombre canónico si el número está en el mapa, si no usa el del LLM."""
        return canon_map.get(num, nombre_llm)

    patrones: dict[str, dict] = {}
    orden: list[str] = []

    re_cabecera = re.compile(r"^\[G-(\d+)\]\s+(.+)", re.IGNORECASE)
    re_explic   = re.compile(r"^\s*→\s*Explicación:\s*(.+)", re.IGNORECASE)
    re_ejemplo  = re.compile(r"^\s*→\s*Ejemplo:\s*(.+)", re.IGNORECASE)

    # ── Fase 1: acumulación ──
    for chunk_text in chunks:
        clave_actual = None
        bloque_actual = None

        for linea in chunk_text.splitlines():
            linea_strip = linea.strip()
            if not linea_strip:
                continue

            if re_cabecera.match(linea_strip):
                m_cab = re_cabecera.match(linea_strip)
                num_patron = int(m_cab.group(1))
                nombre_llm = m_cab.group(2).strip()
                clave = _canonizar_clave(num_patron, nombre_llm)
                clave_actual = clave
                bloque_actual = None
                if clave not in patrones:
                    # Reconstruir header con número original y nombre canónico
                    patrones[clave] = {
                        "header": f"[G-{num_patron:02d}] {clave}",
                        "num": num_patron,
                        "contenido": []
                    }
                    orden.append(clave)
                continue

            if clave_actual is None:
                continue

            m_exp = re_explic.match(linea_strip)
            if m_exp:
                exp = m_exp.group(1).strip()
                if not exp:
                    continue
                bloque_existente = next(
                    (b for b in patrones[clave_actual]["contenido"] if b["explicacion"] == exp),
                    None
                )
                if bloque_existente:
                    bloque_actual = bloque_existente
                else:
                    bloque_actual = {"explicacion": exp, "ejemplos": []}
                    patrones[clave_actual]["contenido"].append(bloque_actual)
                continue

            m_ej = re_ejemplo.match(linea_strip)
            if m_ej:
                ej = m_ej.group(1).strip()
                if not ej:
                    continue
                if bloque_actual is None:
                    bloque_sin_exp = next(
                        (b for b in patrones[clave_actual]["contenido"] if b["explicacion"] == ""),
                        None
                    )
                    if bloque_sin_exp:
                        bloque_actual = bloque_sin_exp
                    else:
                        bloque_actual = {"explicacion": "", "ejemplos": []}
                        patrones[clave_actual]["contenido"].append(bloque_actual)
                if ej not in bloque_actual["ejemplos"] and len(bloque_actual["ejemplos"]) < RESERVA_EJ:
                    bloque_actual["ejemplos"].append(ej)

    # ── Fase 2: consolidación LLM ──
    # Entra cuando hay > 2 explicaciones (posibles solapamientos semánticos)
    # o cuando alguna explicación supera MAX_EJEMPLOS.
    re_exp2 = re.compile(r"^\s*→\s*Explicación:\s*(.+)", re.IGNORECASE)
    re_ej2  = re.compile(r"^\s*→\s*Ejemplo:\s*(.+)", re.IGNORECASE)

    for clave in orden:
        p = patrones[clave]
        necesita_llm = (
            len(p["contenido"]) > 1 or
            any(len(b["ejemplos"]) > MAX_EJEMPLOS for b in p["contenido"])
        )
        if not necesita_llm:
            continue

        bloque_raw = f"[G-XX] {clave}\n"
        for b in p["contenido"]:
            if b["explicacion"]:
                bloque_raw += f"  → Explicación: {b['explicacion']}\n"
            for ej in b["ejemplos"]:
                bloque_raw += f"  → Ejemplo: {ej}\n"

        prompt_consolidar = f"""Eres un profesor de japonés experto en el método Marugoto.
El siguiente bloque gramatical tiene explicaciones y ejemplos acumulados de distintos fragmentos de una película.

Tu tarea:
1. Fusiona en UNA SOLA las explicaciones que digan lo mismo o sean variantes menores de redacción.
2. Mantén separadas SOLO las que describan usos genuinamente distintos del patrón (sin tope numérico).
3. Para cada explicación resultante, selecciona los {MAX_EJEMPLOS} ejemplos más representativos y variados. Descarta el resto.
4. Reasigna cada ejemplo elegido a la explicación que mejor ilustra.
5. Escribe siempre en español de España.

BLOQUE A CONSOLIDAR:
{bloque_raw}

Responde ÚNICAMENTE con el bloque consolidado. Formato exacto (sin texto adicional):
[G-XX] {clave}
  → Explicación: <explicación fusionada>
  → Ejemplo: <ejemplo más representativo>
  → Ejemplo: <segundo ejemplo>
  → Ejemplo: <tercer ejemplo>
  → Explicación: <siguiente explicación, solo si el uso es genuinamente distinto>
  → Ejemplo: ...
"""
        resp = llm(prompt_consolidar, model).strip()

        contenido_nuevo = []
        bloque_llm = None
        for linea in resp.splitlines():
            linea_strip = linea.strip()
            if not linea_strip or linea_strip.startswith("[G-"):
                continue
            m_e = re_exp2.match(linea_strip)
            if m_e:
                bloque_llm = {"explicacion": m_e.group(1).strip(), "ejemplos": []}
                contenido_nuevo.append(bloque_llm)
                continue
            m_j = re_ej2.match(linea_strip)
            if m_j:
                ej = m_j.group(1).strip()
                if bloque_llm is None:
                    bloque_llm = {"explicacion": "", "ejemplos": []}
                    contenido_nuevo.append(bloque_llm)
                if ej not in bloque_llm["ejemplos"] and len(bloque_llm["ejemplos"]) < MAX_EJEMPLOS:
                    bloque_llm["ejemplos"].append(ej)

        # Límite duro post-LLM por si el modelo se excede en ejemplos
        for b in contenido_nuevo:
            b["ejemplos"] = b["ejemplos"][:MAX_EJEMPLOS]

        if contenido_nuevo:
            p["contenido"] = contenido_nuevo

    # ── Fase 3: límite duro de ejemplos para patrones que no pasaron por LLM ──
    for clave in orden:
        for b in patrones[clave]["contenido"]:
            b["ejemplos"] = b["ejemplos"][:MAX_EJEMPLOS]

    # ── Fase 4: montar texto final ordenado por número de patrón ──
    orden_final = sorted(orden, key=lambda c: patrones[c].get("num", 999))
    lineas = []
    for clave in orden_final:
        p = patrones[clave]
        lineas.append(p["header"])
        for bloque in p["contenido"]:
            if bloque["explicacion"]:
                lineas.append(f"  → Explicación: {bloque['explicacion']}")
            for ej in bloque["ejemplos"]:
                lineas.append(f"  → Ejemplo: {ej}")
        lineas.append("")

    return "\n".join(lineas).strip()


def _fusionar_vocabulario(chunks: list[str], nivel_map: dict[str, str] | None = None,
                    ref_dict: dict[tuple[str, str], str] | None = None) -> str:
    """
    Fusiona los resultados de vocabulario de todos los chunks.

    Cada chunk es texto jerárquico con este formato (una llamada al LLM por
    chunk, sin contexto entre chunks):
        kanji【lectura】- "significado"
          → forma_literal_1: bloque N [HH:MM:SS]
          → forma_literal_2: bloque N [HH:MM:SS], bloque M [HH:MM:SS] (nota)

    - La cabecera (kanji, lectura) se extrae igual que en la versión original
      (regex sobre 【...】) y sirve de clave de agrupación entre chunks —
      no puede depender de que el LLM converja solo en el mismo header, así
      que se agrupa aquí, en Python.
    - Cada línea "→ forma: refs (nota)" se parsea por separado; forma_literal
      es todo lo que hay antes de los dos puntos, sin normalizar.
    - VALIDACIÓN DEFENSIVA: cada "bloque N [timestamp]" se valida — N debe
      ser puramente numérico y timestamp debe tener formato HH:MM:SS. Si no,
      esa referencia concreta se descarta (no toda la línea) y se registra
      un aviso por consola. Al final se imprime un resumen con el total de
      referencias descartadas, para poder detectar si el LLM está fallando
      mucho sin tener que revisar el fichero entero a mano.
    - Hasta MAX_REFS timestamps válidos por forma literal.
    - La traducción se obtiene de ref_dict (vocab_ref parseado), no del LLM.
    - Si nivel_map está presente, añade |NIVEL al final de la línea de cabecera.
    Devuelve el texto fusionado listo para escribir a fichero.
    """
    MAX_REFS = 2  # timestamps máximos por forma literal en el fichero final

    re_cabecera   = re.compile(r"^[\w\u3000-\u9fff\uff00-\uffef]+")
    re_lectura    = re.compile(r"【([^】]*)】")
    re_ref_linea  = re.compile(r"^→\s*(.+?):\s*(.*)$")
    re_nota_final = re.compile(r"\(([^)]*)\)\s*$")
    re_bloque_ts  = re.compile(r"bloque\s+(\S+?)\s*\[([^\]]*)\]", re.IGNORECASE)
    re_bloque_ok  = re.compile(r"^\d+$")
    re_ts_ok      = re.compile(r"^\d{2}:\d{2}:\d{2}$")

    # clave (kanji, lectura) → {"formas": {forma_literal: {"refs": [...], "notas": [...]}},
    #                            "orden_formas": [...]}
    lemas: dict[tuple[str, str], dict] = {}
    orden: list[tuple[str, str]] = []

    total_refs_descartadas = 0
    total_lineas_descartadas = 0

    for n_chunk, chunk_text in enumerate(chunks):
        clave_actual: tuple[str, str] | None = None
        for linea in chunk_text.splitlines():
            linea_strip = linea.strip()
            if not linea_strip or linea_strip == "SIN_VOCAB":
                continue

            es_cabecera = (
                "【" in linea_strip or
                ("-" in linea_strip and re_cabecera.match(linea_strip))
            ) and not linea_strip.startswith("→")

            if es_cabecera:
                clave_raw = re.split(r"\s+-\s+|\s*-\s*\"", linea_strip)[0].strip()
                m_lec = re_lectura.search(clave_raw)
                if m_lec:
                    lectura = m_lec.group(1).strip()
                    kanji_raw = re_lectura.sub("", clave_raw).strip()
                    kanji = re.split(r"[／/・(（]", kanji_raw)[0].strip()
                    if kanji == lectura:
                        # Sin kanji real: el LLM repite el hiragana entre 【】.
                        # Se deja vacío para que la cabecera salga sin corchetes
                        # y la clave de búsqueda en ref_dict coincida (kanji="").
                        kanji = ""
                else:
                    lectura = clave_raw
                    kanji = ""

                clave = (kanji, lectura)
                clave_actual = clave
                if clave not in lemas:
                    lemas[clave] = {"formas": {}, "orden_formas": []}
                    orden.append(clave)
                continue

            if clave_actual is None:
                continue

            m_ref = re_ref_linea.match(linea_strip)
            if not m_ref:
                print(f"[fusionar_vocabulario] AVISO chunk {n_chunk}: línea de ocurrencia "
                      f"no reconocida, se descarta entera: {linea_strip!r}")
                total_lineas_descartadas += 1
                continue

            forma_literal = m_ref.group(1).strip()
            resto = m_ref.group(2).strip()

            if "(" in forma_literal or re.search(r"\bnota\b", forma_literal, re.IGNORECASE):
                print(f"[fusionar_vocabulario] AVISO chunk {n_chunk}: la nota parece estar "
                      f"antes de los bloques (orden inesperado), se descarta la línea entera: "
                      f"{linea_strip!r}")
                total_lineas_descartadas += 1
                continue

            m_nota = re_nota_final.search(resto)
            if m_nota:
                nota = m_nota.group(1).strip()
                refs_part = resto[:m_nota.start()].strip()
            else:
                nota = ""
                refs_part = resto

            if forma_literal not in lemas[clave_actual]["formas"]:
                lemas[clave_actual]["formas"][forma_literal] = {"refs": [], "notas": []}
                lemas[clave_actual]["orden_formas"].append(forma_literal)
            forma_data = lemas[clave_actual]["formas"][forma_literal]

            matches = list(re_bloque_ts.finditer(refs_part))
            if not matches:
                print(f"[fusionar_vocabulario] AVISO chunk {n_chunk}: no se encontró "
                      f"ningún 'bloque N [timestamp]' válido en: {linea_strip!r}")
                total_lineas_descartadas += 1
                continue

            for m in matches:
                bloque_raw = m.group(1).strip()
                ts_raw = m.group(2).strip()
                if not re_bloque_ok.match(bloque_raw) or not re_ts_ok.match(ts_raw):
                    print(f"[fusionar_vocabulario] AVISO chunk {n_chunk}: referencia "
                          f"descartada por formato inválido (bloque={bloque_raw!r}, "
                          f"timestamp={ts_raw!r}) en línea: {linea_strip!r}")
                    total_refs_descartadas += 1
                    continue
                ref = f"bloque {bloque_raw} [{ts_raw}]"
                if ref not in forma_data["refs"]:
                    forma_data["refs"].append(ref)

            if nota and nota not in forma_data["notas"]:
                forma_data["notas"].append(nota)

    if total_refs_descartadas or total_lineas_descartadas:
        print(f"[fusionar_vocabulario] RESUMEN: {total_refs_descartadas} referencia(s) "
              f"descartadas por formato inválido, {total_lineas_descartadas} línea(s) "
              f"de ocurrencia descartadas por no reconocerse.")

    # Montar texto final
    lineas_out = []
    for clave in orden:
        kanji, lectura = clave
        traduccion = (ref_dict or {}).get(clave, "")
        cabecera_palabra = f"{kanji}【{lectura}】" if kanji else lectura
        header = f'{cabecera_palabra} - "{traduccion}"' if traduccion else cabecera_palabra

        if nivel_map is not None:
            nivel_palabra = nivel_map.get(lectura, "")
            if not nivel_palabra and kanji:
                nivel_palabra = nivel_map.get(kanji, "")
            if nivel_palabra:
                header = f"{header}|{nivel_palabra}"

        lineas_out.append(header)
        lema = lemas[clave]
        for forma in lema["orden_formas"]:
            fdata = lema["formas"][forma]
            if not fdata["refs"]:
                continue  # todas sus referencias se descartaron por inválidas
            refs_str = ", ".join(fdata["refs"][:MAX_REFS])
            linea_forma = f"  → {forma}: {refs_str}"
            if fdata["notas"]:
                linea_forma += f" ({'; '.join(fdata['notas'])})"
            lineas_out.append(linea_forma)
        lineas_out.append("")

    return "\n".join(lineas_out).strip()


def _generar_gramatica(bloques_jp: list[dict], bloques_es: list[dict] | None,
                   nivel: str, model: str, output_dir: Path, nombre: str,
                   chunk_size: int = 10, context_size: int = 5) -> None:
    """Genera gramatica_<nombre>_<nivel>.txt procesando el SRT por chunks."""
    out_gram    = output_dir / f"gramatica_{nombre}_{nivel}.txt"
    grammar_ref = load_ref(ref_grammar(nivel))
    total = len(bloques_jp)
    paso  = chunk_size
    # ── Gramática por chunks ──
    ckpt_gram = checkpoint_path(output_dir, nombre, f"gram_{nivel}")
    ckpt_gram_data = load_checkpoint(ckpt_gram)
    resultados_gram = ckpt_gram_data["data"] if ckpt_gram_data else []
    chunks_gram_hechos = len(resultados_gram)

    print(f"[INFO] Generando gramática por chunks ({chunk_size} bloques, sin contexto)...")
    for n_chunk, inicio in enumerate(range(0, total, paso)):
        if n_chunk < chunks_gram_hechos:
            continue  # chunk ya procesado en sesión anterior
        fin      = min(inicio + paso, total)
        chunk_jp = bloques_jp[inicio:fin]
        chunk_es = bloques_es[inicio:fin] if bloques_es else None

        srt_jp = "\n".join(
            f"[{b['num']}][{_ts_a_hhmmss(b['ts'])}] {b['lines']}" for b in chunk_jp
        )
        ctx_es = ""
        if chunk_es:
            srt_es = "\n".join(
                f"[{b['num']}][{_ts_a_hhmmss(b['ts'])}] {b['lines']}" for b in chunk_es
            )
            ctx_es = f"\nTRADUCCIÓN AL ESPAÑOL:\n{srt_es}"

        prompt_gram = f"""Eres un profesor de japonés experto en el método Marugoto.
Analiza este fragmento de diálogo y extrae los patrones gramaticales de nivel hasta {nivel} que aparecen.
Escribe siempre en español de España (léxico, expresiones y ortografía peninsulares).

PATRONES DE REFERENCIA HASTA NIVEL {nivel} (numerados):
{grammar_ref}

DIÁLOGO JAPONÉS (bloques {chunk_jp[0]['num']}-{chunk_jp[-1]['num']}):
{srt_jp}{ctx_es}

INSTRUCCIONES:
- Usa ÚNICAMENTE patrones de la lista de referencia anterior.
- En la cabecera [G-XX] el número XX debe ser el número exacto del patrón en la lista (ej: [G-03], [G-27]).
- El nombre del patrón después de [G-XX] debe ser una copia LITERAL de la línea de la lista, sin modificar ni una letra, tilde ni símbolo.
- Ten en cuenta que el patrón debe ser exacto: N1 と N2 son sustantivos, S1 から、S2 son Sentencias, V-る Verbo forma diccionario, V-て Verbo forma て, イA y ナA Adjetivos en イ y ナ. Que una frase se parezca no es suficiente. Puede ser que no exista ningún ejemplo que cumpla EXACTAMENTE el patrón en cuyo caso puedes devolver solo: SIN_PATRONES 
- Para cada patrón encontrado escribe una explicación seguida inmediatamente de sus ejemplos.
- Si el patrón tiene varios usos distintos, escribe cada uso como una explicación separada con sus propios ejemplos a continuación.
- No agrupes todas las explicaciones juntas ni todos los ejemplos juntos.
- Cada ejemplo DEBE incluir siempre la traducción al español entre paréntesis. Nunca omitas la traducción.

Formato exacto (respeta el sangrado):
[G-03] nombre exacto del patrón copiado de la lista
  → Explicación: ... (descripción de un uso concreto del patrón)
  → Ejemplo: 「frase japonesa」(traducción al español de España, obligatoria) - bloque N [HH:MM:SS]
  → Explicación: ... (descripción de otro uso distinto, si existe)
  → Ejemplo: 「frase japonesa」(traducción al español de España, obligatoria) - bloque N [HH:MM:SS]

Si en este fragmento no aparece ningún patrón del nivel, responde solo: SIN_PATRONES"""

        resp = llm(prompt_gram, model).strip()
        if resp and resp != "SIN_PATRONES":
            resultados_gram.append(resp)
        else:
            resultados_gram.append(None)  # marcador de chunk vacío para mantener índices
        save_checkpoint(ckpt_gram, resultados_gram)
        print(f"  [gram] bloques {inicio+1}-{fin}/{total} [{time.strftime('%H:%M:%S')}]")

    resultados_gram = [r for r in resultados_gram if r]  # limpiar marcadores None
    print(f"[INFO] Consolidando gramática con LLM...")
    gram_fusionada = _fusionar_gramatica(resultados_gram, model, ref_texto=grammar_ref)
    out_gram = output_dir / f"gramatica_{nombre}_{nivel}.txt"
    out_gram.write_text(gram_fusionada, encoding="utf-8")
    clear_checkpoint(ckpt_gram)
    print(f"[OK] {out_gram}")


def _construir_nivel_map(nivel: str) -> dict[str, str]:
    """
    Construye un mapa {clave_canónica → nivel_introduccion} para el nivel dado
    y todos los niveles anteriores.

    La clave canónica es la lectura hiragana dentro de 【】si existe, o el kanji si no.
    Se procesan los ficheros de referencia de menor a mayor nivel: el primero que
    mencione una clave gana (una palabra pertenece al nivel en que aparece por primera vez).
    Solo se leen los ficheros hasta el nivel seleccionado, nunca los superiores.
    """
    re_lectura = re.compile(r"【([^】]*)】")
    nivel_map: dict[str, str] = {}

    idx_nivel = NIVELES.index(nivel) if nivel in NIVELES else len(NIVELES) - 1
    niveles_a_leer = NIVELES[: idx_nivel + 1]  # A1 → ... → nivel seleccionado

    for niv in niveles_a_leer:
        path = ref_vocab(niv)
        if not path.exists():
            print(f"[WARN] Fichero de referencia no encontrado para nivel {niv}: {path}",
                  file=sys.stderr)
            continue
        for linea in path.read_text(encoding="utf-8").splitlines():
            if linea.startswith("###") or not linea.strip():
                continue
            campos = linea.split("|")
            if len(campos) < 1:
                continue
            kanji = campos[0].strip()
            kana  = campos[1].strip() if len(campos) > 1 else ""
            # Clave canónica: kana si existe, kanji si no
            clave = kana if kana else kanji
            if clave and clave not in nivel_map:
                nivel_map[clave] = niv
            # También indexar por kanji para la búsqueda de fallback en _fusionar_vocabulario
            if kanji and kanji != clave and kanji not in nivel_map:
                nivel_map[kanji] = niv

    return nivel_map


def _construir_ref_vocab_dict(nivel: str) -> dict[tuple[str, str], str]:
    """
    Construye un mapa {(kanji, lectura) → traducción} a partir del fichero de
    vocabulario de referencia del nivel indicado (solo entradas con traducción,
    mismo filtro que load_ref_vocab). Usado por _fusionar_vocabulario para
    obtener el significado desde la fuente de verdad, sin depender de que el
    LLM lo repita igual en cada ocurrencia.
    """
    ref_dict: dict[tuple[str, str], str] = {}
    text = load_ref(ref_vocab(nivel))
    for linea in text.splitlines():
        if linea.startswith("###") or not linea.strip():
            continue
        campos = linea.split("|")
        if len(campos) < 3 or not campos[2].strip():
            continue
        kanji = campos[0].strip()
        lectura = campos[1].strip()
        traduccion = campos[2].strip()
        ref_dict[(kanji, lectura)] = traduccion
    return ref_dict


def _generar_vocabulario(bloques_jp: list[dict], bloques_es: list[dict] | None,
                   nivel: str, model: str, output_dir: Path, nombre: str,
                   chunk_size: int = 10, context_size: int = 5) -> None:
    """Genera vocabulario_<nombre>_<nivel>.txt procesando el SRT por chunks."""
    out_vocab = output_dir / f"vocabulario_{nombre}_{nivel}.txt"
    vocab_ref = load_ref_vocab(ref_vocab(nivel))
    total = len(bloques_jp)
    paso  = chunk_size
    # ── Vocabulario por chunks ──
    ckpt_vocab = checkpoint_path(output_dir, nombre, f"vocab_{nivel}")
    ckpt_vocab_data = load_checkpoint(ckpt_vocab)
    resultados_vocab = ckpt_vocab_data["data"] if ckpt_vocab_data else []
    chunks_vocab_hechos = len(resultados_vocab)

    print(f"[INFO] Generando vocabulario por chunks ({chunk_size} bloques, sin contexto)...")
    for n_chunk, inicio in enumerate(range(0, total, paso)):
        if n_chunk < chunks_vocab_hechos:
            continue  # chunk ya procesado en sesión anterior
        #ctx_inicio = max(0, inicio - context_size)
        fin        = min(inicio + paso, total)
        #chunk_jp   = bloques_jp[ctx_inicio:fin]
        chunk_jp   = bloques_jp[inicio:fin]
        chunk_es   = bloques_es[inicio:fin] if bloques_es else None

        srt_jp = "\n".join(
            f"[{b['num']}][{_ts_a_hhmmss(b['ts'])}] {b['lines']}" for b in chunk_jp
        )
        ctx_es = ""
        if chunk_es:
            srt_es = "\n".join(
                f"[{b['num']}][{_ts_a_hhmmss(b['ts'])}] {b['lines']}" for b in chunk_es
            )
            ctx_es = f"\nTRADUCCIÓN AL ESPAÑOL:\n{srt_es}"

        prompt_vocab = f"""Eres un profesor de japonés experto en el método Marugoto. Analiza este fragmento de diálogo y extrae las palabras y expresiones que aparecen en el diálogo Y están en la lista de vocabulario de referencia del nivel {nivel}.
SOLO extrae entradas que estén en esa lista.
Dentro de esas entradas, prioriza las que tengan uso especial, matiz cultural, doble sentido, regionalismo o expresión de cortesía relevante.
Escribe siempre en español de España (léxico, expresiones y ortografía peninsulares).

VOCABULARIO DE REFERENCIA DEL NIVEL {nivel}: {vocab_ref}

DIÁLOGO JAPONÉS (bloques {chunk_jp[0]['num']}-{chunk_jp[-1]['num']}):
{srt_jp}{ctx_es}

Para cada palabra de la lista de referencia que aparezca en el diálogo, agrupa TODAS sus ocurrencias de este fragmento bajo UNA sola cabecera. La cabecera debe copiarse EXACTAMENTE como aparece en la lista de referencia de más arriba. No dejes el campo de kanji vacío si la lista de referencia SÍ tiene kanji para esa entrada, y no rellenes con kanji si la lista de referencia lo da vacío. El campo 【lectura】no puede ir nunca vacío, el/los kanjis siempre tienen lectura hiragana. Si la lista de referencia no tiene kanji el kanji debe ir vacío y lectura】llevará el hiragana.
Formato exacto (respeta el sangrado, con dos espacios antes de →):

kanji【lectura】- "significado"
  → forma_literal_1: bloque N [HH:MM:SS]
  → forma_literal_2: bloque N [HH:MM:SS], bloque M [HH:MM:SS] (nota si aplica)

Si la palabra no tiene kanji en la lista de referencia, escribe solo la lectura, sin 【】. Antes de escribir cada línea "→", revisa que el número de bloque sea efectivamente un número (no una palabra) y que el timestamp tenga formato HH:MM:SS.
Si en este fragmento no hay vocabulario de la lista de referencia, responde solo: SIN_VOCAB"""

        resp = llm(prompt_vocab, model).strip()
        if resp and resp != "SIN_VOCAB":
            resultados_vocab.append(resp)
        else:
            resultados_vocab.append(None)  # marcador de chunk vacío para mantener índices
        save_checkpoint(ckpt_vocab, resultados_vocab)
        print(f"  [vocab] bloques {inicio+1}-{fin}/{total} [{time.strftime('%H:%M:%S')}]")

    resultados_vocab = [r for r in resultados_vocab if r]  # limpiar marcadores None

    # Construir mapa clave→nivel leyendo solo niveles hasta el seleccionado
    print(f"[INFO] Construyendo mapa de niveles (hasta {nivel})...")
    nivel_map = _construir_nivel_map(nivel)

    ref_dict = _construir_ref_vocab_dict(nivel)
    vocab_fusionado = _fusionar_vocabulario(resultados_vocab, nivel_map, ref_dict)
    out_vocab = output_dir / f"vocabulario_{nombre}_{nivel}.txt"
    out_vocab.write_text(vocab_fusionado, encoding="utf-8")
    clear_checkpoint(ckpt_vocab)
    print(f"[OK] {out_vocab}")


def _generar_readme(bloques_jp: list[dict], bloques_es: list[dict] | None,
                   nivel: str, model: str, output_dir: Path, nombre: str,
                   chunk_size: int = 10, context_size: int = 5,
                   titulo: str | None = None, anio: int | None = None) -> None:
    """
    Genera readme_<nombre>_<nivel>.txt con resumen y recomendación.
    Si se pasó --pelicula, antepone una cabecera `# Título (Año)` (el año solo
    si también se pasó --anio). Si no se pasó --pelicula, no se añade cabecera:
    el readme queda igual que antes de esta funcionalidad.
    """
    total = len(bloques_jp)
    # ── Readme (una sola llamada con resumen del SRT completo) ──
    print("[INFO] Generando readme...")
    # Para el readme usamos una muestra representativa: primero, medio y último 20%
    n_muestra = max(30, total // 5)
    muestra_jp  = bloques_jp[:n_muestra // 3] + \
                  bloques_jp[total//2 - n_muestra//6 : total//2 + n_muestra//6] + \
                  bloques_jp[-n_muestra // 3:]
    srt_muestra = "\n".join(
        f"[{b['num']}][{_ts_a_hhmmss(b['ts'])}] {b['lines']}" for b in muestra_jp
    )
    ctx_es_readme = ""
    if bloques_es:
        muestra_es = bloques_es[:n_muestra // 3] + \
                     bloques_es[total//2 - n_muestra//6 : total//2 + n_muestra//6] + \
                     bloques_es[-n_muestra // 3:]
        srt_es_m = "\n".join(
            f"[{b['num']}][{_ts_a_hhmmss(b['ts'])}] {b['lines']}" for b in muestra_es
        )
        ctx_es_readme = f"\nTRADUCCIÓN AL ESPAÑOL (muestra):\n{srt_es_m}"

    prompt_readme = f"""Eres un profesor de japonés. Genera un readme de estudio para esta película.
Escribe siempre en español de España (léxico, expresiones y ortografía peninsulares).

DIÁLOGO JAPONÉS (muestra representativa):
{srt_muestra}{ctx_es_readme}

El readme debe incluir:
1. Nivel estimado de la película y justificación breve (qué gramática/vocabulario lo determina)
2. Resumen temático del contenido (2-3 frases)
3. Puntos gramaticales más relevantes encontrados (lista breve con el patrón)
4. Vocabulario más frecuente o útil para estudiar (lista breve)
5. Recomendación: para qué nivel de estudiante es adecuada y por qué

Sé conciso y útil para un estudiante de japonés de nivel {nivel}."""

    cabecera = ""
    if titulo:
        cabecera = f"# 🎬 {titulo}" + (f" ({anio})" if anio else "") + "\n\n"

    out_readme = output_dir / f"readme_{nombre}_{nivel}.txt"
    out_readme.write_text(cabecera + llm(prompt_readme, model), encoding="utf-8")
    print(f"[OK] {out_readme}")


def generar_ficheros_estudio(bloques_jp: list[dict], bloques_es: list[dict] | None,
                              nivel: str, model: str, output_dir: Path, nombre: str,
                              chunk_size: int = 10, context_size: int = 5,
                              titulo: str | None = None, anio: int | None = None):
    """
    Orquesta la generación de los tres ficheros de estudio:
      - gramatica_<nombre>_<nivel>.txt
      - vocabulario_<nombre>_<nivel>.txt
      - readme_<nombre>_<nivel>.txt
    Cada sección se salta si el fichero de salida ya existe.
    titulo/anio (si se pasaron por --pelicula/--anio) se usan solo para la
    cabecera del readme.
    """
    args = (bloques_jp, bloques_es, nivel, model, output_dir, nombre, chunk_size, context_size)

    out_gram  = output_dir / f"gramatica_{nombre}_{nivel}.txt"
    out_vocab = output_dir / f"vocabulario_{nombre}_{nivel}.txt"
    out_read = output_dir / f"readme_{nombre}_{nivel}.txt"

    if out_gram.exists():
        print(f"[INFO] Gramática ya existe, saltando: {out_gram}")
    else:
        model  = MODEL_FAST #la gramática no perdía mucho con el fast
        _generar_gramatica(*args)

    if out_vocab.exists():
        print(f"[INFO] Vocabulario ya existe, saltando: {out_vocab}")
    else:
        _generar_vocabulario(*args)

    if out_read.exists():
        print(f"[INFO] Readme ya existe, saltando: {out_read}")
    else:
        _generar_readme(*args, titulo=titulo, anio=anio)

# ─────────────────────────── Import ES ───────────────────────────

def matchear_import_es(bloques_jp: list[dict], srt_es_path: Path) -> tuple[list, list, list, list]:
    """
    Importa SRT español y matchea con JP por posición.
    Usa los timestamps del ES (suelen ser de mejor calidad que Whisper).
    Devuelve (bloques_jp_matched, traducciones, timestamps, nums).
    """
    bloques_es = parse_srt(srt_es_path)
    n = min(len(bloques_jp), len(bloques_es))
    if len(bloques_jp) != len(bloques_es):
        print(f"[WARN] Bloques JP ({len(bloques_jp)}) ≠ bloques ES ({len(bloques_es)}). "
              f"Usando los primeros {n}.", file=sys.stderr)

    bloques_jp_matched = bloques_jp[:n]
    traducciones       = [bloques_es[i]["lines"] for i in range(n)]
    timestamps         = [bloques_es[i]["ts"]    for i in range(n)]
    nums               = [bloques_es[i]["num"]   for i in range(n)]

    return bloques_jp_matched, traducciones, timestamps, nums


# ─────────────────────────── Main ───────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Pipeline de traducción y estudio de SRT japonés",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input", type=Path,
                        help="SRT japonés limpio de entrada")
    parser.add_argument("--speed", choices=["slow", "fast", "qwen"], default="slow",
                        help="Modelo LLM: slow=gemma4:31b (default), fast=gemma4:26b, qwen=qwen3.8:27b")
    parser.add_argument("--nivel", choices=["A1", "A2.1", "A2.2", "A2B1", "auto"],
                        default="auto",
                        help="Nivel de adaptación kanji→hiragana (default: auto)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Directorio de salida (default: mismo que input)")
    parser.add_argument("--chunk", type=int, default=10,
                        help="Bloques por llamada LLM en traducción (default: 10)")
    parser.add_argument("--context", type=int, default=5,
                        help="Bloques de contexto previo por chunk (default: 5)")
    parser.add_argument("--analyze", action="store_true",
                        help="Solo estima el nivel con gemma4:26b. No genera ficheros.")
    parser.add_argument("--analyze-bilingual", action="store_true", dest="analyze_bilingual",
                        help="Genera ficheros de estudio con ejemplos JP+ES. Requiere --import-es.")
    parser.add_argument("--import-es", type=Path, default=None, dest="import_es",
                        help="SRT español externo. Usa sus timestamps, no traduce.")
    parser.add_argument("--solo-jp", action="store_true", dest="solo_jp",
                        help="Genera también SRT solo japonés adaptado al nivel.")
    parser.add_argument("--solo-srt-es", action="store_true", dest="solo_srt_es",
                        help="Solo traduce: genera {nombre}_es.srt sin nivel. Ignora --nivel; no genera hiragana, dual, JP ni ficheros de estudio. Conserva los checkpoints de traducción y meta para reutilizarlos en una pasada posterior con --nivel.")
    parser.add_argument("--pelicula", type=str, default=None,
                        help="Titulo de la pelicula para buscar en Wikipedia. "
                             "Default: nombre del fichero SRT.")
    parser.add_argument("--anio", type=int, default=None,
                        help="Anio de estreno para afinar busqueda en Wikipedia. "
                             "Default: ninguno.")

    args = parser.parse_args()

    # ── Validaciones ──
    if not args.input.exists():
        print(f"[ERROR] No existe: {args.input}", file=sys.stderr)
        sys.exit(1)
    if args.analyze_bilingual and not args.import_es:
        print("[ERROR] --analyze-bilingual requiere --import-es", file=sys.stderr)
        sys.exit(1)
    if args.import_es and not args.import_es.exists():
        print(f"[ERROR] No existe: {args.import_es}", file=sys.stderr)
        sys.exit(1)

    # ── Setup ──
    output_dir = args.output or args.input.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    nombre = args.input.stem
    speedmap = {
        "fast": MODEL_FAST,
        "slow": MODEL_SLOW,
        "qwen": MODEL_QWEN
    }
    model  = speedmap.get(args.speed, MODEL_SLOW)

    t_inicio = time.time()
    print(f"[INFO] Leyendo {args.input}...")
    bloques_jp = parse_srt(args.input)
    print(f"[INFO] {len(bloques_jp)} bloques leídos")
    srt_text = "\n".join(b["lines"] for b in bloques_jp)

    # ── MODO --analyze: solo estimación de nivel ──
    if args.analyze:
        print("[INFO] Estimando nivel con gemma4:26b (think=false)...")
        jlpt, marugoto, justificacion = estimar_nivel(bloques_jp)
        print(f"\n{'='*40}")
        print(f"  Nivel JLPT estimado  : {jlpt}")
        print(f"  Equivalencia Marugoto: {marugoto}")
        print(f"  Justificación        : {justificacion}")
        print(f"{'='*40}")
        print(f"Puedes usar este nivel con --nivel {marugoto} para lanzar la traducción.")
        return

    # ── Resolución de nivel ──
    if args.solo_srt_es:
        if args.nivel != "auto":
            print("[WARN] --solo-srt-es activo: --nivel ignorado.")
        nivel = None
    elif args.nivel == "auto":
        print("[INFO] Estimando nivel automáticamente...")
        jlpt, nivel, justificacion = estimar_nivel(bloques_jp)
        print(f"[INFO] JLPT estimado: {jlpt} → Marugoto: {nivel}")
    else:
        nivel = args.nivel
        print(f"[INFO] Nivel fijado manualmente: {nivel}")

    # ── MODO --import-es ──
    if args.import_es:
        print(f"[INFO] Importando traducción ES desde {args.import_es}...")
        bloques_jp_m, traducciones, timestamps, nums = matchear_import_es(
            bloques_jp, args.import_es
        )

        if args.solo_srt_es:
            out_es = output_dir / f"{nombre}_es.srt"
            write_srt_es(traducciones, timestamps, nums, out_es)
            print(f"[OK] {out_es}")
            return

        print(f"[INFO] Adaptando japonés al nivel {nivel}...")
        bloques_jp_adapted = aplicar_hiragana(
            bloques_jp_m, nivel, model, output_dir, nombre
        )

        # Reconstruir bloques adaptados con timestamps correctos
        for b, ts, num in zip(bloques_jp_adapted, timestamps, nums):
            b["ts"]  = ts
            b["num"] = num

        # SRT dual
        out_dual = output_dir / f"{nombre}_{nivel}.srt"
        write_srt_dual(bloques_jp_adapted, traducciones, timestamps, nums, out_dual)

        # SRT solo ES
        out_es = output_dir / f"{nombre}_{nivel}_es.srt"
        write_srt_es(traducciones, timestamps, nums, out_es)

        # SRT solo JP
        if args.solo_jp:
            out_jp = output_dir / f"{nombre}_{nivel}_jp.srt"
            write_srt_jp(bloques_jp_adapted, out_jp)

        # Ficheros de estudio
        bloques_es_estudio = None
        if args.analyze_bilingual:
            bloques_es_estudio = [
                {"num": num, "ts": ts, "lines": t}
                for num, ts, t in zip(nums, timestamps, traducciones)
            ]
        generar_ficheros_estudio(
            bloques_jp_adapted, bloques_es_estudio,
            nivel, model, output_dir, nombre,
            chunk_size=args.chunk, context_size=args.context,
            titulo=args.pelicula, anio=args.anio
        )
        return

    # ── MODO normal: traducción completa ──

    out_dual = output_dir / f"{nombre}_{nivel}.srt" if nivel else None

    if out_dual and out_dual.exists():
        # SRT ya generado — saltar traducción e hiragana, ir directo a ficheros de estudio
        print(f"[INFO] SRT dual ya existe: {out_dual}")
        print(f"[INFO] Saltando traducción e hiragana, generando solo ficheros de estudio...")
        # Extraer solo los bloques JP del dual (tienen {\an8}), eliminando el tag
        _todos_dual = parse_srt(out_dual)
        bloques_jp_adapted = [
            {**b, "lines": b["lines"][len(r"{\an8}"):]}
            for b in _todos_dual if b["lines"].startswith(r"{\an8}")
        ]
        # Recuperar el español del SRT dual
        bloques_es = _leer_es_de_srt_dual(out_dual, bloques_jp)

        # SRT solo ES — extraído del dual si no existe ya
        out_es = output_dir / f"{nombre}_{nivel}_es.srt"
        if not out_es.exists():
            _ts_es  = [b["ts"]  for b in bloques_es]
            _nums_es = [b["num"] for b in bloques_es]
            _txt_es  = [b["lines"].removeprefix(r"{\an2}") for b in bloques_es]
            write_srt_es(_txt_es, _ts_es, _nums_es, out_es)
    else:
        # Titulo para Wikipedia: parametro o nombre del fichero
        titulo_wiki = args.pelicula or nombre
        if not args.pelicula:
            print(f"[INFO] --pelicula no especificado, buscando en Wikipedia por: '{titulo_wiki}'")
        if not args.anio:
            print(f"[INFO] --anio no especificado, busqueda sin filtro de anio")

        # Checkpoint de meta: resumen + genero (para no repetir Wikipedia al reanudar)
        ckpt_meta_file = checkpoint_path(output_dir, nombre, "meta")
        ckpt_meta = load_checkpoint(ckpt_meta_file)
        if ckpt_meta:
            resumen = ckpt_meta["data"][0]
            genero  = ckpt_meta["data"][1]
            print(f"[INFO] Resumen recuperado de checkpoint (evitando llamada a Wikipedia)")
        else:
            # Buscar sinopsis y género en Wikipedia
            print(f"[INFO] Buscando sinopsis en Wikipedia...")
            plot, genero = obtener_plot_wikipedia(titulo_wiki, args.anio)
            resumen, genero = resumir_plot(plot, titulo_wiki, genero)
            save_checkpoint(ckpt_meta_file, [resumen, genero])

        print(f"[INFO] Traduciendo con {model} (think=false)...")
        traducciones, ckpt_trad = traducir_completo(
            bloques_jp, model, args.chunk, args.context, output_dir, nombre,
            resumen=resumen, titulo=titulo_wiki, genero=genero
        )

        # SRT solo ES — se puede escribir en cuanto la traducción está completa
        out_es = output_dir / (f"{nombre}_es.srt" if args.solo_srt_es
                               else f"{nombre}_{nivel}_es.srt")
        _ts_orig  = [b["ts"]  for b in bloques_jp]
        _nums_orig = [b["num"] for b in bloques_jp]
        write_srt_es(traducciones, _ts_orig, _nums_orig, out_es)
        if args.solo_srt_es:
            print(f"[OK] {out_es}")
            return

        print(f"[INFO] Adaptando japonés al nivel {nivel}...")
        bloques_jp_adapted, ckpt_hira = aplicar_hiragana(
            bloques_jp, nivel, model, output_dir, nombre
        )

        timestamps = [b["ts"]  for b in bloques_jp]
        nums       = [b["num"] for b in bloques_jp]

        # SRT dual — a partir de aquí la traducción está en disco, se pueden borrar checkpoints
        write_srt_dual(bloques_jp_adapted, traducciones, timestamps, nums, out_dual)
        clear_checkpoint(ckpt_trad)
        clear_checkpoint(ckpt_hira)
        clear_checkpoint(ckpt_meta_file)
        print(f"[OK] {out_dual}")

        # SRT solo JP
        if args.solo_jp:
            out_jp = output_dir / f"{nombre}_{nivel}_jp.srt"
            write_srt_jp(bloques_jp_adapted, out_jp)

        bloques_es = [
            {"num": b["num"], "ts": b["ts"], "lines": t}
            for b, t in zip(bloques_jp, traducciones)
        ]

    # Ficheros de estudio (siempre bilingüe en modo normal)
    generar_ficheros_estudio(
        bloques_jp_adapted, bloques_es,
        nivel, model, output_dir, nombre,
        chunk_size=args.chunk, context_size=args.context,
        titulo=args.pelicula, anio=args.anio
    )

    t_total = time.time() - t_inicio
    horas   = int(t_total // 3600)
    minutos = int((t_total % 3600) // 60)
    segundos = int(t_total % 60)
    print(f"\n[✓] Proceso completado en {horas:02d}h {minutos:02d}m {segundos:02d}s")


if __name__ == "__main__":
    main()
