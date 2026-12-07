#!/usr/bin/env python3
"""
generar_quiz.py - Genera fichero de quiz para el visor de estudio japonés.

Lee los ficheros de gramática y vocabulario de una película/nivel y genera
un JSON con preguntas y distractores usando el modelo local (Ollama).

USO:
  python3 generar_quiz.py <directorio_pelicula> [--nivel NIVEL] [--speed fast|slow]
                          [--distractores N] [--batch N]

ARGUMENTOS:
  directorio          Carpeta que contiene los ficheros gramatica_*.txt y vocabulario_*.txt
  --nivel NIVEL       Nivel a procesar (ej: A2_2). Si no se indica, muestra los disponibles.
  --speed fast|slow   Modelo a usar: fast=gemma4:26b, slow=gemma4:31b (default: slow)
  --distractores N    Número de distractores por entrada (default: 12)
  --batch N           Entradas por llamada al LLM (default: 5)

FICHERO GENERADO:
  quiz_<nombre>_<nivel>.json   En el mismo directorio de entrada

EJEMPLOS:
  python3 generar_quiz.py ./MyTomorrow --nivel A2_2
  python3 generar_quiz.py ./MyTomorrow --nivel A2_2 --speed fast --distractores 10
  python3 generar_quiz.py ./MyTomorrow   # muestra niveles disponibles y sale
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

# ─────────────────────────── Configuración ───────────────────────────

OLLAMA_URL  = "http://localhost:11434/api/generate"
MODEL_SLOW  = "gemma4:31b"
MODEL_FAST  = "gemma4:26b"

DEFAULT_DISTRACTORES = 12
DEFAULT_BATCH        = 5

# ─────────────────────────── LLM ───────────────────────────

def modelo_no_encontrado(model: str):
    """Ollama responde 404 "not found" cuando el modelo no está descargado."""
    print(f"\n[ERROR] El modelo '{model}' no está descargado en Ollama.\n"
          f"        Descárgalo con:  ollama pull {model}\n"
          f"        (con Ollama en Docker:  docker exec ollama ollama pull {model})",
          file=sys.stderr)
    sys.exit(1)


def llm(prompt: str, model: str, temperature: float = 0.3, num_predict: int = 300) -> str:
    """
    Llama a Ollama. think:false siempre.
    temperature baja para generar_quiz (queremos coherencia, no variedad).
    num_predict: límite de tokens de salida (400 para distractores_palabra paso 1).
    """
    payload = {
        "model":       model,
        "prompt":      prompt,
        "stream":      False,
        "think":       False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=300)
        if resp.status_code == 404 and "not found" in resp.text.lower():
            modelo_no_encontrado(model)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        print("[ERROR] No se puede conectar con Ollama. ¿Está en marcha?", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] LLM ({model}): {e}", file=sys.stderr)
        #print(prompt)
        sys.exit(1)


def ollama_disponible() -> bool:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


# ─────────────────────────── Checkpoint ───────────────────────────

def checkpoint_path(output_dir: Path, nombre: str, nivel: str, etapa: str) -> Path:
    return output_dir / f".ckpt_quiz_{nombre}_{nivel}_{etapa}.json"


def load_checkpoint(path: Path) -> list | None:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            print(f"[INFO] Checkpoint encontrado: {path.name} ({len(data)} entradas)")
            return data
        except Exception:
            pass
    return None


def save_checkpoint(path: Path, data: list):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def clear_checkpoint(path: Path):
    if path.exists():
        path.unlink()


def categorias_completas(path: Path, gram_items: list[dict]) -> list[dict] | None:
    """
    Comprueba si el fichero de categorías ya existe en disco y cubre exactamente
    los mismos patrones (mismos ids) que gram_items.
    Devuelve la lista de categorías si es así, o None si no existe, está
    corrupto, o no coincide (p.ej. porque la gramática se editó después).
    """
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, list):
        return None
    ids_esperados = {g["id"] for g in gram_items}
    ids_fichero    = {d.get("id") for d in data if isinstance(d, dict)}
    if ids_esperados != ids_fichero:
        return None
    return data


# ─────────────────────────── Parser gramática ───────────────────────────

def parse_gramatica(txt: str) -> list[dict]:
    """
    Parsea el fichero de gramática y devuelve lista de entradas.
    Cada entrada: {id, patron, ejemplos: [{frase_jp, traduccion}]}
    Solo se incluyen ejemplos con frase_jp Y traduccion ambas presentes.
    """
    entradas = []
    entrada_actual = None

    for linea in txt.splitlines():
        linea = linea.rstrip()

        # Cabecera de patrón: [G-01] V-て しまいました
        m = re.match(r"^\[G-(\d+)\]\s+(.+)$", linea)
        if m:
            if entrada_actual and entrada_actual["ejemplos"]:
                entradas.append(entrada_actual)
            entrada_actual = {
                "id":       f"G-{m.group(1).zfill(2)}",
                "patron":   m.group(2).strip(),
                "ejemplos": [],
            }
            continue

        if entrada_actual is None:
            continue

        # Línea de ejemplo: → Ejemplo: 「...」(traduccion) - bloque ...
        if linea.strip().startswith("→ Ejemplo:"):
            contenido = linea.strip()[len("→ Ejemplo:"):].strip()
            # Extraer frase japonesa entre 「」
            m_jp = re.search(r"「([^」]+)」", contenido)
            # Extraer traducción entre paréntesis (primer grupo de paréntesis)
            m_es = re.search(r"」\s*\(([^)]+)\)", contenido)
            if m_jp and m_es:
                entrada_actual["ejemplos"].append({
                    "frase_jp":    m_jp.group(1).strip(),
                    "traduccion":  m_es.group(1).strip(),
                })

    # Última entrada
    if entrada_actual and entrada_actual["ejemplos"]:
        entradas.append(entrada_actual)

    return entradas


# ─────────────────────────── Parser vocabulario ───────────────────────────

def parse_vocabulario(txt: str) -> list[dict]:
    """
    Parsea el fichero de vocabulario y devuelve lista de entradas.
    Cada entrada: {palabra_jp, lectura, traduccion, nivel, nota}
    Filtra entradas sin traducción real (ruidos como あ, etc.)

    Solo se usa la línea de cabecera de cada palabra (forma de diccionario)
    para generar la pregunta y los distractores. Las líneas de variante
    conjugada que cuelgan debajo (formato nuevo) NO se tratan como entradas
    propias del quiz -- sus bloques/timestamps se ignoran por completo --
    pero SÍ se recorren para extraer la primera nota disponible, si la hay.
    """
    entradas = []
    entrada_actual = None

    # Cabecera: 恋【こい】- "amor, enamoramiento"
    # También cubre: だって【だって】- "es que, por eso"
    # Y sin furigana: あ- "ah"
    # Y con tag de nivel al final (formato nuevo): 食べる【たべる】- "comer"|A1
    re_cabecera = re.compile(
        r'^([^→\s][^-\[]*?)(?:【([^】]*)】)?\s*-\s*"(.+?)"(?:\|([A-Za-z0-9._]+))?\s*$'
    )
    # Línea de variante (formato nuevo): "→ NOMBRE: bloque N [ts]... (nota)"
    # Solo se usa la nota si NOMBRE coincide exactamente con la cabecera
    # (p.ej. "私" sí, pero "私たち" no debe aportar su nota "(plural)" a "私").
    re_variante = re.compile(r"^→\s*([^:]+):\s*(.*)$")
    re_nota_variante = re.compile(r"\(([^)]+)\)\s*$")

    for linea in txt.splitlines():
        linea = linea.rstrip()
        if not linea.strip():
            continue

        m = re_cabecera.match(linea)
        if m:
            if entrada_actual and _vocab_valido(entrada_actual):
                entradas.append(entrada_actual)
            palabra    = m.group(1).strip()
            lectura    = m.group(2).strip() if m.group(2) else palabra
            traduccion = m.group(3).strip()
            nivel      = m.group(4).strip() if m.group(4) else None
            entrada_actual = {
                "palabra_jp":   palabra,
                "lectura":      lectura,
                "traduccion":   traduccion,
                "nivel":        nivel,
                "nota":         "",
            }
            continue

        if entrada_actual is None:
            continue

        linea_s = linea.strip()

        # Línea que no es cabecera-con-traducción ni continuación (→): probablemente
        # una cabecera sin traducción -- cierra la entrada actual para que sus "→"
        # no se atribuyan por error a la palabra anterior.
        if not linea_s.startswith("→"):
            if _vocab_valido(entrada_actual):
                entradas.append(entrada_actual)
            entrada_actual = None
            continue

        # Formato antiguo: línea de nota independiente
        if linea_s.startswith("→ Nota:"):
            if not entrada_actual["nota"]:
                entrada_actual["nota"] = linea_s[len("→ Nota:"):].strip()
            continue

        # Formato nuevo: línea de variante conjugada. Solo interesa la nota
        # entre paréntesis, y solo si la variante es literalmente la misma
        # palabra que la cabecera (no una forma conjugada ni un compuesto).
        # Los bloques se ignoran para el quiz en cualquier caso.
        if linea_s.startswith("→") and not entrada_actual["nota"]:
            m_var = re_variante.match(linea_s)
            if m_var and m_var.group(1).strip() == entrada_actual["palabra_jp"]:
                m_nota = re_nota_variante.search(m_var.group(2))
                if m_nota:
                    entrada_actual["nota"] = m_nota.group(1).split(";")[0].strip()

    if entrada_actual and _vocab_valido(entrada_actual):
        entradas.append(entrada_actual)

    return entradas


def _vocab_valido(e: dict) -> bool:
    """Descarta entradas sin valor pedagógico: traducciones triviales de 1 char, etc."""
    palabra = e["palabra_jp"].strip()
    trad    = e["traduccion"].strip()
    # Descartar palabras de 1 carácter sin nota (ruidos como あ)
    if len(palabra) == 1 and not e["nota"]:
        return False
    # Descartar si la traducción es solo una interjección
    if trad.lower() in ("ah", "oh", "eh", "hm", "hmm", "mm"):
        return False
    return True


# ─────────────────────────── Clasificación de categoría — Gramática ───────────────────────────

CATEGORIAS_GRAMATICA = [
    "verbal", "condicional", "adjetival", "nominal",
    "pasiva", "potencial", "cambio_estado", "modal", "particula", "otros",
]

PROMPT_CATEGORIA = """\
Eres un profesor de japonés. Clasifica el siguiente patrón gramatical en UNA sola categoría.

Categorías posibles (usa exactamente una de estas palabras):
- verbal: formas verbales, aspecto, tiempo (V-て, V-た, V-ます...)
- condicional: condicionales y causales (たら, ば, ので, から, と)
- adjetival: construcciones con イA/ナA
- nominal: nominalizaciones, modificadores de sustantivo (の, という, めいししゅうしょく)
- pasiva: voz pasiva (うけみ)
- potencial: forma potencial (かのう)
- cambio_estado: cambios de estado (へんか, なります)
- modal: probabilidad, conjetura, obligación, deseo (かもしれない, そう, べき, たい)
- particula: partículas y conectores sin marcador verbal claro (し、, でも, とき)
- otros: si no encaja claramente en ninguna anterior

Patrón: {patron}
Explicación: {explicacion}
Ejemplo de uso: {ejemplo}

Responde ÚNICAMENTE con un objeto JSON válido, sin explicaciones, sin backticks:
{{"categoria": "una_de_las_categorias"}}
"""


def clasificar_categoria_gramatica(entrada: dict, model: str) -> str:
    """
    Clasifica un patrón gramatical en una categoría fija usando el LLM.
    entrada: {id, patron, ejemplos: [{explicacion, frase_jp, traduccion, ...}]}
    Devuelve la categoría (string), "otros" si falla o la respuesta no es válida.
    """
    primer_ej = entrada["ejemplos"][0] if entrada["ejemplos"] else {}
    prompt = PROMPT_CATEGORIA.format(
        patron=entrada["patron"],
        explicacion=primer_ej.get("explicacion", "") or "(sin explicación)",
        ejemplo=primer_ej.get("frase_jp", "") or "(sin ejemplo)",
    )
    resp = llm(prompt, model, temperature=0.1)
    resp_limpia = re.sub(r"```(?:json)?", "", resp).strip().rstrip("`").strip()
    m = re.search(r"\{.*\}", resp_limpia, re.DOTALL)
    if not m:
        print(f"[WARN] {entrada['id']}: no se encontró JSON en la respuesta, usando 'otros'", file=sys.stderr)
        return "otros"
    try:
        datos = json.loads(m.group(0))
        cat = str(datos.get("categoria", "")).strip().lower()
        if cat not in CATEGORIAS_GRAMATICA:
            print(f"[WARN] {entrada['id']}: categoría '{cat}' no reconocida, usando 'otros'", file=sys.stderr)
            return "otros"
        return cat
    except json.JSONDecodeError:
        print(f"[WARN] {entrada['id']}: error parseando JSON de categoría, usando 'otros'", file=sys.stderr)
        return "otros"


# ─────────────────────────── Generación de distractores — Gramática ───────────────────────────

PROMPT_GRAM_DISTRACTORES = """\
Eres un profesor de japonés. Tu tarea es generar distractores para un quiz de gramática japonesa.

Se muestra una frase en japonés de una película y su traducción correcta al español de España.
Debes generar exactamente {n} traducciones INCORRECTAS pero plausibles.

Los distractores deben:
- Estar en español de España (léxico y expresiones peninsulares, vosotros donde corresponda)
- Parecer traducciones razonables de la frase japonesa a alguien que no conoce bien el patrón gramatical
- Ser INCORRECTOS: cambiar el matiz gramatical del patrón ({patron}), no simplemente cambiar palabras de vocabulario
- Tener longitud y registro similar a la traducción correcta
- NO ser obvios ni absurdos

Frase japonesa: {frase_jp}
Traducción CORRECTA: {traduccion}
Patrón gramatical que se está usando: {patron}

Responde ÚNICAMENTE con los {n} distractores separados por | (UNICAMENTE ESTE SEPARADOR), sin explicaciones, sin numeración, sin texto adicional.
Si no puedes generar un distractor concreto, deja ese hueco en blanco (||).
Ejemplo de formato: distractor uno|distractor dos|distractor tres
"""


def generar_distractores_gramatica(ejemplos_batch: list[dict], model: str, n: int) -> list[list[str]]:
    """
    Genera distractores para un batch de ejemplos de gramática.
    Devuelve lista de listas de distractores, en el mismo orden que ejemplos_batch.
    Hace una llamada por ejemplo. Formato de respuesta: distractor|distractor|...
    """
    resultados = []
    for ej in ejemplos_batch:
        prompt = PROMPT_GRAM_DISTRACTORES.format(
            n=n,
            patron=ej["patron"],
            frase_jp=ej["frase_jp"],
            traduccion=ej["traduccion"],
        )
        resp = llm(prompt, model, temperature=0.3)
        distractores = _parsear_lista_plana(resp, n)
        resultados.append(distractores)
    return resultados


# ─────────────────────────── Generación de distractores — Vocabulario ───────────────────────────

PROMPT_VOCAB_DISTRACTORES_TRADUCCION = """\
Eres un profesor de japonés. Tu tarea es generar distractores para un quiz de vocabulario japonés.

Se muestra una palabra japonesa y su traducción correcta al español de España.
Debes generar exactamente {n} traducciones INCORRECTAS pero plausibles.

Los distractores deben:
- Estar en español de España
- Ser palabras o expresiones del mismo campo semántico o registro (emociones, verbos de acción, sustantivos cotidianos...)
- Ser INCORRECTOS: no ser sinónimos de la traducción correcta
- Parecer plausibles para alguien que aún aprende el vocabulario
- NO ser absurdos ni demasiado alejados

Palabra japonesa: {palabra_jp} ({lectura})
Traducción CORRECTA: {traduccion}
{nota_extra}

Responde ÚNICAMENTE con los {n} distractores separados por |, sin explicaciones, sin numeración, sin texto adicional.
Si no puedes generar un distractor concreto, deja ese hueco en blanco (||).
Ejemplo de formato: distractor uno|distractor dos|distractor tres
"""

PROMPT_VOCAB_DISTRACTORES_PALABRA_P1 = """\
Eres un profesor de japonés generando distractores para un quiz de vocabulario japonés.

Necesito generar respuestas erroneas para un test, pero que sean confundibles por el alumno y así se tenga que esforzar a la hora de responder. Para ello, dado un kanji y su lectura en hiragana tienes que generar palabras que sean similares en kanjis o radicales que se parezcan, lecturas parecidas en hiragana o significados que puedan llevar a confusión. Por ejemplo, si te proporciono:

Palabra japonesa: 全部 
Lectura: ぜんぶ

Tu respuesta debería ser del siguiente tipo y formato hasta completar el número de líneas solicitadas:

全体|ぜんたい
一部分|いちぶぶん
全員|ぜんいん

Genera exactamente 12 palabras japonesas INCORRECTAS pero confundibles con la siguiente palabra japones o su lectura:

Palabra japonesa: {palabra_jp} 
Lectura: {lectura}

Genera exactamente 12 palabras japonesas INCORRECTAS pero confundibles con {palabra_jp},
por kanjis similares, lectura similar o campo semántico relacionado.
Deben ser palabras japonesas reales con la lectura correcta para esa escritura.
Si no encuentras suficientes palabras para algún criterio, completa las líneas restantes con otras palabras japonesas reales confundibles por sí mismas, las partículas に, を, etc... no hacen palabras distintas y en el resultado no se pueden repetir palabras. Intenta que las palabras lleven su kanji correspondiente, si no encuentras kanjis deja el campo en blanco (|かく). No incluyas explicaciones, numeración ni texto adicional.
"""

PROMPT_VOCAB_DISTRACTORES_PALABRA_P2 = """\
Traduce al español de España cada una de estas palabras japonesas.
Responde con exactamente {n} líneas en este formato:
書く|escribir
読む|leer
話す|hablar

Palabras a traducir:
{palabras}
No incluyas explicaciones, numeración ni texto adicional.
"""


def generar_distractores_traduccion(p: dict, model: str, n: int) -> list[str]:
    """
    Genera N distractores de traduccion (espanol) para una palabra.
    Usado en todos los modos donde la respuesta incluye la traduccion.
    Formato de respuesta: distractor|distractor|...
    """
    nota_extra = f"Contexto de uso: {p['nota']}" if p["nota"] else ""
    prompt = PROMPT_VOCAB_DISTRACTORES_TRADUCCION.format(
        n=n,
        palabra_jp=p["palabra_jp"],
        lectura=p["lectura"],
        traduccion=p["traduccion"],
        nota_extra=nota_extra,
    )
    resp = llm(prompt, model, temperature=0.3)
    return _parsear_lista_plana(resp, n)


def generar_distractores_palabra(p: dict, model: str, n: int) -> list[dict]:
    """
    Genera N distractores de palabra japonesa (palabra_jp + lectura + traduccion).
    Usado en modos donde la respuesta muestra el par kanji+lectura o kanji+traduccion.
    Solo se llama para palabras con kanji (palabra_jp != lectura).

    Paso 1: genera pares escritura|lectura (num_predict=400 para dar margen).
    Paso 2: traduce las escrituras obtenidas en batch (escritura|traduccion).
    Merge en código por escritura.
    """
    nota_extra = f"Contexto de uso: {p['nota']}" if p["nota"] else ""

    # Paso 1: pares escritura|lectura
    prompt1 = PROMPT_VOCAB_DISTRACTORES_PALABRA_P1.format(
        n=n,
        palabra_jp=p["palabra_jp"],
        lectura=p["lectura"],
        nota_extra=nota_extra,
    )
    #resp1 = llm(prompt1, "qwen3.6:27b", num_predict=400)
    resp1 = llm(prompt1, model, num_predict=400)
    print(resp1)
    pares = _parsear_lista_par(resp1, n, p["palabra_jp"])

    if not pares:
        return []

    # Paso 2: traducir escrituras en batch
    palabras_str = "\n".join(par["palabra_jp"] for par in pares)
    prompt2 = PROMPT_VOCAB_DISTRACTORES_PALABRA_P2.format(
        n=len(pares),
        palabras=palabras_str,
    )
    resp2 = llm(prompt2, model)
    traducciones = _parsear_traducciones(resp2, pares)

    # Merge por escritura
    trad_map = {t["palabra_jp"]: t["traduccion"] for t in traducciones}
    resultado = []
    for par in pares:
        trad = trad_map.get(par["palabra_jp"])
        if trad:
            resultado.append({
                "palabra_jp": par["palabra_jp"],
                "lectura":    par["lectura"],
                "traduccion": trad,
            })
    if len(resultado) < n:
        print(f"[WARN] merge: {len(resultado)}/{n} distractores_palabra para {p['palabra_jp']}", file=sys.stderr)
        #print(prompt1)
        #print(prompt2)
        #print(resp1)
    return resultado


# ─────────────────────────── Utils parseo | ───────────────────────────

def _parsear_lista_plana(resp: str, n_esperados: int) -> list[str]:
    """
    Parsea una respuesta del LLM en formato: distractor|distractor|...
    Descarta huecos vacíos (||). Devuelve lista de strings.
    """
    if not resp:
        return []
    partes = resp.split("|")
    resultado = [p.strip() for p in partes if p.strip()]
    if len(resultado) < n_esperados:
        print(f"[WARN] LLM devolvió {len(resultado)}/{n_esperados} distractores", file=sys.stderr)
        print(resp)
    return resultado


def _parsear_lista_par(resp: str, n_esperados: int, palabra_ref: str) -> list[dict]:
    """
    Parsea respuesta paso 1: escritura|lectura (una por línea).
    Descarta líneas con ≠ 2 campos, campos vacíos y duplicados.
    """
    if not resp:
        return []
    resultado = []
    vistos = {palabra_ref}
    for linea in resp.splitlines():
        linea = linea.strip()
        if not linea:
            continue
        campos = linea.split("|")
        if len(campos) != 2:
            continue
        escritura, lectura = [c.strip() for c in campos]
        if not escritura or not lectura:
            continue
        if escritura in vistos:
            continue
        vistos.add(escritura)
        resultado.append({"palabra_jp": escritura, "lectura": lectura})
    resultado = resultado[:n_esperados]
    if len(resultado) < n_esperados:
        print(f"[WARN] paso1: {len(resultado)}/{n_esperados} pares para {palabra_ref}", file=sys.stderr)
    return resultado


def _parsear_traducciones(resp: str, pares: list[dict]) -> list[dict]:
    """
    Parsea respuesta paso 2: escritura|traduccion (una por línea).
    Solo acepta escrituras presentes en pares (ignora líneas espurias del LLM).
    """
    if not resp:
        return []
    escrituras_esperadas = {par["palabra_jp"] for par in pares}
    resultado = []
    for linea in resp.splitlines():
        linea = linea.strip()
        if not linea:
            continue
        campos = linea.split("|")
        if len(campos) != 2:
            continue
        escritura, traduccion = [c.strip() for c in campos]
        if not escritura or not traduccion:
            continue
        if escritura not in escrituras_esperadas:
            continue
        resultado.append({"palabra_jp": escritura, "traduccion": traduccion})
    if len(resultado) < len(pares):
        print(f"[WARN] paso2: {len(resultado)}/{len(pares)} traducciones", file=sys.stderr)
    return resultado


# ─────────────────────────── Detección de niveles ───────────────────────────

def detectar_niveles(directorio: Path) -> dict[str, dict[str, Path]]:
    """
    Escanea el directorio y agrupa los ficheros por nivel.
    Devuelve dict: {nivel_str: {gramatica: Path, vocabulario: Path}}
    Nivel se extrae del sufijo: gramatica_NombreX_NIVEL.txt → NIVEL
    """
    niveles = {}
    # El nivel sigue el vocabulario Marugoto/JLPT: A1, A2.1, A2.2, A2B1, B1.1, B1.2...
    # Se acepta notación con punto (A2.2) y con guion bajo (A2_2).
    patron_nivel = r"(A1|A2[._]1|A2[._]2|A2B1|B1[._]1|B1[._]2|B1B2|B2)"
    for f in directorio.iterdir():
        if not f.suffix == ".txt":
            continue
        m = re.match(rf"^(gramatica|vocabulario|readme)_(.+)_{patron_nivel}\.txt$", f.name)
        if not m:
            continue
        tipo   = m.group(1)
        nombre = m.group(2)
        nivel  = m.group(3)
        if nivel not in niveles:
            niveles[nivel] = {"nombre": nombre}
        niveles[nivel][tipo] = f

    # Filtrar niveles que tengan al menos gramática y vocabulario
    validos = {k: v for k, v in niveles.items() if "gramatica" in v and "vocabulario" in v}
    return validos


# ─────────────────────────── Main ───────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Genera quiz JSON para el visor de estudio japonés."
    )
    parser.add_argument("directorio", type=Path,
                        help="Carpeta de la película con los ficheros .txt de estudio")
    parser.add_argument("--nivel", default=None,
                        help="Nivel a procesar (ej: A2_2). Sin este argumento, muestra disponibles.")
    parser.add_argument("--speed", choices=["fast", "slow"], default="slow",
                        help="Modelo: fast=gemma4:26b, slow=gemma4:31b (default: slow)")
    parser.add_argument("--distractores", type=int, default=DEFAULT_DISTRACTORES,
                        help=f"Número de distractores por entrada (default: {DEFAULT_DISTRACTORES})")
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH,
                        help=f"Entradas por llamada al LLM (default: {DEFAULT_BATCH})")
    args = parser.parse_args()

    if not args.directorio.is_dir():
        print(f"[ERROR] No existe el directorio: {args.directorio}", file=sys.stderr)
        sys.exit(1)

    # Detectar niveles disponibles
    niveles = detectar_niveles(args.directorio)
    if not niveles:
        print(f"[ERROR] No se encontraron ficheros de estudio en: {args.directorio}", file=sys.stderr)
        print("  Se esperan ficheros con el patrón: gramatica_<nombre>_<nivel>.txt", file=sys.stderr)
        sys.exit(1)

    if not args.nivel:
        if len(niveles) == 1:
            nivel_unico = next(iter(niveles))
            print(f"[INFO] Un solo nivel disponible, usando '{nivel_unico}' por defecto")
            args.nivel = nivel_unico
        else:
            print(f"Niveles disponibles en {args.directorio}:")
            for niv in sorted(niveles.keys()):
                info = niveles[niv]
                print(f"  {niv:10s}  → gramatica: {info.get('gramatica', {}).name if 'gramatica' in info else '—'}")
            print(f"\nUsa --nivel <nivel> para generar el quiz.")
            sys.exit(0)

    nivel = args.nivel
    if nivel not in niveles:
        print(f"[ERROR] Nivel '{nivel}' no encontrado. Disponibles: {', '.join(sorted(niveles.keys()))}", file=sys.stderr)
        sys.exit(1)

    info   = niveles[nivel]
    nombre = info["nombre"]
    model  = MODEL_FAST if args.speed == "fast" else MODEL_SLOW

    print(f"[INFO] Película : {nombre}")
    print(f"[INFO] Nivel    : {nivel}")
    print(f"[INFO] Modelo   : {model}")
    print(f"[INFO] Distract.: {args.distractores} por entrada")

    # Verificar Ollama
    if not ollama_disponible():
        print("[ERROR] Ollama no responde en localhost:11434. ¿Está en marcha?", file=sys.stderr)
        sys.exit(1)

    t_inicio = time.time()

    # ── Parsear ficheros de entrada ──
    print(f"\n[INFO] Parseando gramática...")
    gram_txt   = info["gramatica"].read_text(encoding="utf-8")
    gram_items = parse_gramatica(gram_txt)
    print(f"[INFO] {len(gram_items)} patrones gramaticales con {sum(len(g['ejemplos']) for g in gram_items)} ejemplos")

    print(f"[INFO] Parseando vocabulario...")
    vocab_txt   = info["vocabulario"].read_text(encoding="utf-8")
    vocab_items = parse_vocabulario(vocab_txt)
    print(f"[INFO] {len(vocab_items)} entradas de vocabulario válidas")

    # ── Output paths ──
    out_path     = args.directorio / f"quiz_{nombre}_{nivel}.json"
    out_cat_path = args.directorio / f"categorias_{nombre}_{nivel}.json"

    # ── Checkpoint paths ──
    ckpt_gram  = checkpoint_path(args.directorio, nombre, nivel, "gram")
    ckpt_vocab = checkpoint_path(args.directorio, nombre, nivel, "vocab")
    ckpt_cat   = checkpoint_path(args.directorio, nombre, nivel, "cat")

    # ──────────────────────── CATEGORÍAS DE GRAMÁTICA ────────────────────────
    print(f"\n{'='*60}")
    print(f"  GRAMÁTICA — clasificando categorías")
    print(f"{'='*60}")

    categorias_existentes = categorias_completas(out_cat_path, gram_items)
    if categorias_existentes is not None:
        print(f"[INFO] {out_cat_path.name} ya existe y cubre los {len(gram_items)} patrones, se reutiliza sin llamar al LLM")
        categorias = categorias_existentes
        clear_checkpoint(ckpt_cat)  # por si quedó uno a medias de un intento anterior incompleto
    else:
        ckpt_cat_data   = load_checkpoint(ckpt_cat) or []
        ya_clasificados = len(ckpt_cat_data)

        if ya_clasificados >= len(gram_items):
            print(f"[INFO] Categorías ya completas en checkpoint ({ya_clasificados} entradas)")
            categorias = ckpt_cat_data
        else:
            categorias     = list(ckpt_cat_data)
            pendientes_cat = gram_items[ya_clasificados:]
            total_cat      = len(gram_items)

            for i, g in enumerate(pendientes_cat, start=ya_clasificados + 1):
                cat = clasificar_categoria_gramatica(g, model)
                print(f"  [{i:3d}/{total_cat}] {g['id']} — {g['patron'][:40]} → {cat}")
                categorias.append({"id": g["id"], "patron": g["patron"], "categoria": cat})
                save_checkpoint(ckpt_cat, categorias)

        print(f"[OK] Categorías: {len(categorias)} patrones clasificados")
        out_cat_path.write_text(json.dumps(categorias, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] Categorías guardadas: {out_cat_path}")
        clear_checkpoint(ckpt_cat)

    # ──────────────────────── GRAMÁTICA ────────────────────────
    print(f"\n{'='*60}")
    print(f"  GRAMÁTICA — generando distractores")
    print(f"{'='*60}")

    # Aplanar: una pregunta por ejemplo (con referencia al patrón)
    preguntas_gram_raw = []
    for g in gram_items:
        for ej in g["ejemplos"]:
            preguntas_gram_raw.append({
                "id":          g["id"],
                "patron":      g["patron"],
                "frase_jp":    ej["frase_jp"],
                "traduccion":  ej["traduccion"],
            })

    ckpt_gram_data = load_checkpoint(ckpt_gram) or []
    ya_procesados  = len(ckpt_gram_data)

    if ya_procesados >= len(preguntas_gram_raw):
        print(f"[INFO] Gramática ya completa en checkpoint ({ya_procesados} entradas)")
        preguntas_gram = ckpt_gram_data
    else:
        preguntas_gram = list(ckpt_gram_data)
        pendientes     = preguntas_gram_raw[ya_procesados:]
        total          = len(preguntas_gram_raw)

        for i, ej in enumerate(pendientes, start=ya_procesados + 1):
            print(f"  [{i:3d}/{total}] {ej['id']} — {ej['frase_jp'][:40]}...")
            distractores = generar_distractores_gramatica([ej], model, args.distractores)[0]
            preguntas_gram.append({
                "id":          ej["id"],
                "patron":      ej["patron"],
                "frase_jp":    ej["frase_jp"],
                "traduccion_correcta": ej["traduccion"],
                "distractores":        distractores,
            })
            save_checkpoint(ckpt_gram, preguntas_gram)

    print(f"[OK] Gramática: {len(preguntas_gram)} preguntas generadas")

    # ──────────────────────── VOCABULARIO ────────────────────────
    print(f"\n{'='*60}")
    print(f"  VOCABULARIO — generando distractores")
    print(f"{'='*60}")

    ckpt_vocab_data = load_checkpoint(ckpt_vocab) or []
    ya_procesados_v = len(ckpt_vocab_data)

    if ya_procesados_v >= len(vocab_items):
        print(f"[INFO] Vocabulario ya completo en checkpoint ({ya_procesados_v} entradas)")
        preguntas_vocab = ckpt_vocab_data
    else:
        preguntas_vocab = list(ckpt_vocab_data)
        pendientes_v    = vocab_items[ya_procesados_v:]
        total_v         = len(vocab_items)

        for i, p in enumerate(pendientes_v, start=ya_procesados_v + 1):
            tiene_kanji = p["palabra_jp"] != p["lectura"]
            print(f"  [{i:3d}/{total_v}] {p['palabra_jp']} ({p['lectura']}) — {p['traduccion'][:40]}")

            # Distractores de traduccion: para todos los modos
            print(f"          → distractores traduccion...")
            dist_trad = generar_distractores_traduccion(p, model, args.distractores)

            # Distractores de palabra japonesa: solo para entradas con kanji
            dist_palabra = []
            if tiene_kanji:
                print(f"          → distractores palabra (kanji+lectura+traduccion)...")
                dist_palabra = generar_distractores_palabra(p, model, args.distractores)

            preguntas_vocab.append({
                "palabra_jp":            p["palabra_jp"],
                "lectura":               p["lectura"],
                "traduccion_correcta":   p["traduccion"],
                "nota":                  p["nota"],
                "tiene_kanji":           tiene_kanji,
                "distractores_traduccion": dist_trad,
                "distractores_palabra":    dist_palabra,
            })
            save_checkpoint(ckpt_vocab, preguntas_vocab)

    print(f"[OK] Vocabulario: {len(preguntas_vocab)} preguntas generadas")

    # ──────────────────────── Guardar JSON final ────────────────────────
    quiz = {
        "meta": {
            "nombre":      nombre,
            "nivel":       nivel,
            "modelo":      model,
            "distractores_por_entrada": args.distractores,
            "generado":    time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "gramatica":   preguntas_gram,
        "vocabulario": preguntas_vocab,
    }

    out_path.write_text(json.dumps(quiz, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Quiz guardado: {out_path}")

    # Limpiar checkpoints
    clear_checkpoint(ckpt_gram)
    clear_checkpoint(ckpt_vocab)

    t_total  = time.time() - t_inicio
    horas    = int(t_total // 3600)
    minutos  = int((t_total % 3600) // 60)
    segundos = int(t_total % 60)
    n_con_kanji = sum(1 for p in preguntas_vocab if p.get("tiene_kanji"))
    n_sin_kanji = len(preguntas_vocab) - n_con_kanji
    print(f"[✓] Completado en {horas:02d}h {minutos:02d}m {segundos:02d}s")
    print(f"    Gramatica  : {len(preguntas_gram)} preguntas")
    print(f"    Vocabulario: {len(preguntas_vocab)} preguntas")
    print(f"      con kanji (3 modos): {n_con_kanji}")
    print(f"      sin kanji (1 modo) : {n_sin_kanji}")
    print(f"    Distractores/entrada: {args.distractores}")


if __name__ == "__main__":
    main()

