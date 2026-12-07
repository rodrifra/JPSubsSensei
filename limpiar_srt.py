#!/usr/bin/env python3
"""
limpiar_srt.py — Limpieza semántica de SRT japonés via LLM

Identifica y elimina bloques que no son diálogo de personaje:
BSO, canciones, TV de fondo, anuncios, ruido ininteligible, etc.

Uso:
  python limpiar_srt.py input.srt
  python limpiar_srt.py input.srt --action review
  python limpiar_srt.py input.srt --speed fast --action delete
"""

import argparse
import hashlib
import json
import re
import readline
import sys
import requests
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/generate"

MODELS = {
    "slow": "gemma4:31b",
    "fast": "gemma4:26b",
}

CHUNK_SIZE = 20
CONTEXT_SIZE = 5

REINTENTOS = 2            # reintentos por chunk tras el primer intento
MAX_FALLOS_SEGUIDOS = 3   # chunks seguidos sin analizar antes de abortar

# ---------------------------------------------------------------------------
# Parseo de SRT
# ---------------------------------------------------------------------------

def ts_to_s(ts):
    h, m, rest = ts.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_srt(path, descartados=None):
    """Devuelve lista de dicts: {num, ts, start_s, end_s, dur_s, text, raw}.
    Si se pasa una lista en `descartados`, se rellena con los bloques que no se pudieron leer."""
    content = Path(path).read_text(encoding="utf-8-sig")
    raw_blocks = re.split(r"\n\n+", content.strip())
    blocks = []
    for rb in raw_blocks:
        lines = rb.strip().split("\n")
        if len(lines) < 3:
            if descartados is not None:
                descartados.append(rb.strip())
            continue
        try:
            num = int(lines[0].strip())
            ts = lines[1].strip()
            text = "\n".join(lines[2:]).strip()
            start_str, end_str = ts.split(" --> ")
            start_s = ts_to_s(start_str.strip())
            end_s = ts_to_s(end_str.strip())
            blocks.append({
                "num": num,
                "ts": ts,
                "start_s": start_s,
                "end_s": end_s,
                "dur_s": end_s - start_s,
                "text": text,
                "raw": rb.strip(),
            })
        except Exception:
            if descartados is not None:
                descartados.append(rb.strip())
            continue
    return blocks


def write_srt(blocks, path):
    """Escribe lista de bloques como SRT reindexado."""
    lines = []
    for i, b in enumerate(blocks, 1):
        lines.append(str(i))
        lines.append(b["ts"])
        lines.append(b["text"])
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

def modelo_no_encontrado(model: str):
    """Ollama responde 404 "not found" cuando el modelo no está descargado."""
    print(f"\n[ERROR] El modelo '{model}' no está descargado en Ollama.\n"
          f"        Descárgalo con:  ollama pull {model}\n"
          f"        (con Ollama en Docker:  docker exec ollama ollama pull {model})",
          file=sys.stderr)
    sys.exit(1)


def llm_call(model, prompt):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.1},
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=300)
    if resp.status_code == 404 and "not found" in resp.text.lower():
        modelo_no_encontrado(model)
    resp.raise_for_status()
    return resp.json()["response"].strip()


def build_prompt(context_blocks, chunk_blocks):
    """
    Construye el prompt para identificar bloques a eliminar.
    context_blocks: bloques previos (solo contexto, no analizar)
    chunk_blocks: bloques a analizar
    """
    ctx_text = ""
    if context_blocks:
        ctx_text = "CONTEXTO PREVIO (solo referencia, no analizar):\n"
        for b in context_blocks:
            ctx_text += f"[{b['num']}] ({b['dur_s']:.1f}s) {b['text']}\n"
        ctx_text += "\n"

    chunk_text = "BLOQUES A ANALIZAR:\n"
    for b in chunk_blocks:
        chunk_text += f"[{b['num']}] ({b['dur_s']:.1f}s) {b['text']}\n"

    prompt = f"""Eres un asistente especializado en subtítulos japoneses de cine.

Tienes que decidir, para cada bloque, si se ELIMINA, se CORRIGE, o se deja TAL CUAL.

ELIMINAR (el bloque entero desaparece):
- Música de fondo o BSO sin voz (bloques largos de silencio o música)
- Canciones (letras cantadas, no habladas)
- Sonido de televisión, radio o anuncios de fondo
- Fragmentos ininteligibles o ruido captado por error
- Anotaciones para sordos que describen un sonido o acción, y NO contienen
  ningún diálogo real en el mismo bloque: suspiros, pasos, golpes en la puerta,
  claxon, notas musicales (♪), etc. Ejemplos: "（ため息）" (suspiro),
  "（ノック）" (llamada a la puerta), "♪～". Si el bloque es solo esto, eliminar.

CORREGIR (el bloque se queda, pero se reescribe el texto):
- Cuando un paréntesis al principio del bloque es una ETIQUETA de quién habla
  (nombre de personaje, o un rol como "看護師" enfermera) y justo después, en el
  mismo bloque, hay diálogo real hablado. El texto corregido es el diálogo SIN
  la etiqueta. Ejemplo: "（秋人）きれいな色だね" → corregido: "きれいな色だね".
- Si un paréntesis describe un sonido/acción (como en la lista de eliminar) pero
  el mismo bloque TAMBIÉN tiene diálogo real a continuación, no se elimina el
  bloque entero: se corrige quitando solo esa parte y dejando el diálogo.

NO TOCAR (se queda exactamente igual, ni eliminar ni corregir):
- Cualquier paréntesis que sea parte del propio contenido hablado o pensado: un
  pensamiento en voz interior, una narración en off, un susurro entre paréntesis
  que ES el diálogo en sí — no una etiqueta de quién habla ni una descripción de
  sonido. Si hay duda razonable de si es una etiqueta/sonido o si es contenido
  real del personaje, NO lo toques.
- Todo diálogo hablado por personajes, aunque sea una sola sílaba o interjección
  (ああ、うん、え、etc.)

{ctx_text}{chunk_text}

Responde ÚNICAMENTE con un objeto JSON con esta estructura exacta, sin texto
adicional, sin markdown:
{{"eliminar": [lista de números de bloque a eliminar],
  "razon": {{"numero": "explicación breve"}},
  "corregir": {{"numero": "texto corregido del bloque, sin la etiqueta o el sonido"}}}}

Si no hay nada que eliminar ni corregir: {{"eliminar": [], "razon": {{}}, "corregir": {{}}}}"""

    return prompt


def parse_llm_response(response):
    """Extrae y valida el JSON de la respuesta del LLM.
    Devuelve {"eliminar": [int], "razon": {str: str}, "corregir": {str: str}}
    o None si la respuesta no es válida (nunca se trata como 'chunk limpio')."""
    clean = re.sub(r"```(?:json)?", "", response).strip().rstrip("`").strip()
    match = re.search(r"\{.*\}", clean, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    eliminar = data.get("eliminar", [])
    razon = data.get("razon", {})
    corregir = data.get("corregir", {})
    if not isinstance(eliminar, list) or not isinstance(razon, dict) or not isinstance(corregir, dict):
        return None
    try:
        eliminar = [int(x) for x in eliminar]
    except (TypeError, ValueError):
        return None
    if not all(isinstance(v, str) for v in corregir.values()):
        return None
    razon = {str(k): str(v) for k, v in razon.items()}
    return {"eliminar": eliminar, "razon": razon, "corregir": corregir}


def analizar_chunk(model, ctx, chunk):
    """Llama al LLM con reintentos. Devuelve (resultado, "") o (None, motivo)."""
    prompt = build_prompt(ctx, chunk)
    motivo = ""
    for intento in range(1, REINTENTOS + 2):
        espera = 0
        try:
            response = llm_call(model, prompt)
        except (OSError, KeyError, ValueError) as e:   # red, timeout, HTTP, JSON de Ollama
            motivo = f"error de Ollama: {type(e).__name__}"
            espera = 2 * intento
        else:
            result = parse_llm_response(response)
            if result is not None:
                return result, ""
            motivo = "respuesta no válida"
        if intento <= REINTENTOS:
            print(f"[{motivo}, reintento {intento}/{REINTENTOS}]", end=" ", flush=True)
            time.sleep(espera)
    return None, motivo


def resolver_chunk(result, chunk):
    """Filtra la respuesta validada: solo bloques del chunk y sin contradicciones.
    Devuelve {"eliminar": {num: razon}, "corregir": {num: texto}} (claves str)."""
    chunk_nums = {b["num"] for b in chunk}
    eliminar = {}
    for num in result["eliminar"]:
        if num in chunk_nums:
            eliminar[str(num)] = result["razon"].get(str(num), "")
    corregir = {}
    for num_str, texto in result["corregir"].items():
        try:
            num = int(num_str)
        except ValueError:
            continue
        if num not in chunk_nums or str(num) in eliminar:
            continue  # fuera de este chunk, o contradice una eliminación
        if texto.strip():
            corregir[str(num)] = texto.strip()
    return {"eliminar": eliminar, "corregir": corregir}


# ---------------------------------------------------------------------------
# Checkpoint (progreso del análisis LLM)
# ---------------------------------------------------------------------------

def ckpt_path(output_path):
    return Path(str(output_path) + ".ckpt.json")


def firma_ckpt(input_path, model, args, n_blocks):
    """Identifica la ejecución: un checkpoint solo vale si coincide todo."""
    return {
        "sha1": hashlib.sha1(Path(input_path).read_bytes()).hexdigest(),
        "model": model,
        "chunk": args.chunk,
        "context": args.context,
        "n_blocks": n_blocks,
    }


def cargar_ckpt(path, firma):
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        print(f"Aviso: no se pudo leer {path.name}; se empieza de cero.")
        return {}
    if data.get("firma") != firma:
        print(f"Aviso: {path.name} es de otra ejecución (otro SRT, modelo o tamaño de chunk); se ignora.")
        return {}
    return data.get("chunks", {})


def guardar_ckpt(path, firma, hechos):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps({"firma": firma, "chunks": hechos}, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Modo review
# ---------------------------------------------------------------------------

RESET  = "\033[0m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
GREEN  = "\033[92m"


def format_block(b, role="context"):
    dur = b["dur_s"]
    if role == "target":
        color = RED + BOLD
        marker = "▶ CANDIDATO"
    elif role == "context":
        color = DIM
        marker = "  contexto "
    else:
        color = RESET
        marker = "           "

    return (
        f"{color}{marker} [{b['num']:>4}] "
        f"({dur:5.1f}s)  {b['ts']}\n"
        f"           {b['text']}{RESET}"
    )


def review_candidates(blocks, candidates_idx, razones):
    """
    Muestra cada candidato con contexto ±2 bloques.
      [k] conservar, [d] eliminar, [dt] eliminar este y todos los restantes,
      [q] guardar y salir.
    Devuelve set de índices confirmados para eliminar.
    """
    to_delete = set()
    total = len(candidates_idx)

    print(f"\n{BOLD}{CYAN}=== MODO REVISIÓN: {total} candidatos ==={RESET}\n")

    for i, idx in enumerate(candidates_idx):
        b = blocks[idx]
        razon = razones.get(str(b["num"]), "sin explicación")

        # Contexto: ±2 bloques
        ctx_before = [blocks[j] for j in range(max(0, idx - 2), idx)]
        ctx_after  = [blocks[j] for j in range(idx + 1, min(len(blocks), idx + 3))]

        print(f"{BOLD}{'─'*70}{RESET}")
        print(f"{YELLOW}Candidato {i+1}/{total}{RESET}  —  {CYAN}Motivo: {razon}{RESET}\n")

        for cb in ctx_before:
            print(format_block(cb, "context"))
        print(format_block(b, "target"))
        for cb in ctx_after:
            print(format_block(cb, "context"))

        print()
        while True:
            resp = input(
                f"  {BOLD}[k]{RESET} conservar  "
                f"{BOLD}[d]{RESET} eliminar  "
                f"{BOLD}[dt]{RESET} eliminar todos los restantes  "
                f"{BOLD}[q]{RESET} guardar y salir  → "
            ).strip().lower()
            if resp in ("k", "d", "dt", "q"):
                break
            print("  Respuesta no válida. Usa k, d, dt o q.")

        if resp == "dt":
            restantes = candidates_idx[i:]
            to_delete.update(restantes)
            print(f"  {RED}✗ {len(restantes)} candidatos restantes marcados para eliminar{RESET}")
            break
        elif resp == "d":
            to_delete.add(idx)
            print(f"  {RED}✗ marcado para eliminar{RESET}")
        elif resp == "k":
            print(f"  {GREEN}✓ conservado{RESET}")
        elif resp == "q":
            print(f"\n{YELLOW}Salida anticipada. Los bloques ya revisados se aplican.{RESET}")
            break

        print()

    return to_delete


def input_prefill(prompt, prefill=""):
    """input() con el texto inicial ya escrito en la línea, para poder editarlo
    en vez de teclearlo desde cero."""
    readline.set_startup_hook(lambda: readline.insert_text(prefill))
    try:
        return input(prompt)
    finally:
        readline.set_startup_hook()


def es_recorte(original, propuesta):
    """True si la propuesta es un recorte del original (ignorando espacios)."""
    norm = lambda s: re.sub(r"\s+", "", s)
    return norm(propuesta) in norm(original)


def review_corrections(blocks, candidates_idx, propuestas):
    """
    Muestra cada corrección propuesta por el LLM (original vs propuesta).
    Siempre interactiva, independientemente de --action. Si la propuesta no es un
    recorte del original (reescribe el texto) se marca con ⚠.
      [a] aceptar la propuesta tal cual
      [at] aceptar esta y aplicar sin preguntar las restantes que NO lleven ⚠
      [e] editar manualmente (la propuesta aparece precargada para modificarla)
      [k] mantener el original, descartando la propuesta
      [q] guardar y salir
    Devuelve dict {idx: texto_final} solo para las aceptadas o editadas.
    """
    aplicadas = {}
    auto = False
    n_auto = 0
    total = len(candidates_idx)

    print(f"\n{BOLD}{CYAN}=== CORRECCIONES PROPUESTAS: {total} ==={RESET}\n")

    for i, idx in enumerate(candidates_idx):
        b = blocks[idx]
        propuesta = propuestas.get(str(b["num"]), "")
        if not propuesta:
            continue
        recorte = es_recorte(b["text"], propuesta)

        if auto and recorte:
            aplicadas[idx] = propuesta
            n_auto += 1
            continue

        print(f"{BOLD}{'─'*70}{RESET}")
        print(f"{YELLOW}Corrección {i+1}/{total}{RESET}  —  [{b['num']}] {b['ts']}\n")
        print(f"{DIM}  original:  {b['text']}{RESET}")
        print(f"{GREEN}  propuesta: {propuesta}{RESET}")
        if not recorte:
            print(f"{RED}  ⚠ reescribe el texto: la propuesta no es un recorte del original{RESET}")
        print()

        while True:
            resp = input(
                f"  {BOLD}[a]{RESET} aceptar  "
                f"{BOLD}[at]{RESET} aceptar esta y las restantes sin ⚠  "
                f"{BOLD}[e]{RESET} editar  "
                f"{BOLD}[k]{RESET} mantener original  "
                f"{BOLD}[q]{RESET} guardar y salir  → "
            ).strip().lower()
            if resp in ("a", "at", "e", "k", "q"):
                break
            print("  Respuesta no válida. Usa a, at, e, k o q.")

        if resp == "at":
            aplicadas[idx] = propuesta
            auto = True
            print(f"  {GREEN}✓ aplicada; las siguientes se aplican sin preguntar, salvo las marcadas con ⚠{RESET}")
        elif resp == "a":
            aplicadas[idx] = propuesta
            print(f"  {GREEN}✓ corrección aplicada{RESET}")
        elif resp == "e":
            editado = input_prefill("  edita y pulsa Enter → ", propuesta)
            aplicadas[idx] = editado
            print(f"  {GREEN}✓ corrección editada aplicada{RESET}")
        elif resp == "k":
            print(f"  {YELLOW}— se mantiene el original{RESET}")
        elif resp == "q":
            print(f"\n{YELLOW}Salida anticipada. Las correcciones ya revisadas se aplican.{RESET}")
            break

        print()

    if n_auto:
        print(f"{GREEN}✓ {n_auto} correcciones aplicadas automáticamente{RESET}")
    return aplicadas


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def process(args):
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: no se encuentra {args.input}", file=sys.stderr)
        sys.exit(1)

    model = MODELS[args.speed]
    output_path = args.output or input_path.with_stem(input_path.stem + "_limpio")

    print(f"Modelo:  {model}")
    print(f"Acción:  {args.action}")
    print(f"Entrada: {input_path}")
    print(f"Salida:  {output_path}")
    print()

    descartados = []
    blocks = parse_srt(input_path, descartados)
    print(f"Bloques cargados: {len(blocks)}")
    if descartados:
        print(f"  Aviso: {len(descartados)} bloques descartados al leer (sin texto o mal formados). Primeros:")
        for d in descartados[:3]:
            print("    " + d.replace("\n", " | ")[:100])

    # --- Fase LLM: identificar candidatos a eliminar y a corregir ---
    all_candidates = {}     # idx -> razon str  (bloques a eliminar)
    all_correcciones = {}   # idx -> texto propuesto (bloques a corregir, se quedan)
    num_to_idx = {b["num"]: i for i, b in enumerate(blocks)}

    ckpt_file = ckpt_path(output_path)
    firma = firma_ckpt(input_path, model, args, len(blocks))
    hechos = cargar_ckpt(ckpt_file, firma)   # {"<chunk_i>": {"eliminar": {...}, "corregir": {...}}}
    if hechos:
        print(f"Retomando desde {ckpt_file.name}: {len(hechos)} chunks ya analizados.")

    fallidos = []           # (primer_num, ultimo_num, motivo): chunks sin analizar
    seguidos = 0

    n_chunks = (len(blocks) + args.chunk - 1) // args.chunk
    for chunk_i in range(n_chunks):
        start = chunk_i * args.chunk
        end   = min(start + args.chunk, len(blocks))
        chunk = blocks[start:end]
        ctx   = blocks[max(0, start - args.context):start]

        print(f"  [{time.strftime('%H:%M:%S')}] Analizando chunk {chunk_i+1}/{n_chunks} "
              f"(bloques {blocks[start]['num']}–{blocks[end-1]['num']})...",
              end=" ", flush=True)

        key = str(chunk_i)
        if key in hechos:
            res = hechos[key]
            print("(checkpoint)", end=" ")
        else:
            result, motivo = analizar_chunk(model, ctx, chunk)
            if result is None:
                fallidos.append((chunk[0]["num"], chunk[-1]["num"], motivo))
                seguidos += 1
                print(f"NO ANALIZADO ({motivo})")
                if seguidos >= MAX_FALLOS_SEGUIDOS:
                    print(f"\nError: {seguidos} chunks seguidos sin analizar. ¿Ollama está en marcha? "
                          + (f"El progreso queda en {ckpt_file}; " if hechos else "") + "vuelve a ejecutar.",
                          file=sys.stderr)
                    sys.exit(1)
                continue
            seguidos = 0
            res = resolver_chunk(result, chunk)
            hechos[key] = res
            guardar_ckpt(ckpt_file, firma, hechos)

        for num_str, razon in res["eliminar"].items():
            idx = num_to_idx.get(int(num_str))
            if idx is not None:
                all_candidates[idx] = razon
        for num_str, texto in res["corregir"].items():
            idx = num_to_idx.get(int(num_str))
            if idx is not None:
                all_correcciones[idx] = texto

        print(f"{len(res['eliminar'])} candidatos, {len(res['corregir'])} correcciones")

    print(f"\nTotal candidatos a eliminar: {len(all_candidates)}")
    print(f"Total correcciones propuestas: {len(all_correcciones)}")
    if fallidos:
        print(f"\n⚠ {len(fallidos)} chunks NO analizados (sus bloques se conservan sin revisar):")
        for a, z, m in fallidos:
            print(f"   bloques {a}–{z}: {m}")

    if not all_candidates and not all_correcciones:
        print("Nada que limpiar ni corregir. Copiando SRT sin cambios.")
        write_srt(blocks, output_path)
        print(f"Guardado: {output_path}")
        if not fallidos:
            ckpt_file.unlink(missing_ok=True)
        return

    # --- Correcciones: SIEMPRE interactivas, sin importar --action ---
    aplicadas = {}
    if all_correcciones:
        correcciones_idx = sorted(all_correcciones.keys())
        propuestas_str = {str(blocks[idx]["num"]): texto for idx, texto in all_correcciones.items()}
        aplicadas = review_corrections(blocks, correcciones_idx, propuestas_str)
        for idx, texto in aplicadas.items():
            blocks[idx]["text"] = texto

    # --- Eliminaciones: respetan --action como hasta ahora ---
    to_delete = set()
    if all_candidates:
        candidates_idx = sorted(all_candidates.keys())

        if args.action == "delete":
            to_delete = set(candidates_idx)
            print(f"Eliminando {len(to_delete)} bloques...")

        elif args.action == "review":
            razones_str = {str(blocks[idx]["num"]): r for idx, r in all_candidates.items()}
            to_delete = review_candidates(blocks, candidates_idx, razones_str)
            print(f"\nBloques eliminados: {len(to_delete)}")

    kept = [b for i, b in enumerate(blocks) if i not in to_delete]
    write_srt(kept, output_path)
    print(f"Guardado: {output_path}  ({len(kept)} bloques, -{len(to_delete)} eliminados, "
          f"{len(aplicadas)} corregidos)")
    if fallidos:
        print(f"Quedan {len(fallidos)} chunks sin analizar: vuelve a ejecutar para reintentarlos "
              f"(checkpoint: {ckpt_file}).")
    else:
        ckpt_file.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Limpieza semántica de SRT japonés via LLM"
    )
    parser.add_argument("input",
        help="Fichero SRT de entrada")
    parser.add_argument("--output", "-o",
        help="Fichero SRT de salida (default: input_limpio.srt)")
    parser.add_argument("--speed", choices=["slow", "fast"], default="slow",
        help="slow=gemma4:31b (default), fast=gemma4:26b")
    parser.add_argument("--action", choices=["delete", "review"], default="review",
        help="delete=eliminar directamente, review=confirmar uno a uno")
    parser.add_argument("--chunk", type=int, default=CHUNK_SIZE,
        help=f"Bloques por llamada LLM (default: {CHUNK_SIZE})")
    parser.add_argument("--context", type=int, default=CONTEXT_SIZE,
        help=f"Bloques de contexto previo (default: {CONTEXT_SIZE})")

    args = parser.parse_args()
    process(args)


if __name__ == "__main__":
    main()
