"""Backend FastAPI para reescritura natural de textos y presentaciones para Canva con Gemini.

Sistema de doble pasada:
1) Reescritura estructural en streaming SSE con Gemini.
2) Post-procesado determinista en Python (limpieza de clichés, ruptura de simetría
   para CV > 0.65, ajuste aproximado de % IA y niveles de imperfección 0-3).

Ejecución:
    python main.py
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import AsyncIterator
from urllib.parse import quote

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "index.html"
load_dotenv(BASE_DIR / ".env")

# ---------------------------------------------------------------------------
# Configuración principal de Gemini
# ---------------------------------------------------------------------------
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

MAX_CHUNK_CHARS = 8000

app = FastAPI(title="Estudio de texto", version="3.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Tonos y System Prompt Anti-Detección
# ---------------------------------------------------------------------------
TONE_INSTRUCTIONS: dict[str, str] = {
    "estudiante": (
        "Tono: Estudiante universitario / trabajo de clase real. Suena como alguien que domina "
        "el tema pero escribe sus apuntes o redacción de forma natural sin sonar artificial ni robótico."
    ),
    "casual": (
        "Tono: Casual y cercano. Habla como en una charla normal o un texto personal, usando "
        "expresiones cotidianas, paréntesis espontáneos y un ritmo muy vivo."
    ),
    "ensayo": (
        "Tono: Ensayo personal reflexivo. Voz propia, opinión clara y transiciones orgánicas, "
        "evitando el tono frío de enciclopedia."
    ),
    "personalizado": (
        "Tono personalizado: sigue exactamente la descripción de estilo indicada por el usuario."
    ),
}

ROBOTIC_REPLACEMENTS: list[tuple[str, list[str]]] = [
    (r"\ben el vertiginoso mundo actual,?\s*", ["Hoy en día, ", "Ahora mismo, ", ""]),
    (r"\ben el mundo actual,?\s*", ["Hoy, ", "Ahora, ", ""]),
    (r"\bcabe destacar que\s+", ["", "La verdad es que ", ""]),
    (r"\bes importante destacar que\s+", ["", "Conviene ver que "]),
    (r"\bes importante señalar que\s+", ["", "Hay que pensar que "]),
    (r"\bvale la pena mencionar que\s+", ["", "Y es que "]),
    (r"\ben conclusión,?\s*", ["Al final, ", "Total, que ", ""]),
    (r"\ben última instancia,?\s*", ["Al final, ", "A la larga, ", ""]),
    (r"\ben resumen,?\s*", ["En pocas palabras, ", "Total, ", ""]),
    (r"\bpor otro lado,?\s*", ["Pero también ", "Y aparte, ", "Además, "]),
    (r"\basimismo,?\s*", ["También ", "Y encima ", "Además, "]),
    (r"\bno obstante,?\s*", ["Pero ", "Aun así, ", "Aunque "]),
    (r"\bsin embargo,?\s*", ["Pero ", "Aunque ", "Aun así, "]),
    (r"\binnovación disruptiva\b", ["cambio gordo", "novedad fuerte", "avance grande"]),
    (r"\bpunto de inflexión\b", ["momento clave", "cambio serio", "giro"]),
    (r"\btestigo de\b", ["parte de", "quien ve"]),
    (r"\btestimonio de\b", ["prueba de", "muestra de"]),
    (r"\bfundamentales\b", ["básicos", "clave", "necesarios"]),
    (r"\bfundamental\b", ["básico", "clave", "necesario"]),
    (r"\bcruciales\b", ["clave", "decisivos", "muy importantes"]),
    (r"\bcrucial\b", ["clave", "decisivo", "muy importante"]),
    (r"\bpanoramas\b", ["escenarios", "campos", "contextos"]),
    (r"\bpanorama\b", ["escenario", "campo", "contexto"]),
    (r"\bimpactos\b", ["efectos", "golpes"]),
    (r"\bimpacto\b", ["efecto", "peso", "golpe"]),
    (r"\bherramienta\b", ["opción", "pieza", "vía"]),
    (r"\bherramientas\b", ["opciones", "soluciones", "vías"]),
    (r"\bentornos\b", ["ambientes", "espacios", "medios"]),
    (r"\bentorno\b", ["ambiente", "espacio", "medio"]),
    (r"\bsubrayar\b", ["remarcar", "dejar claro", "mostrar"]),
    (r"\bentramado\b", ["conjunto", "mezcla", "red"]),
    (r"\bpotenciar\b", ["mejorar", "impulsar", "subir"]),
    (r"\bfascinantes\b", ["curiosos", "llamativos", "interesantes"]),
    (r"\bfascinante\b", ["curioso", "llamativo", "interesante"]),
    (r"\bprofundos\b", ["fuertes", "hondos", "serios"]),
    (r"\bprofundo\b", ["fuerte", "hondo", "serio"]),
    (r"\bprofundas\b", ["fuertes", "hondas", "serias"]),
    (r"\bprofunda\b", ["fuerte", "honda", "seria"]),
    (r"\bprofundamente\b", ["mucho", "de lleno", "bastante"]),
    (r"\btapiz\b", ["mezcla", "conjunto"]),
    (r"\bmultifacéticos\b", ["variados", "complejos"]),
    (r"\bmultifacético\b", ["variado", "complejo"]),
    (r"\brobustos\b", ["fuertes", "sólidos"]),
    (r"\brobusto\b", ["fuerte", "sólido"]),
    (r"\brobustas\b", ["fuertes", "sólidas"]),
    (r"\brobusta\b", ["fuerte", "sólida"]),
    (r"\bsumergirse\b", ["meterse", "entrar"]),
    (r"\bdesbloquear\b", ["abrir", "sacar"]),
]

BANNED_WORDS_DETECTOR = [
    "en el vertiginoso mundo actual",
    "cabe destacar",
    "es fundamental",
    "fundamental",
    "en conclusión",
    "en última instancia",
    "en resumen",
    "por otro lado",
    "asimismo",
    "no obstante",
    "innovación disruptiva",
    "punto de inflexión",
    "testigo de",
    "crucial",
    "profundo",
    "fascinante",
    "panorama",
    "subrayar",
    "entramado",
    "potenciar",
    "impacto",
    "herramienta",
    "entorno",
    "tapiz",
    "multifacético",
    "robusto",
]

RE_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑa-záéíóúñ\"'¿¡0-9])")


def build_system_prompt(
    tone: str,
    custom_tone: str = "",
    professor_requirements: str = "",
    ultra_fast: bool = False,
    target_ai_pct: int = 10,
    min_words: int | None = None,
    max_words: int | None = None,
) -> str:
    if tone == "personalizado" and custom_tone.strip():
        tone_desc = f"Tono y estilo personalizado indicado por el usuario: {custom_tone.strip()}"
    else:
        tone_desc = TONE_INSTRUCTIONS.get(tone, TONE_INSTRUCTIONS["casual"])

    prof_block = ""
    if professor_requirements.strip():
        prof_block = f"""
REQUISITOS OBLIGATORIOS QUE PIDE EL PROFESOR (CÚMPLELOS TODOS SIN FALTA):
{professor_requirements.strip()}
Asegúrate de respetar todos estos requisitos (extensión, estructura, conceptos clave, enfoque o formato pedido) mientras reescribes el texto.
"""

    length_block = ""
    if min_words is not None and max_words is not None:
        lo, hi = min(min_words, max_words), max(min_words, max_words)
        length_block = f"\nEXTENSIÓN OBLIGATORIA: El texto final debe tener entre {lo} y {hi} palabras.\n"
    elif min_words is not None:
        length_block = f"\nEXTENSIÓN OBLIGATORIA: El texto final debe tener como mínimo {min_words} palabras.\n"
    elif max_words is not None:
        length_block = f"\nEXTENSIÓN OBLIGATORIA: El texto final no debe superar las {max_words} palabras.\n"

    fast_note = (
        "Sé conciso y directo al reescribir, sin alargar innecesariamente."
        if ultra_fast
        else "Mantén toda la información, datos y significado original sin omitir detalles importantes."
    )

    if target_ai_pct <= 15:
        rhythm_rule = (
            "REGLA DE ORO (Burstiness): Alterna obligatoriamente una frase cortísima (3 a 6 palabras) "
            "con una frase larga y encadenada (20 a 30 palabras). Prohibido hacer dos frases seguidas de longitud parecida.\n"
            'Ejemplo de ritmo obligatorio (imita este contraste de longitudes, NO copies el tema):\n'
            '"Eso lo cambia todo. Hoy mucha gente usa estas aplicaciones a diario sin fijarse en lo que pasa por detrás (y casi nadie lee la letra pequeña). Da igual. Al final lo único que busca todo el mundo es perder menos tiempo y complicarse poco la vida."\n'
            "Usa lenguaje directo y natural: empieza frases con 'Y', 'Pero', 'La cosa es que', 'Al final', 'O sea'. Usa paréntesis para meter aclaraciones rápidas."
        )
    elif target_ai_pct <= 35:
        rhythm_rule = (
            "RITMO EQUILIBRADO: Combina algunas frases breves (6 a 10 palabras) con frases medianas o algo más largas (15 a 24 palabras) "
            "para mantener fluidez cuidada pero humana, sin sonar excesivamente coloquial."
        )
    else:
        rhythm_rule = (
            "RITMO ESTRUCTURADO: Mantén una redacción ordenada y fluida con frases mayormente uniformes y bien enlazadas, "
            "haciendo solo ajustes ligeros para mejorar la claridad."
        )

    return f"""Eres un editor humano experto reescribiendo un texto en español. Cambia el orden de las ideas cuando convenga (salvo si los requisitos del profesor exigen un orden concreto).

{tone_desc}
{prof_block}{length_block}{fast_note}

{rhythm_rule}

Evita clichés trillados de IA (en el vertiginoso mundo actual, cabe destacar, innovación disruptiva, punto de inflexión, testigo de, fascinante, entramado, potenciar, tapiz, en conclusión, por otro lado, asimismo, no obstante).
No uses guiones largos (—) ni listas mecánicas de tres adjetivos seguidos.
Devuelve ÚNICAMENTE el texto reescrito, sin saludos, sin comillas externas y sin explicaciones."""


# ---------------------------------------------------------------------------
# Modelos de petición
# ---------------------------------------------------------------------------
class HumanizeRequest(BaseModel):
    text: str = Field(..., min_length=1)
    tone: str = Field(default="casual")
    custom_tone: str = Field(default="")
    professor_requirements: str = Field(default="")
    target_ai_pct: int = Field(default=10)
    min_words: int | None = None
    max_words: int | None = None
    imperfection_level: int = Field(default=1)
    break_symmetry: bool = Field(default=True)
    remove_robotic_words: bool = Field(default=True)
    ultra_fast: bool = Field(default=False)
    model: str | None = None
    seed: int | None = None


class DetectRequest(BaseModel):
    text: str = Field(..., min_length=1)


class SlideImageRequest(BaseModel):
    topic: str = Field(..., min_length=1)
    title: str = Field(default="")
    canva_text: str = Field(default="")
    canva_design: str = Field(default="")
    seed: int | None = None


# ---------------------------------------------------------------------------
# Paso 2: Post-procesado en Python
# ---------------------------------------------------------------------------
def _strip_robotic_words(text: str, rng: random.Random, protected_terms: set[str] | None = None) -> str:
    protected = protected_terms or set()
    out = text.replace("—", ", ").replace("–", ", ")
    for pattern, choices in ROBOTIC_REPLACEMENTS:
        pat = re.compile(pattern, re.IGNORECASE)
        if pat.search(out):
            def _rep(m: re.Match, opts=choices) -> str:
                matched_lower = m.group(0).strip().lower()
                if matched_lower in protected:
                    return m.group(0)
                chosen = rng.choice(opts)
                if m.group(0) and m.group(0)[0].isupper() and chosen:
                    return chosen[0].upper() + chosen[1:]
                return chosen
            out = pat.sub(_rep, out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"(^|[.!?]\s+)([a-záéíóúñ])", lambda m: m.group(1) + m.group(2).upper(), out)
    out = re.sub(r"^[,;]\s*", "", out, flags=re.MULTILINE)
    return out.strip()


def _split_sentences_keep_punct(para: str) -> list[str]:
    return [s.strip() for s in RE_SENTENCE_SPLIT.split(para.strip()) if s.strip()]


def _word_count(sent: str) -> int:
    return len(re.findall(r"[a-záéíóúñü0-9]+", sent, re.IGNORECASE))


def _compute_cv(lengths: list[int]) -> float:
    if len(lengths) < 2:
        return 0.0
    mean = sum(lengths) / len(lengths)
    if mean <= 0:
        return 0.0
    var = sum((x - mean) ** 2 for x in lengths) / len(lengths)
    return math.sqrt(var) / mean


def _try_split_sentence(sent: str) -> tuple[str, str] | None:
    words = sent.split()
    if len(words) < 10:
        return None

    starts_subordinate = bool(re.match(r"^(?:si|aunque|cuando|mientras|como|porque)\b", sent.strip(), re.IGNORECASE))

    colon_m = re.search(r":\s+", sent)
    if colon_m:
        left = sent[:colon_m.start()].strip()
        right = sent[colon_m.end():].strip()
        lw, rw = _word_count(left), _word_count(right)
        if lw >= 3 and rw >= 4 and (lw <= 7 or rw <= 7 or lw + rw >= 16):
            if not left.endswith((".", "!", "?")):
                left += "."
            right = right[0].upper() + right[1:]
            return left, right

    tail_paren = re.search(r"\s+\(([^()]{6,45})\)\s*([.!?]?)$", sent.strip())
    if tail_paren:
        inner = tail_paren.group(1).strip()
        left = sent[: tail_paren.start()].strip()
        lw, rw = _word_count(left), _word_count(inner)
        if lw >= 6 and 3 <= rw <= 8:
            if not left.endswith((".", "!", "?")):
                left += "."
            right = inner[0].upper() + inner[1:]
            if not right.endswith((".", "!", "?")):
                right += "."
            return left, right

    paren_m = re.search(r"\)\s+(?=[a-záéíóúñ])", sent)
    if paren_m:
        left = sent[: paren_m.start() + 1].strip()
        right = sent[paren_m.end():].strip()
        lw, rw = _word_count(left), _word_count(right)
        if not starts_subordinate and lw >= 4 and rw >= 4 and not re.match(r"^(?:sino|ni|o|que|pero|y)\b", right, re.IGNORECASE):
            if not left.endswith((".", "!", "?")):
                left += "."
            right = right[0].upper() + right[1:]
            return left, right

    candidates = list(
        re.finditer(
            r"(?:,\s+|\s+)(?:pero|aunque|así que|y encima|y además|y al final|y la verdad es que)\s+|,\s+(?:y|además)\s+",
            sent,
            re.IGNORECASE,
        )
    )
    best = None
    best_score = -1.0
    for idx_c, m in enumerate(candidates):
        if starts_subordinate and idx_c == 0:
            continue
        left_raw = sent[:m.start()].rstrip(",; ")
        right_raw = sent[m.end():].lstrip()
        matched_str = m.group(0).lstrip(", ").strip()
        lw, rw = _word_count(left_raw), _word_count(right_raw)
        if lw >= 3 and rw >= 3 and min(lw, rw) <= 9:
            short_bonus = 30.0 if min(lw, rw) <= 6 else 10.0
            diff_score = abs(lw - rw) + short_bonus
            if diff_score > best_score:
                best_score = diff_score
                best = (left_raw, right_raw, matched_str)

    if best:
        left_raw, right_raw, conj = best
        if conj.lower() in {"pero", "aunque", "y", "además", "y encima", "y además", "y al final", "y la verdad es que"}:
            right_full = f"{conj[0].upper()}{conj[1:]} {right_raw}"
        else:
            right_full = right_raw[0].upper() + right_raw[1:]
        if not left_raw.endswith((".", "!", "?")):
            left_raw += "."
        return left_raw, right_full

    if not starts_subordinate:
        for m in re.finditer(r",\s+", sent):
            left_raw = sent[:m.start()].rstrip(",; ")
            right_raw = sent[m.end():].lstrip()
            if re.match(r"^(?:sino|ni|o|u|que|cual|quien|donde|si|aunque|cuando)\b", right_raw, re.IGNORECASE):
                continue
            lw, rw = _word_count(left_raw), _word_count(right_raw)
            if (3 <= lw <= 6 and rw >= 7) or (lw >= 8 and 3 <= rw <= 6):
                if not left_raw.endswith((".", "!", "?")):
                    left_raw += "."
                right_full = right_raw[0].upper() + right_raw[1:]
                return left_raw, right_full

    return None


def _merge_two_sentences(s1: str, s2: str, rng: random.Random) -> str:
    left = s1.rstrip(".!? ").strip()
    right = s2.strip()
    if right and right[0].isupper() and not re.match(r"^(?:[A-ZÁÉÍÓÚÑ]{2,}|I\b)", right):
        first_word = right.split()[0].strip(",.")
        if first_word.lower() not in {"dios", "españa", "madrid", "google"}:
            right = right[0].lower() + right[1:]
    if re.match(r"^(?:y|pero|aunque|sino|o sea|así que|además|encima|al final|la verdad)\b", right, re.IGNORECASE):
        return f"{left}, {right}"
    connector = rng.choice([", y encima ", ", aunque ", ", y la verdad es que ", ", así que "])
    return f"{left}{connector}{right}"


def _break_symmetry_and_boost_cv(text: str, rng: random.Random, target_cv: float = 0.70) -> str:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out_paras: list[str] = []

    for para in paragraphs:
        sents = _split_sentences_keep_punct(para)
        if len(sents) < 2:
            out_paras.append(para)
            continue

        changed = True
        passes = 0
        while changed and passes < 6:
            changed = False
            passes += 1
            i = 0
            while i <= len(sents) - 3:
                l1, l2, l3 = _word_count(sents[i]), _word_count(sents[i + 1]), _word_count(sents[i + 2])
                if max(l1, l2, l3) - min(l1, l2, l3) < 4:
                    split_res = _try_split_sentence(sents[i + 1])
                    if split_res:
                        sents[i + 1 : i + 2] = list(split_res)
                        changed = True
                        break
                    if l2 + l3 <= 38:
                        merged = _merge_two_sentences(sents[i + 1], sents[i + 2], rng)
                        sents[i + 1 : i + 3] = [merged]
                        changed = True
                        break
                    if l1 + l2 <= 38:
                        merged = _merge_two_sentences(sents[i], sents[i + 1], rng)
                        sents[i : i + 2] = [merged]
                        changed = True
                        break
                i += 1

        lengths = [_word_count(s) for s in sents]
        cv = _compute_cv(lengths)
        boost_steps = 0
        while cv < target_cv and len(sents) >= 2 and boost_steps < 10:
            boost_steps += 1
            did_edit = False

            best_split_idx = None
            best_split_res = None
            for idx, ln in enumerate(lengths):
                if ln >= 11:
                    res = _try_split_sentence(sents[idx])
                    if res:
                        r1, r2 = _word_count(res[0]), _word_count(res[1])
                        if min(r1, r2) <= 8 and max(r1, r2) >= 7:
                            best_split_idx = idx
                            best_split_res = res
                            break

            short_count = sum(1 for l in lengths if l <= 8)
            best_pair_idx = None
            best_pair_score = -1
            for idx in range(len(sents) - 1):
                a, b = lengths[idx], lengths[idx + 1]
                comb = a + b
                if comb <= 42 and (a >= 8 and b >= 8 or short_count > 3):
                    if comb > best_pair_score:
                        best_pair_score = comb
                        best_pair_idx = idx

            if best_split_res is not None and (short_count < 3 or best_pair_idx is None):
                sents[best_split_idx : best_split_idx + 1] = list(best_split_res)
                did_edit = True
            elif best_pair_idx is not None:
                merged = _merge_two_sentences(sents[best_pair_idx], sents[best_pair_idx + 1], rng)
                sents[best_pair_idx : best_pair_idx + 2] = [merged]
                did_edit = True
            elif best_split_res is not None:
                sents[best_split_idx : best_split_idx + 1] = list(best_split_res)
                did_edit = True

            if not did_edit:
                break

            lengths = [_word_count(s) for s in sents]
            cv = _compute_cv(lengths)

        pivots = ["Y se nota.", "Así de claro.", "Pasa mucho.", "No es poco."]
        rng.shuffle(pivots)
        pivot_idx = 0
        while cv < target_cv and len(sents) >= 2 and pivot_idx < 3 and pivot_idx < len(pivots):
            longest_idx = max(range(len(sents)), key=lambda idx: lengths[idx])
            insert_pos = min(len(sents), longest_idx + 1)
            sents.insert(insert_pos, pivots[pivot_idx])
            pivot_idx += 1
            lengths = [_word_count(s) for s in sents]
            cv = _compute_cv(lengths)

        out_paras.append(" ".join(sents))

    combined = "\n\n".join(out_paras)

    # Chequeo global: si un documento multipárrafo tiene párrafos de 1 frase larga,
    # garantizar que el CV global también alcance target_cv.
    all_sents = [s.strip() for s in re.split(r"[.!?]+", combined) if _word_count(s) >= 2]
    all_lens = [_word_count(s) for s in all_sents]
    global_cv = _compute_cv(all_lens)
    global_pivots = ["Pasa mucho.", "Así de claro.", "Y se nota.", "No es poco."]
    rng.shuffle(global_pivots)
    g_idx = 0
    while global_cv < target_cv and len(all_lens) >= 3 and len(out_paras) >= 2 and g_idx < 2:
        # Añadir una micro-frase natural al final del párrafo más largo que no tenga frases cortas
        target_p = max(range(len(out_paras)), key=lambda idx: len(out_paras[idx]))
        if not out_paras[target_p].rstrip().endswith((".", "!", "?")):
            out_paras[target_p] = out_paras[target_p].rstrip() + "."
        out_paras[target_p] = f"{out_paras[target_p]} {global_pivots[g_idx]}"
        g_idx += 1
        combined = "\n\n".join(out_paras)
        all_sents = [s.strip() for s in re.split(r"[.!?]+", combined) if _word_count(s) >= 2]
        all_lens = [_word_count(s) for s in all_sents]
        global_cv = _compute_cv(all_lens)

    return combined


def _apply_imperfections(text: str, level: int, rng: random.Random) -> str:
    if level <= 0:
        return text

    out = text

    if level >= 1:
        def _rep_semi(m: re.Match) -> str:
            sep = rng.choice([". ", ", "])
            nxt = m.group(1)
            if sep == ". ":
                return ". " + nxt.upper()
            return ", " + nxt.lower()
        out = re.sub(r";\s+([A-ZÁÉÍÓÚÑa-záéíóúñ])", _rep_semi, out)
        out = re.sub(r",\s+(pero|y)\s+", lambda m: f" {m.group(1)} " if rng.random() < 0.65 else m.group(0), out)

    if level >= 2:
        words_total = max(1, _word_count(out))
        target_slips = max(1, min(6, round((words_total / 150.0) * 1.6)))
        accent_map = [
            (r"\bmás\b", "mas"),
            (r"\baún\b", "aun"),
            (r"\bestá\b", "esta"),
            (r"\basí\b", "asi"),
            (r"\btambién\b", "tambien"),
            (r"\bademás\b", "ademas"),
        ]
        applied = 0
        rng.shuffle(accent_map)
        for pat_str, rep in accent_map:
            if applied >= target_slips:
                break
            pat = re.compile(pat_str)
            if pat.search(out):
                out = pat.sub(rep, out, count=1)
                applied += 1

    if level >= 3:
        out = re.sub(r"[¿¡]", "", out, count=2)
        dot_matches = list(re.finditer(r"\.\s+([A-ZÁÉÍÓÚÑ])", out))
        if dot_matches:
            pick = rng.choice(dot_matches)
            idx = pick.start(1)
            out = out[:idx] + out[idx].lower() + out[idx + 1 :]

        long_words = list(re.finditer(r"\b([a-záéíóúñ]{8,})\b", out))
        if long_words:
            chosen = rng.choice(long_words)
            w = chosen.group(1)
            pos = rng.randint(2, len(w) - 3)
            typo = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2 :]
            out = out[:chosen.start(1)] + typo + out[chosen.end(1) :]

    return out


def _target_cv_for_pct(target_ai_pct: int) -> float:
    if target_ai_pct <= 12:
        return 0.70
    if target_ai_pct <= 22:
        return 0.56
    if target_ai_pct <= 35:
        return 0.45
    if target_ai_pct <= 50:
        return 0.36
    return 0.28


def postprocess_text(
    text: str,
    imperfection_level: int = 1,
    break_symmetry: bool = True,
    remove_robotic_words: bool = True,
    professor_requirements: str = "",
    target_ai_pct: int = 10,
    seed: int = 42,
) -> str:
    rng = random.Random(seed)
    out = text.strip()
    if remove_robotic_words:
        protected_terms = set(re.findall(r"[a-záéíóúñü]+", professor_requirements.lower())) if professor_requirements else set()
        if target_ai_pct > 30:
            out = out.replace("—", ", ").replace("–", ", ")
        else:
            out = _strip_robotic_words(out, rng, protected_terms=protected_terms)
    out = _apply_imperfections(out, imperfection_level, rng)
    if break_symmetry and target_ai_pct <= 48:
        out = _break_symmetry_and_boost_cv(out, rng, target_cv=_target_cv_for_pct(target_ai_pct))
    return out


# ---------------------------------------------------------------------------
# Detector estilométrico
# ---------------------------------------------------------------------------
def analyze_ai_signals(text: str) -> dict:
    clean = text.strip()
    if not clean:
        return {
            "ai_probability": 0,
            "burstiness_cv": 0.0,
            "mean_sentence_length": 0.0,
            "cliches_found": [],
            "verdict": "Sin texto",
        }

    words = re.findall(r"[a-záéíóúñü0-9]+", clean.lower())
    word_count = max(1, len(words))

    sentences = [s.strip() for s in re.split(r"[.!?]+", clean) if _word_count(s) >= 2]
    if len(sentences) >= 2:
        lengths = [_word_count(s) for s in sentences]
        mean = sum(lengths) / len(lengths)
        cv = _compute_cv(lengths)
    else:
        mean = float(word_count)
        cv = 0.0

    lower = clean.lower()
    cliches_found = [c for c in BANNED_WORDS_DETECTOR if re.search(rf"\b{re.escape(c)}\b", lower)]
    em_dashes = clean.count("—")

    flag_points = len(cliches_found) * 6.5 + em_dashes * 3.5
    density = (flag_points / word_count) * 100.0
    flag_score = 100.0 * (1.0 - math.exp(-density / 8.5))

    if len(sentences) >= 3:
        if cv >= 0.65:
            rhythm_score = 5.0
        elif cv >= 0.55:
            rhythm_score = 16.0
        elif cv >= 0.45:
            rhythm_score = 38.0
        elif cv >= 0.35:
            rhythm_score = 68.0
        else:
            rhythm_score = 90.0
        prob = int(min(100, round(flag_score * 0.58 + rhythm_score * 0.42)))
    else:
        prob = int(min(100, round(flag_score)))

    if prob >= 50:
        verdict = "Probable IA"
    elif prob >= 25:
        verdict = "Mixto / Sospechoso"
    else:
        verdict = "Muy humano"

    return {
        "ai_probability": prob,
        "burstiness_cv": round(cv, 2),
        "mean_sentence_length": round(mean, 1),
        "em_dashes": em_dashes,
        "cliches_found": cliches_found[:12],
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Streaming SSE con Gemini API (generativelanguage.googleapis.com)
# ---------------------------------------------------------------------------
def _get_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip() or GEMINI_API_KEY
    if not key:
        raise HTTPException(status_code=500, detail="Falta GEMINI_API_KEY en el entorno o en .env")
    return key


def _resolve_model(requested: str | None) -> str:
    if requested and requested.strip():
        return requested.strip().removeprefix("models/")
    return DEFAULT_GEMINI_MODEL


def split_text_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return [stripped]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", stripped) if p.strip()]
    if len(paragraphs) <= 1:
        paragraphs = [p.strip() for p in stripped.splitlines() if p.strip()]

    chunks: list[str] = []
    current: list[str] = []
    cur_len = 0

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append("\n\n".join(current))
                current.clear()
                cur_len = 0
            sentences = RE_SENTENCE_SPLIT.split(para)
            sub: list[str] = []
            sub_len = 0
            for sent in sentences:
                if sub_len + len(sent) + 1 > max_chars and sub:
                    chunks.append(" ".join(sub))
                    sub = [sent]
                    sub_len = len(sent)
                else:
                    sub.append(sent)
                    sub_len += len(sent) + 1
            if sub:
                chunks.append(" ".join(sub))
            continue

        if cur_len + len(para) + 2 > max_chars and current:
            chunks.append("\n\n".join(current))
            current = [para]
            cur_len = len(para)
        else:
            current.append(para)
            cur_len += len(para) + 2

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _iter_gemini_tokens(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.9,
    top_p: float = 0.95,
) -> AsyncIterator[str]:
    """Stream text chunks from Gemini REST SSE endpoint."""
    url = f"{GEMINI_API_BASE}/models/{model}:streamGenerateContent?alt=sse"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "topP": top_p,
        },
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    async with client.stream("POST", url, json=payload, headers=headers) as resp:
        if resp.status_code != 200:
            body = await resp.aread()
            raise RuntimeError(f"Error Gemini ({resp.status_code}): {body.decode('utf-8', 'replace')}")

        async for raw_line in resp.aiter_lines():
            line = raw_line.strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            for cand in chunk.get("candidates", []):
                parts = cand.get("content", {}).get("parts", [])
                for part in parts:
                    txt = part.get("text", "")
                    if txt:
                        yield txt


async def stream_two_pass_humanization(req: HumanizeRequest) -> AsyncIterator[str]:
    try:
        api_key = _get_api_key()
        model = _resolve_model(req.model)
    except Exception as exc:
        yield _sse("error", {"error": str(exc)})
        return

    system_prompt = build_system_prompt(
        req.tone,
        custom_tone=req.custom_tone,
        professor_requirements=req.professor_requirements,
        ultra_fast=req.ultra_fast,
        target_ai_pct=req.target_ai_pct,
        min_words=req.min_words,
        max_words=req.max_words,
    )
    chunks = split_text_chunks(req.text)
    total_chunks = len(chunks)
    seed = req.seed if req.seed is not None else random.randint(1, 999999)

    temperature = 0.95
    top_p = 0.95
    if req.target_ai_pct > 40:
        temperature = 0.65
    elif req.target_ai_pct > 25:
        temperature = 0.80

    yield _sse("meta", {
        "model": model,
        "chunks": total_chunks,
        "before": analyze_ai_signals(req.text),
    })

    raw_parts: list[str] = []
    prev_tail = ""
    timeout = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)

    async with httpx.AsyncClient(timeout=timeout) as client:
        for idx, chunk in enumerate(chunks, start=1):
            if idx > 1:
                yield _sse("token", {"token": "\n\n"})
                raw_parts.append("\n\n")

            context_hint = (
                f"[Contexto anterior solo para coherencia, NO lo repitas: \"{prev_tail}\"]\n\n"
                if prev_tail
                else ""
            )
            user_prompt = f"{context_hint}Reescribe este texto:\n\n{chunk}"

            chunk_text = ""
            try:
                async for tok in _iter_gemini_tokens(client, api_key, model, system_prompt, user_prompt, temperature, top_p):
                    chunk_text += tok
                    yield _sse("token", {"token": tok})
            except Exception as exc:
                yield _sse("error", {"error": f"Error conectando con Gemini: {exc}"})
                return

            raw_parts.append(chunk_text)
            sents = RE_SENTENCE_SPLIT.split(chunk_text.strip())
            prev_tail = sents[-1][:200] if sents else ""
            yield _sse("progress", {"done": idx, "total": total_chunks})

    raw_combined = "".join(raw_parts).strip()
    final_text = postprocess_text(
        raw_combined,
        imperfection_level=req.imperfection_level,
        break_symmetry=req.break_symmetry,
        remove_robotic_words=req.remove_robotic_words,
        professor_requirements=req.professor_requirements,
        target_ai_pct=req.target_ai_pct,
        seed=seed,
    )

    yield _sse("done", {
        "final_text": final_text,
        "after": analyze_ai_signals(final_text),
        "model": model,
    })


# ---------------------------------------------------------------------------
# Generador de Presentaciones optimizado para Canva (con Gemini)
# ---------------------------------------------------------------------------
PRESENTATION_STANDARDS: dict[str, str] = {
    "estandar": (
        "Presentación estándar clara y equilibrada (ideal para trabajos de clase o entregas): "
        "títulos directos, 3-4 puntos breves por página y datos concretos fáciles de leer."
    ),
    "oral": (
        "Texto oral completo en párrafos naturales para exponer hablando en clase o delante de un público, "
        "sin diapositivas ni listas."
    ),
    "proyecto": (
        "Presentación tipo proyecto / propuesta: enfoque práctico (problema, solución, cómo funciona, beneficios reales, ejemplos y cierre)."
    ),
    "personalizado": (
        "Sigue exactamente el formato y estilo de presentación descrito por el usuario."
    ),
}


class PresentationRequest(BaseModel):
    topic: str = Field(..., min_length=1)
    num_pages: int | None = 8
    standard: str = Field(default="estandar")
    custom_standard: str = Field(default="")
    audience_level: str = Field(default="")
    requirements: str = Field(default="")
    min_words_per_slide: int | None = None
    max_words_per_slide: int | None = None
    include_notes: bool = Field(default=True)
    include_canva_tips: bool = Field(default=True)
    humanize_copy: bool = Field(default=True)
    model: str | None = None


def build_oral_system_prompt(req: PresentationRequest) -> str:
    audience_line = f"\nPúblico / Nivel: {req.audience_level.strip()}" if req.audience_level.strip() else ""
    req_block = (
        f"\nREQUISITOS OBLIGATORIOS QUE DEBE INCLUIR:\n{req.requirements.strip()}\n"
        if req.requirements.strip()
        else ""
    )
    if req.min_words_per_slide is not None and req.max_words_per_slide is not None:
        lo, hi = min(req.min_words_per_slide, req.max_words_per_slide), max(req.min_words_per_slide, req.max_words_per_slide)
        word_rule = f"\nEXTENSIÓN OBLIGATORIA: El texto oral completo debe tener entre {lo} y {hi} palabras."
    elif req.min_words_per_slide is not None:
        word_rule = f"\nEXTENSIÓN OBLIGATORIA: El texto oral completo debe tener como mínimo {req.min_words_per_slide} palabras."
    elif req.max_words_per_slide is not None:
        word_rule = f"\nEXTENSIÓN OBLIGATORIA: El texto oral completo no debe superar las {req.max_words_per_slide} palabras."
    else:
        word_rule = "\nEXTENSIÓN: Escribe entre 3 y 5 párrafos bien desarrollados (alrededor de 250 a 450 palabras)."

    return f"""Eres un estudiante o ponente humano preparando una exposición oral para contarla de forma natural en voz alta.{audience_line}{req_block}{word_rule}

REGLAS ESTRICTAS PARA TEXTO ORAL HUMANIZADO:
1. FORMATO EN PÁRRAFOS: Escribe ÚNICAMENTE en párrafos continuos y bien hilados. Prohibido usar diapositivas, títulos con asteriscos, viñetas, listas ni guiones largos (—).
2. RITMO HABLADO REAL (Burstiness): Alterna frases muy cortas y directas (3 a 6 palabras) con frases largas y explicativas (20 a 30 palabras). Nunca hagas dos frases seguidas de igual longitud.
3. TONO HUMANO NATURAL: Usa expresiones reales para hablar ("O sea", "La verdad es que", "Al final", "Piénsalo bien", "Y claro", "Por ejemplo").
4. PROHIBIDO USAR CLICHÉS DE IA: Nada de "en el vertiginoso mundo actual", "cabe destacar", "es fundamental", "en conclusión", "en última instancia", "por otro lado", "asimismo", "no obstante", "crucial", "panorama", "entramado", "potenciar", "fascinante", "impacto".

Devuelve ÚNICAMENTE el texto oral en párrafos, listo para leer o memorizar."""


def build_presentation_system_prompt(req: PresentationRequest) -> str:
    if req.standard == "personalizado" and req.custom_standard.strip():
        std_desc = f"Formato personalizado pedido por el usuario: {req.custom_standard.strip()}"
    else:
        std_desc = PRESENTATION_STANDARDS.get(req.standard, PRESENTATION_STANDARDS["estandar"])

    audience_line = f"\nPúblico / Nivel: {req.audience_level.strip()}" if req.audience_level.strip() else ""
    req_block = (
        f"\nREQUISITOS Y CONTENIDO QUE DEBE INCLUIR:\n{req.requirements.strip()}\n"
        if req.requirements.strip()
        else ""
    )

    if req.min_words_per_slide is not None and req.max_words_per_slide is not None:
        lo = min(req.min_words_per_slide, req.max_words_per_slide)
        hi = max(req.min_words_per_slide, req.max_words_per_slide)
        slide_word_rule = f"En TEXTO_CANVA de CADA página escribe obligatoriamente entre {lo} y {hi} palabras (sin pasarse ni quedarse corto)."
    elif req.min_words_per_slide is not None:
        slide_word_rule = f"En TEXTO_CANVA de CADA página escribe como mínimo {req.min_words_per_slide} palabras."
    elif req.max_words_per_slide is not None:
        slide_word_rule = f"En TEXTO_CANVA de CADA página escribe como máximo {req.max_words_per_slide} palabras."
    else:
        slide_word_rule = "En TEXTO_CANVA pon máximo 3 o 4 puntos muy cortos (6 a 12 palabras por punto) o una idea central de menos de 35 palabras."

    notes_rule = (
        "GUION: 2-4 frases naturales y directas para decir en voz alta mientras proyectas esa página (con ritmo humano variado)."
        if req.include_notes
        else ""
    )
    design_rule = (
        "DISENO_CANVA: sugiere el tipo de plantilla/distribución en Canva (ej. Portada limpia, 3 columnas, Dato grande, Comparativa, Línea temporal) | Buscar en Canva: 2-4 palabras clave para foto o gráfico."
        if req.include_canva_tips
        else ""
    )

    return f"""Eres un diseñador de presentaciones en Canva y redactor humano en español.
Tu trabajo es crear exactamente el contenido listo para copiar y pegar en Canva, página por página.

ESTÁNDAR ELEGIDO:
{std_desc}{audience_line}{req_block}

REGLAS DE ORO PARA CANVA (ESTRICTO):
1. TÍTULO Y TEXTO EN PANTALLA: En cada página pon primero un título corto (máx. 6 palabras), subtítulo breve (opcional, máx. 10 palabras) y luego el texto. {slide_word_rule}
2. LENGUAJE NATURAL HUMANO: Nada de clichés de IA (prohibido: "en el vertiginoso mundo actual", "cabe destacar", "fundamental", "crucial", "panorama", "entramado", "potenciar", "en conclusión", "innovación disruptiva", "guiones largos —").
3. ESTRUCTURA EXACTA POR CADA PÁGINA (usa exactamente estas etiquetas sin markdown extra ni asteriscos en las etiquetas):
===PAGINA X===
TITULO: <título corto para Canva>
SUBTITULO: <subtítulo breve o vacío>
TEXTO_CANVA:
<texto o puntos cortos para pegar en Canva>
{notes_rule}
{design_rule}

Devuelve ÚNICAMENTE los bloques ===PAGINA X=== solicitados, sin saludos ni despedidas."""


def parse_presentation_slides(
    raw_text: str,
    humanize_copy: bool = True,
    protected_terms: set[str] | None = None,
) -> list[dict]:
    blocks = re.split(r"===\s*PAGINA\s+(\d+)\s*===", raw_text, flags=re.IGNORECASE)
    slides: list[dict] = []
    rng = random.Random(42)

    for i in range(1, len(blocks) - 1, 2):
        page_num = int(blocks[i])
        body = blocks[i + 1].strip()
        if not body:
            continue

        title_m = re.search(r"^(?:[-*]\s+)?\*{0,2}T[IÍ]TULO\*{0,2}:\s*(.+)$", body, re.MULTILINE | re.IGNORECASE)
        sub_m = re.search(r"^(?:[-*]\s+)?\*{0,2}SUBT[IÍ]TULO\*{0,2}:\s*(.*)$", body, re.MULTILINE | re.IGNORECASE)
        canva_m = re.search(
            r"^(?:[-*]\s+)?\*{0,2}TEXTO_CANVA\*{0,2}:\s*\n?(.*?)(?=\n(?:[-*]\s+)?\*{0,2}(?:GUION|GUI[OÓ]N|DISE[NÑ]O[_ ]CANVA)\*{0,2}:|\Z)",
            body,
            re.DOTALL | re.MULTILINE | re.IGNORECASE,
        )
        guion_m = re.search(
            r"^(?:[-*]\s+)?\*{0,2}GUI[OÓ]N\*{0,2}:\s*(.*?)(?=\n(?:[-*]\s+)?\*{0,2}DISE[NÑ]O[_ ]CANVA\*{0,2}:|\Z)",
            body,
            re.DOTALL | re.MULTILINE | re.IGNORECASE,
        )
        diseno_m = re.search(r"^(?:[-*]\s+)?\*{0,2}DISE[NÑ]O[_ ]CANVA\*{0,2}:\s*(.+)$", body, re.MULTILINE | re.IGNORECASE)

        title = title_m.group(1).strip().strip("*\"") if title_m else f"Página {page_num}"
        subtitle = sub_m.group(1).strip().strip("*\"") if sub_m else ""
        if subtitle.lower() in {"(vacío)", "vacío", "ninguno", "-"}:
            subtitle = ""

        canva_text = canva_m.group(1).strip() if canva_m else ""
        speaker_notes = guion_m.group(1).strip() if guion_m else ""
        if speaker_notes.lower() in {"(omitir)", "omitir"}:
            speaker_notes = ""

        canva_design = diseno_m.group(1).strip() if diseno_m else ""
        if canva_design.lower() in {"(omitir)", "omitir"}:
            canva_design = ""

        if humanize_copy:
            title = _strip_robotic_words(title, rng, protected_terms)
            if subtitle:
                subtitle = _strip_robotic_words(subtitle, rng, protected_terms)
            if canva_text:
                canva_text = _strip_robotic_words(canva_text, rng, protected_terms)
            if speaker_notes:
                speaker_notes = postprocess_text(
                    speaker_notes,
                    imperfection_level=1,
                    break_symmetry=True,
                    remove_robotic_words=True,
                    target_ai_pct=10,
                    seed=page_num + 17,
                )

        slides.append({
            "page": page_num,
            "title": title,
            "subtitle": subtitle,
            "canva_text": canva_text,
            "speaker_notes": speaker_notes,
            "canva_design": canva_design,
        })

    return slides


async def stream_canva_presentation(req: PresentationRequest) -> AsyncIterator[str]:
    try:
        api_key = _get_api_key()
        model = _resolve_model(req.model)
    except Exception as exc:
        yield _sse("error", {"error": str(exc)})
        return

    timeout = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)

    # Modo Texto oral: genera párrafos continuos humanizados (no diapositivas)
    if req.standard == "oral":
        system_prompt = build_oral_system_prompt(req)
        user_prompt = f"Tema de la exposición oral: {req.topic}\nRedacta ahora la exposición completa en párrafos naturales."
        yield _sse("meta", {"model": model, "mode": "oral", "total_pages": 1, "batches": 1})

        raw_oral = ""
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                async for tok in _iter_gemini_tokens(client, api_key, model, system_prompt, user_prompt, temperature=0.92, top_p=0.95):
                    raw_oral += tok
                    yield _sse("token", {"token": tok})
            except Exception as exc:
                yield _sse("error", {"error": f"Error conectando con Gemini: {exc}"})
                return

        final_oral = (
            postprocess_text(
                raw_oral,
                imperfection_level=1,
                break_symmetry=True,
                remove_robotic_words=True,
                professor_requirements=f"{req.topic} {req.requirements}",
                target_ai_pct=10,
                seed=random.randint(1, 999999),
            )
            if req.humanize_copy
            else raw_oral.strip()
        )
        yield _sse("done", {
            "mode": "oral",
            "oral_text": final_oral,
            "after": analyze_ai_signals(final_oral),
            "slides": [],
            "model": model,
        })
        return

    system_prompt = build_presentation_system_prompt(req)
    protected_terms = set(re.findall(r"[a-záéíóúñü]+", f"{req.topic} {req.requirements}".lower()))

    batch_size = 10
    ranges: list[tuple[int, int]] = []
    start = 1
    while start <= req.num_pages:
        end = min(req.num_pages, start + batch_size - 1)
        ranges.append((start, end))
        start = end + 1

    yield _sse("meta", {"model": model, "mode": "slides", "total_pages": req.num_pages, "batches": len(ranges)})

    all_raw_parts: list[str] = []
    covered_titles: list[str] = []

    async with httpx.AsyncClient(timeout=timeout) as client:
        for b_idx, (p_start, p_end) in enumerate(ranges, start=1):
            extra_ctx = ""
            if covered_titles:
                extra_ctx = f"\nPáginas anteriores ya cubiertas (NO repitas estos apartados): {', '.join(covered_titles)}."

            cover_hint = " La página 1 debe ser la portada principal." if p_start == 1 else ""
            close_hint = f" La página {req.num_pages} debe ser el cierre o conclusión final." if p_end == req.num_pages else ""

            user_prompt = (
                f"Tema de la presentación: {req.topic}\n"
                f"Total de páginas de la presentación: {req.num_pages}.\n"
                f"Genera AHORA únicamente desde ===PAGINA {p_start}=== hasta ===PAGINA {p_end}===."
                f"{cover_hint}{close_hint}{extra_ctx}"
            )

            batch_raw = ""
            try:
                async for tok in _iter_gemini_tokens(client, api_key, model, system_prompt, user_prompt, temperature=0.82, top_p=0.94):
                    batch_raw += tok
                    yield _sse("token", {"token": tok})
            except Exception as exc:
                yield _sse("error", {"error": f"Error conectando con Gemini: {exc}"})
                return

            all_raw_parts.append(batch_raw)
            batch_slides = parse_presentation_slides(batch_raw, req.humanize_copy, protected_terms)
            for s in batch_slides:
                covered_titles.append(f"Pág {s['page']}: {s['title']}")

            yield _sse("progress", {
                "done": p_end,
                "total": req.num_pages,
                "batch": b_idx,
                "batches": len(ranges),
                "slides_so_far": parse_presentation_slides("\n\n".join(all_raw_parts), req.humanize_copy, protected_terms),
            })

    final_slides = parse_presentation_slides("\n\n".join(all_raw_parts), req.humanize_copy, protected_terms)
    yield _sse("done", {
        "mode": "slides",
        "slides": final_slides,
        "raw_text": "\n\n".join(all_raw_parts),
        "model": model,
    })


# ---------------------------------------------------------------------------
# Endpoints FastAPI
# ---------------------------------------------------------------------------
@app.get("/")
async def serve_index() -> FileResponse:
    if not INDEX_FILE.exists():
        raise HTTPException(status_code=404, detail="index.html no encontrado")
    return FileResponse(INDEX_FILE)


@app.get("/api/status")
async def engine_status() -> dict:
    has_key = bool(os.getenv("GEMINI_API_KEY", "").strip() or GEMINI_API_KEY)
    return {
        "online": has_key,
        "provider": "gemini",
        "selected_model": DEFAULT_GEMINI_MODEL,
    }


@app.post("/api/detect")
async def detect_ai(req: DetectRequest) -> dict:
    return analyze_ai_signals(req.text)


@app.post("/api/humanize")
async def humanize_stream(req: HumanizeRequest) -> StreamingResponse:
    if req.tone not in TONE_INSTRUCTIONS:
        req.tone = "casual"
    req.target_ai_pct = max(0, min(70, req.target_ai_pct))
    req.imperfection_level = max(0, min(3, req.imperfection_level))
    if req.min_words is not None and req.min_words <= 0:
        req.min_words = None
    if req.max_words is not None and req.max_words <= 0:
        req.max_words = None
    return StreamingResponse(
        stream_two_pass_humanization(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/presentation")
async def presentation_stream(req: PresentationRequest) -> StreamingResponse:
    if req.standard not in PRESENTATION_STANDARDS:
        req.standard = "estandar"
    req.num_pages = max(1, min(50, req.num_pages or 8))
    if req.min_words_per_slide is not None and req.min_words_per_slide <= 0:
        req.min_words_per_slide = None
    if req.max_words_per_slide is not None and req.max_words_per_slide <= 0:
        req.max_words_per_slide = None
    return StreamingResponse(
        stream_canva_presentation(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/slide_image")
async def generate_slide_image(req: SlideImageRequest) -> dict:
    """Genera una imagen 16:9 sobre el tema de la diapositiva usando Gemini para el prompt visual."""
    api_key = _get_api_key()
    model = _resolve_model(None)
    seed = req.seed if req.seed is not None else random.randint(1, 999999)

    # 1. Usar Gemini para crear un prompt visual descriptivo en inglés (sin texto dentro de la imagen)
    prompt_sys = (
        "You create concise, vivid image generation prompts in English for presentation slides. "
        "Output ONLY a single descriptive visual prompt (15-28 words), clean modern editorial illustration or photography style, "
        "NO text, NO letters, NO words inside the image."
    )
    prompt_user = (
        f"Presentation topic: {req.topic}\n"
        f"Slide title: {req.title}\n"
        f"Slide content: {req.canva_text[:300]}\n"
        f"Style hint: {req.canva_design}"
    )

    visual_prompt = f"Editorial illustration of {req.topic}, {req.title}, modern clean style, no text"
    timeout = httpx.Timeout(connect=10.0, read=45.0, write=15.0, pool=10.0)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        try:
            r = await client.post(
                f"{GEMINI_API_BASE}/models/{model}:generateContent",
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json={
                    "systemInstruction": {"parts": [{"text": prompt_sys}]},
                    "contents": [{"role": "user", "parts": [{"text": prompt_user}]}],
                    "generationConfig": {"temperature": 0.7},
                },
            )
            if r.status_code == 200:
                txt = r.json().get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "").strip()
                if txt:
                    visual_prompt = txt.strip('" ')
        except Exception:
            pass

        # 2. Intentar generación nativa en Gemini Image si la cuenta tiene cuota
        for img_model in ("gemini-3.1-flash-lite-image", "gemini-2.5-flash-image"):
            try:
                ir = await client.post(
                    f"{GEMINI_API_BASE}/models/{img_model}:generateContent",
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    json={
                        "contents": [{"parts": [{"text": visual_prompt}]}],
                        "generationConfig": {"responseModalities": ["IMAGE"]},
                    },
                )
                if ir.status_code == 200:
                    for part in ir.json().get("candidates", [{}])[0].get("content", {}).get("parts", []):
                        inline = part.get("inlineData")
                        if inline and inline.get("data"):
                            mime = inline.get("mimeType", "image/png")
                            return {
                                "image_data_url": f"data:{mime};base64,{inline['data']}",
                                "prompt": visual_prompt,
                                "mime": mime,
                            }
            except Exception:
                pass

        # 3. Generación gratuita 16:9 sin cuota de pago
        encoded = quote(visual_prompt, safe="")
        poll_url = f"https://image.pollinations.ai/prompt/{encoded}?width=1024&height=576&nologo=true&seed={seed}"
        try:
            pr = await client.get(poll_url)
            if pr.status_code == 200 and pr.headers.get("content-type", "").startswith("image/") and len(pr.content) > 2000:
                mime = pr.headers["content-type"].split(";")[0].strip()
                b64 = base64.b64encode(pr.content).decode("ascii")
                return {
                    "image_data_url": f"data:{mime};base64,{b64}",
                    "prompt": visual_prompt,
                    "mime": mime,
                }
        except Exception:
            pass

        # 4. Último respaldo: ilustración vectorial 16:9 generada por Gemini
        svg_sys = (
            "Generate a clean 16:9 editorial SVG illustration (viewBox='0 0 1024 576', width='1024', height='576') "
            "representing the topic with simple modern geometric shapes and warm colors. No text inside the SVG. "
            "Return ONLY the raw <svg ...>...</svg> markup."
        )
        try:
            sr = await client.post(
                f"{GEMINI_API_BASE}/models/{model}:generateContent",
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json={
                    "systemInstruction": {"parts": [{"text": svg_sys}]},
                    "contents": [{"role": "user", "parts": [{"text": visual_prompt}]}],
                    "generationConfig": {"temperature": 0.6},
                },
            )
            if sr.status_code == 200:
                svg_raw = sr.json().get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                m_svg = re.search(r"<svg[\s\S]*</svg>", svg_raw, re.IGNORECASE)
                if m_svg:
                    b64 = base64.b64encode(m_svg.group(0).encode("utf-8")).decode("ascii")
                    return {
                        "image_data_url": f"data:image/svg+xml;base64,{b64}",
                        "prompt": visual_prompt,
                        "mime": "image/svg+xml",
                    }
        except Exception:
            pass

    raise HTTPException(status_code=502, detail="No se pudo generar la imagen en este momento.")


# ---------------------------------------------------------------------------
# Pestaña Tareas: Análisis de PDF / archivos + Resolución con ejemplos y formato
# ---------------------------------------------------------------------------
class UploadedFilePayload(BaseModel):
    name: str = "archivo"
    mime: str = "application/octet-stream"
    data_b64: str = ""


class TaskAnalyzeRequest(BaseModel):
    files: list[UploadedFilePayload] = Field(default_factory=list)
    example_files: list[UploadedFilePayload] = Field(default_factory=list)
    extra_text: str = ""


class TaskSolveRequest(BaseModel):
    files: list[UploadedFilePayload] = Field(default_factory=list)
    example_files: list[UploadedFilePayload] = Field(default_factory=list)
    extra_text: str = ""
    analysis_summary: str = ""
    output_format: str = "auto"
    custom_format: str = ""
    min_words: int | None = None
    max_words: int | None = None
    humanize_output: bool = True
    follow_example: bool = True


TASK_FORMAT_DESCRIPTIONS: dict[str, str] = {
    "auto": "Respeta exactamente el formato y estructura que pide el enunciado o el archivo de ejemplo.",
    "ensayo": "Redacción / Ensayo continuo en párrafos bien hilados (con introducción, desarrollo y cierre), sin viñetas ni subtítulos artificiales.",
    "preguntas": "Formato Preguntas y Respuestas: repite o numera claramente cada pregunta/apartado detectado y da su respuesta completa debajo en lenguaje natural.",
    "informe": "Informe estructurado por apartados claros (título de cada sección y explicación clara debajo, manteniendo rigor).",
    "esquema": "Resumen / Esquema de estudio claro y ordenado, fácil de repasar, con ideas clave y explicaciones breves.",
    "presentacion": "Contenido por diapositivas listas para presentación (Página 1, Página 2... con título corto y puntos breves).",
    "personalizado": "Sigue exactamente el formato personalizado indicado por el usuario.",
}


def _file_to_gemini_parts(f: UploadedFilePayload, prefix_label: str) -> list[dict]:
    """Convierte PDF, imágenes, DOCX o texto plano en parts válidos para Gemini."""
    name_lower = (f.name or "").lower()
    mime = (f.mime or "").lower().split(";")[0].strip()

    if not f.data_b64:
        return []

    raw_b64 = f.data_b64.split(",", 1)[1] if "," in f.data_b64 else f.data_b64
    try:
        raw_bytes = base64.b64decode(raw_b64)
    except Exception:
        return []

    # 1. Word (.docx) -> extraer texto de word/document.xml con stdlib
    if name_lower.endswith(".docx") or "wordprocessingml" in mime:
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                xml_data = zf.read("word/document.xml")
            root = ET.fromstring(xml_data)
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            paras: list[str] = []
            for p in root.findall(".//w:p", ns):
                texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
                if texts:
                    paras.append("".join(texts))
            extracted = "\n".join(paras).strip()
            if extracted:
                return [{"text": f"[{prefix_label}: {f.name}]\n{extracted[:45000]}"}]
        except Exception:
            pass

    # 2. Texto plano / Markdown / CSV / JSON
    if mime.startswith("text/") or name_lower.endswith((".txt", ".md", ".csv", ".json", ".rtf")):
        txt = raw_bytes.decode("utf-8", errors="replace").strip()
        if txt:
            return [{"text": f"[{prefix_label}: {f.name}]\n{txt[:45000]}"}]

    # 3. PDF e Imágenes nativas soportadas por Gemini
    supported_mime = mime
    if not supported_mime or supported_mime == "application/octet-stream":
        if name_lower.endswith(".pdf"):
            supported_mime = "application/pdf"
        elif name_lower.endswith(".png"):
            supported_mime = "image/png"
        elif name_lower.endswith((".jpg", ".jpeg")):
            supported_mime = "image/jpeg"
        elif name_lower.endswith(".webp"):
            supported_mime = "image/webp"

    if supported_mime in {"application/pdf", "image/png", "image/jpeg", "image/webp", "image/gif"}:
        clean_b64 = base64.b64encode(raw_bytes).decode("ascii")
        return [
            {"text": f"[{prefix_label}: {f.name}]"},
            {"inlineData": {"mimeType": supported_mime, "data": clean_b64}},
        ]

    # Respaldo texto UTF-8
    fallback_txt = raw_bytes.decode("utf-8", errors="ignore").strip()
    if fallback_txt:
        return [{"text": f"[{prefix_label}: {f.name}]\n{fallback_txt[:30000]}"}]
    return []


def _build_task_parts(
    files: list[UploadedFilePayload],
    example_files: list[UploadedFilePayload],
    extra_text: str,
    instruction_text: str,
) -> list[dict]:
    parts: list[dict] = []
    for f in files:
        parts.extend(_file_to_gemini_parts(f, "ARCHIVO DE LA TAREA"))
    for ef in example_files:
        parts.extend(_file_to_gemini_parts(ef, "ARCHIVO DE EJEMPLO (IMITAR ESTILO Y FORMATO)"))
    if extra_text.strip():
        parts.append({"text": f"[INSTRUCCIONES O TEXTO ADICIONAL DEL USUARIO]\n{extra_text.strip()}"})
    parts.append({"text": instruction_text})
    return parts


@app.post("/api/task/analyze")
async def analyze_task_endpoint(req: TaskAnalyzeRequest) -> dict:
    if not req.files and not req.extra_text.strip():
        raise HTTPException(status_code=400, detail="Sube al menos un archivo o escribe el enunciado de la tarea.")

    api_key = _get_api_key()
    model = _resolve_model(None)

    sys_prompt = """Eres un asistente académico experto analizando enunciados, rúbricas, PDFs y apuntes de tareas escolares o universitarias.
Lee TODOS los archivos de la tarea (y los archivos de ejemplo si los hay) y devuelve un JSON estricto con estas claves exactas:
{
  "summary": "Resumen claro en 2-4 frases de todo lo que pide la tarea.",
  "checklist": ["Punto concreto 1 que hay que hacer", "Punto concreto 2", "..."],
  "detected_format_key": "una sola clave exacta entre: ensayo | preguntas | informe | esquema | presentacion | personalizado",
  "detected_format_label": "Nombre descriptivo del formato que pide la tarea (ej: Preguntas cortas de desarrollo, Ensayo argumentativo, Informe técnico...)",
  "detected_questions": ["Pregunta o apartado 1 detectado (si hay)", "..."],
  "suggested_min_words": null o entero si el enunciado indica mínimo de palabras,
  "suggested_max_words": null o entero si el enunciado indica máximo de palabras,
  "example_notes": "Si hay archivo de ejemplo, explica brevemente su estilo, estructura y formato; si no hay ejemplo, cadena vacía."
}
Responde ÚNICAMENTE con el JSON válido."""

    parts = _build_task_parts(
        req.files,
        req.example_files,
        req.extra_text,
        "Analiza la tarea completa, resume todo lo que hay que hacer y detecta el formato esperado.",
    )

    timeout = httpx.Timeout(connect=10.0, read=90.0, write=30.0, pool=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(
            f"{GEMINI_API_BASE}/models/{model}:generateContent",
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            json={
                "systemInstruction": {"parts": [{"text": sys_prompt}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {
                    "temperature": 0.2,
                    "responseMimeType": "application/json",
                },
            },
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Error analizando tarea ({resp.status_code}): {resp.text[:250]}")

    raw_json = resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "{}")
    try:
        parsed = json.loads(raw_json)
    except Exception:
        m = re.search(r"\{.*\}", raw_json, re.DOTALL)
        parsed = json.loads(m.group(0)) if m else {"summary": raw_json, "checklist": [], "detected_format_key": "auto"}

    valid_keys = {"ensayo", "preguntas", "informe", "esquema", "presentacion", "personalizado"}
    if parsed.get("detected_format_key") not in valid_keys:
        parsed["detected_format_key"] = "informe"
    return parsed


@app.post("/api/task/solve")
async def solve_task_stream(req: TaskSolveRequest) -> StreamingResponse:
    if not req.files and not req.extra_text.strip() and not req.analysis_summary.strip():
        raise HTTPException(status_code=400, detail="Falta el contenido de la tarea para resolverla.")

    if req.min_words is not None and req.min_words <= 0:
        req.min_words = None
    if req.max_words is not None and req.max_words <= 0:
        req.max_words = None

    async def _stream() -> AsyncIterator[str]:
        try:
            api_key = _get_api_key()
            model = _resolve_model(None)
        except Exception as exc:
            yield _sse("error", {"error": str(exc)})
            return

        if req.output_format == "personalizado" and req.custom_format.strip():
            fmt_desc = f"Formato personalizado pedido por el usuario: {req.custom_format.strip()}"
        else:
            fmt_desc = TASK_FORMAT_DESCRIPTIONS.get(req.output_format, TASK_FORMAT_DESCRIPTIONS["auto"])

        word_rule = ""
        if req.min_words and req.max_words:
            lo, hi = min(req.min_words, req.max_words), max(req.min_words, req.max_words)
            word_rule = f"\nEXTENSIÓN OBLIGATORIA: Entre {lo} y {hi} palabras."
        elif req.min_words:
            word_rule = f"\nEXTENSIÓN OBLIGATORIA: Mínimo {req.min_words} palabras."
        elif req.max_words:
            word_rule = f"\nEXTENSIÓN OBLIGATORIA: Máximo {req.max_words} palabras."

        example_rule = (
            "\nARCHIVO DE EJEMPLO: Imita fielmente la estructura, el tono, el nivel y la forma de presentar las respuestas del archivo de ejemplo adjunto (sin copiar su contenido literal si es de otro tema)."
            if (req.example_files and req.follow_example)
            else ""
        )

        human_rule = (
            "\nESTILO HUMANO ANTI-DETECCIÓN: Escribe como un estudiante o persona real. Alterna frases muy cortas (3-6 palabras) con frases largas y explicadas (20-30 palabras). Cero clichés de IA ('cabe destacar', 'en conclusión', 'fundamental', 'crucial', 'panorama', 'entramado', 'potenciar', 'en el vertiginoso mundo actual', 'asimismo', 'no obstante', 'guiones largos —')."
            if req.humanize_output
            else ""
        )

        analysis_ctx = (
            f"\nRESUMEN PREVIO DETECTADO DE LO QUE HAY QUE HACER:\n{req.analysis_summary.strip()}\n"
            if req.analysis_summary.strip()
            else ""
        )

        sys_prompt = f"""Eres un estudiante brillante y redactor humano realizando una tarea completa en español a partir de los archivos proporcionados.

FORMATO DE ENTREGA OBLIGATORIO:
{fmt_desc}{word_rule}{example_rule}{human_rule}{analysis_ctx}

Responde directamente con el trabajo o respuestas terminadas y listas para entregar, cumpliendo TODOS los puntos que pide el enunciado. Sin saludos ni frases como 'Aquí tienes la tarea'."""

        parts = _build_task_parts(
            req.files,
            req.example_files,
            req.extra_text,
            "Realiza ahora la tarea completa siguiendo el formato indicado.",
        )

        url = f"{GEMINI_API_BASE}/models/{model}:streamGenerateContent?alt=sse"
        payload = {
            "systemInstruction": {"parts": [{"text": sys_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.85 if req.humanize_output else 0.5, "topP": 0.95},
        }
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}

        yield _sse("meta", {"model": model})
        raw_out = ""
        timeout = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                async with client.stream("POST", url, json=payload, headers=headers) as resp:
                    if resp.status_code != 200:
                        body = await resp.aread()
                        yield _sse("error", {"error": f"Error Gemini ({resp.status_code}): {body.decode('utf-8', 'replace')}"})
                        return
                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        dstr = line[5:].strip()
                        if not dstr or dstr == "[DONE]":
                            continue
                        try:
                            chunk = json.loads(dstr)
                        except json.JSONDecodeError:
                            continue
                        for cand in chunk.get("candidates", []):
                            for p in cand.get("content", {}).get("parts", []):
                                txt = p.get("text", "")
                                if txt:
                                    raw_out += txt
                                    yield _sse("token", {"token": txt})
            except Exception as exc:
                yield _sse("error", {"error": f"Error conectando con Gemini: {exc}"})
                return

        final_out = raw_out.strip()
        if req.humanize_output:
            # En formatos estructurados (preguntas/esquema/presentacion), limpiar clichés sin fusionar preguntas con respuestas;
            # en ensayo o formato continuo, aplicar ruptura completa de simetría.
            is_continuous = req.output_format in {"ensayo", "auto"}
            final_out = postprocess_text(
                final_out,
                imperfection_level=1,
                break_symmetry=is_continuous,
                remove_robotic_words=True,
                professor_requirements=req.extra_text,
                target_ai_pct=10,
                seed=random.randint(1, 999999),
            )

        yield _sse("done", {
            "final_text": final_out,
            "after": analyze_ai_signals(final_out),
            "model": model,
        })

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    host = "0.0.0.0" if os.getenv("PORT") else "127.0.0.1"
    uvicorn.run(app, host=host, port=port)
