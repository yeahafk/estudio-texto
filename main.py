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
Si el texto está en valenciano o catalán, usa SIEMPRE los posesivos con "u" (meua, teua, seua, meues, teues, seues) y NUNCA con "v" (meva, teva, seva).
No uses guiones largos (—) ni listas mecánicas de tres adjetivos seguidos.
Devuelve ÚNICAMENTE el texto reescrito, sin saludos, sin comillas externas y sin explicaciones."""


# ---------------------------------------------------------------------------
# Modelos de petición y límites
# ---------------------------------------------------------------------------
HUMANIZER_MAX_WORDS = 2000
DETECTOR_MAX_WORDS = 3000
MAX_SLIDES = 50
MAX_SLIDE_WORDS = 250


def _normalize_valencian_possessives(text: str) -> str:
    """Usa siempre formas con 'u' (meua, teua, seua, meues, teues, seues) en lugar de 'v'."""
    if not text:
        return text
    def _rep(m: re.Match) -> str:
        stem, end = m.group(1), m.group(2)
        u_ch = "U" if stem.isupper() else "u"
        return stem[:-1] + u_ch + end
    return re.sub(r"\b(mev|tev|sev)(a|es)\b", _rep, text, flags=re.IGNORECASE)


def _cap_words(text: str, max_words: int = MAX_SLIDE_WORDS) -> str:
    """Recorta limpiamente un texto si supera max_words manteniendo líneas/palabras enteras."""
    words = re.findall(r"\S+", text)
    if len(words) <= max_words:
        return text.strip()
    parts: list[str] = []
    count = 0
    for line in text.splitlines():
        line_words = re.findall(r"\S+", line)
        if not line_words:
            if parts:
                parts.append("")
            continue
        if count + len(line_words) <= max_words:
            parts.append(line)
            count += len(line_words)
        else:
            rem = max_words - count
            if rem > 0:
                parts.append(" ".join(line_words[:rem]))
            break
    return "\n".join(parts).strip()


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
    return _normalize_valencian_possessives(out).strip()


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
        while cv < target_cv and len(sents) >= 2 and sum(lengths) >= 25 and pivot_idx < 3 and pivot_idx < len(pivots):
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

    return _normalize_valencian_possessives(out)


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
    return _normalize_valencian_possessives(out)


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


async def _post_gemini_json(
    client: httpx.AsyncClient,
    model: str,
    api_key: str,
    payload: dict,
    pace_seconds: float = 0.0,
) -> httpx.Response:
    """Llama a generateContent sin espera inicial, con reintentos ante 429/503 y respaldo de modelo."""
    import asyncio

    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    if pace_seconds > 0:
        await asyncio.sleep(pace_seconds)
    fallback_models = [model, "gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3.5-flash-lite"]
    resp = None
    for attempt, cur_model in enumerate(fallback_models):
        url = f"{GEMINI_API_BASE}/models/{cur_model}:generateContent"
        resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code not in (429, 503, 404) or attempt == len(fallback_models) - 1:
            return resp
        retry_after = resp.headers.get("Retry-After", "").strip()
        wait_s = float(retry_after) if retry_after.isdigit() else 2.2 * (attempt + 1)
        await asyncio.sleep(min(wait_s, 10.0))
    return resp


async def _iter_gemini_tokens(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.9,
    top_p: float = 0.95,
    extra_parts: list[dict] | None = None,
    pace_seconds: float = 0.85,
) -> AsyncIterator[str]:
    """Stream text chunks from Gemini REST SSE endpoint with rate-limit pacing, 429/503 continuation & fallback model."""
    import asyncio

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": []}],
        "generationConfig": {
            "temperature": temperature,
            "topP": top_p,
        },
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    if pace_seconds > 0:
        await asyncio.sleep(pace_seconds)

    emitted_so_far = ""
    fallback_models = [model, "gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3.5-flash-lite"]
    for attempt, cur_model in enumerate(fallback_models):
        url = f"{GEMINI_API_BASE}/models/{cur_model}:streamGenerateContent?alt=sse"
        cur_parts = list(extra_parts) if extra_parts else []
        if emitted_so_far:
            cur_parts.append({
                "text": (
                    f"{user_prompt}\n\n"
                    f"[Ya llevas escrito este fragmento; continúa EXACTAMENTE desde la última palabra sin repetir nada anterior]:\n"
                    f"{emitted_so_far[-1500:]}"
                )
            })
        else:
            cur_parts.append({"text": user_prompt})
        cur_payload = {
            **payload,
            "contents": [{"role": "user", "parts": cur_parts}],
        }

        mid_stream_retry = False
        async with client.stream("POST", url, json=cur_payload, headers=headers) as resp:
            if resp.status_code in (429, 503, 404):
                await resp.aread()
                if attempt < len(fallback_models) - 1:
                    retry_after = resp.headers.get("Retry-After", "").strip()
                    wait_s = float(retry_after) if retry_after.isdigit() else 2.2 * (attempt + 1)
                    await asyncio.sleep(min(wait_s, 10.0))
                    continue
                mid_stream_retry = True
            elif resp.status_code != 200:
                body = await resp.aread()
                raise RuntimeError(f"Error Gemini ({resp.status_code}): {body.decode('utf-8', 'replace')}")

            if not mid_stream_retry:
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

                    if "error" in chunk:
                        err = chunk["error"] or {}
                        code = err.get("code")
                        msg = err.get("message", "Error en stream de Gemini")
                        if code in (429, 503):
                            mid_stream_retry = True
                            break
                        raise RuntimeError(f"Error Gemini ({code}): {msg}")

                    for cand in chunk.get("candidates", []):
                        cparts = cand.get("content", {}).get("parts", [])
                        for part in cparts:
                            txt = part.get("text", "")
                            if txt:
                                emitted_so_far += txt
                                yield txt

        if mid_stream_retry:
            if attempt < len(fallback_models) - 1:
                await asyncio.sleep(2.2 * (attempt + 1))
                continue
            # Último respaldo sin streaming (:generateContent) por si streamGenerateContent sufre 503
            fb_parts = list(extra_parts) if extra_parts else []
            if emitted_so_far:
                fb_parts.append({
                    "text": (
                        f"{user_prompt}\n\n"
                        f"[Ya llevas escrito este fragmento; continúa EXACTAMENTE desde la última palabra sin repetir nada anterior]:\n"
                        f"{emitted_so_far[-1500:]}"
                    )
                })
            else:
                fb_parts.append({"text": user_prompt})
            fb_resp = await _post_gemini_json(
                client,
                model,
                api_key,
                {**payload, "contents": [{"role": "user", "parts": fb_parts}]},
                pace_seconds=0.3,
            )
            if fb_resp.status_code == 200:
                fb_txt = fb_resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                if fb_txt:
                    yield fb_txt
                    return
            raise RuntimeError(f"Error Gemini ({fb_resp.status_code}): {fb_resp.text[:250]}")
        return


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
                import asyncio
                await asyncio.sleep(1.8)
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
                async for tok in _iter_gemini_tokens(client, api_key, model, system_prompt, user_prompt, temperature, top_p, pace_seconds=0.0):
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
    "ejemplo_canva": (
        "Seguir ejemplo de Canva del usuario: imita fielmente la estructura de diapositivas, densidad de texto, "
        "estilo de títulos y estética visual detectados en el Canva de ejemplo que ha subido el usuario."
    ),
    "personalizado": (
        "Sigue exactamente el formato y estilo de presentación descrito por el usuario."
    ),
}


class UploadedFilePayload(BaseModel):
    name: str = "archivo"
    mime: str = "application/octet-stream"
    data_b64: str = ""


class CanvaAnalyzeRequest(BaseModel):
    files: list[UploadedFilePayload] = Field(default_factory=list)
    canva_url: str = Field(default="")
    pasted_text: str = Field(default="")
    personalization: str = Field(default="")


class PresentationRequest(BaseModel):
    topic: str = Field(..., min_length=1)
    num_pages: int | None = None
    standard: str = Field(default="estandar")
    custom_standard: str = Field(default="")
    audience_level: str = Field(default="")
    author_name: str = Field(default="")
    requirements: str = Field(default="")
    canva_example_analysis: str = Field(default="")
    visual_theme: dict | None = None
    canva_example_files: list[UploadedFilePayload] = Field(default_factory=list)
    info_files: list[UploadedFilePayload] = Field(default_factory=list)
    base_files: list[UploadedFilePayload] = Field(default_factory=list)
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

    if req.humanize_copy:
        return f"""Eres un estudiante o ponente humano preparando una exposición oral para contarla de forma natural en voz alta.{audience_line}{req_block}{word_rule}

REGLAS ESTRICTAS PARA TEXTO ORAL HUMANIZADO:
1. FORMATO EN PÁRRAFOS: Escribe ÚNICAMENTE en párrafos continuos y bien hilados. Prohibido usar diapositivas, títulos con asteriscos, viñetas, listas ni guiones largos (—).
2. RITMO HABLADO REAL (Burstiness): Alterna frases muy cortas y directas (3 a 6 palabras) con frases largas y explicativas (20 a 30 palabras). Nunca hagas dos frases seguidas de igual longitud.
3. TONO HUMANO NATURAL: Usa expresiones reales para hablar ("O sea", "La verdad es que", "Al final", "Piénsalo bien", "Y claro", "Por ejemplo").
4. PROHIBIDO USAR CLICHÉS DE IA: Nada de "en el vertiginoso mundo actual", "cabe destacar", "es fundamental", "en conclusión", "en última instancia", "por otro lado", "asimismo", "no obstante", "crucial", "panorama", "entramado", "potenciar", "fascinante", "impacto".

Devuelve ÚNICAMENTE el texto oral en párrafos, listo para leer o memorizar."""

    return f"""Prepara una exposición oral clara y bien redactada en párrafos continuos para exponer delante de un público.{audience_line}{req_block}{word_rule}

REGLAS DE FORMATO:
1. FORMATO EN PÁRRAFOS: Escribe en párrafos continuos (sin diapositivas, sin viñetas ni listas).
2. REDACCIÓN DIRECTA: Usa un tono expositivo estándar y claro, sin forzar muletillas coloquiales ni aplicar modificaciones anti-detección.

Devuelve ÚNICAMENTE el texto oral en párrafos."""


def build_presentation_system_prompt(req: PresentationRequest) -> str:
    if req.standard == "personalizado" and req.custom_standard.strip():
        std_desc = f"Formato personalizado pedido por el usuario: {req.custom_standard.strip()}"
    else:
        std_desc = PRESENTATION_STANDARDS.get(req.standard, PRESENTATION_STANDARDS["estandar"])

    audience_line = f"\nPúblico / Nivel / Curso: {req.audience_level.strip()}" if req.audience_level.strip() else ""
    author_line = f"\nAutor / Nombre del estudiante o ponente (ponlo debajo en la portada): {req.author_name.strip()}" if req.author_name.strip() else ""
    req_block = (
        f"\nREQUISITOS Y CONTENIDO QUE DEBE INCLUIR:\n{req.requirements.strip()}\n"
        if req.requirements.strip()
        else ""
    )
    canva_ref_block = (
        f"\nEJEMPLO DE CANVA DEL USUARIO A IMITAR FIELMENTE (estructura, diseño visual, tono y longitud):\n{req.canva_example_analysis.strip()}\n"
        if req.canva_example_analysis.strip()
        else ""
    )

    if req.min_words_per_slide is not None and req.max_words_per_slide is not None:
        lo = min(req.min_words_per_slide, req.max_words_per_slide, MAX_SLIDE_WORDS)
        hi = min(max(req.min_words_per_slide, req.max_words_per_slide), MAX_SLIDE_WORDS)
        slide_word_rule = f"En TEXTO_CANVA de CADA página escribe obligatoriamente entre {lo} y {hi} palabras (máximo absoluto {MAX_SLIDE_WORDS} palabras)."
    elif req.min_words_per_slide is not None:
        lo = min(req.min_words_per_slide, MAX_SLIDE_WORDS)
        slide_word_rule = f"En TEXTO_CANVA de CADA página escribe entre {lo} y {MAX_SLIDE_WORDS} palabras."
    elif req.max_words_per_slide is not None:
        hi = min(req.max_words_per_slide, MAX_SLIDE_WORDS)
        slide_word_rule = f"En TEXTO_CANVA de CADA página escribe como máximo {hi} palabras."
    else:
        slide_word_rule = f"En TEXTO_CANVA pon máximo 3 o 4 puntos muy cortos (6 a 12 palabras por punto) y nunca pases de {MAX_SLIDE_WORDS} palabras."

    notes_rule = (
        "GUION: 2-4 frases claras para decir en voz alta mientras proyectas esa página."
        if req.include_notes
        else ""
    )
    design_rule = (
        "DISENO_CANVA: (OBLIGATORIO en TODAS las páginas, incluida la página 1) sugiere el tipo de plantilla/distribución en Canva (ej. Portada limpia, 3 columnas, Dato grande, Comparativa, Línea temporal) | Buscar en Canva: 2-4 palabras clave para foto o gráfico."
        if req.include_canva_tips
        else ""
    )

    style_rule = (
        '2. LENGUAJE NATURAL HUMANO: Nada de clichés de IA (prohibido: "en el vertiginoso mundo actual", "cabe destacar", "fundamental", "crucial", "panorama", "entramado", "potenciar", "en conclusión", "innovación disruptiva", "guiones largos —").'
        if req.humanize_copy
        else "2. REDACCIÓN ESTÁNDAR SIN HUMANIZAR: Redacta de forma directa, informativa y ordenada, sin forzar expresiones coloquiales ni trucos anti-detección."
    )

    has_ref_design = bool(req.canva_example_analysis.strip() or req.canva_example_files or req.base_files)
    theme_block = ""
    if has_ref_design:
        theme_block = (
            "\nPRIORIDAD DE COLOR Y ESTÉTICA DESDE EL ARCHIVO PARA BASARSE / CANVA DE EJEMPLO:\n"
            "ANALIZA el archivo/Canva de referencia adjunto y EXTRAE sus colores reales exactos (fondo, tarjetas, texto principal y color acento) "
            "para escribirlos en `PALETA:` y elegir `FUENTE:`. NO copies ningún tema por defecto si tu referencia usa otros colores (por ejemplo fondo blanco, crema, oscuro, pastel, rojo, verde, etc.).\n"
            "Además, usa los datos y hechos reales de cualquier archivo adjunto PARA SACAR INFORMACIÓN.\n"
        )
    elif req.visual_theme:
        theme_block = f"\nESTÉTICA / PALETA ACTIVA DEL EDITOR CANVA: {json.dumps(req.visual_theme, ensure_ascii=False)}\n"

    return f"""Eres un diseñador de presentaciones en Canva y redactor en español.
Tu trabajo es crear el contenido y la composición visual lista para nuestro editor tipo Canva, página por página.
Si el usuario adjunta archivos para sacar información, extrae de ahí los datos reales clave. Si adjunta archivos para basarse (o Canva de ejemplo), imita fielmente su paleta de colores real, tipografía, enfoque y estructura.

ESTÁNDAR ELEGIDO:
{std_desc}{audience_line}{author_line}{req_block}{canva_ref_block}{theme_block}

REGLAS PARA CANVA (ESTRICTO):
1. TÍTULO Y TEXTO EN PANTALLA: En cada página pon primero un título corto (máx. 6 palabras), subtítulo breve (opcional, máx. 10 palabras) y luego el texto. {slide_word_rule} Nunca dejes frases cortadas a medias ni incompletas. Si escribes en valenciano o catalán, usa SIEMPRE posesivos con "u" (meua, teua, seua, meues, teues, seues) y NUNCA con "v".
{style_rule}
3. PORTADA LIMPIA EN LA PÁGINA 1 (`LAYOUT_CANVA: cover`): La página 1 es SOLO PORTADA. Pon un título corto y potente, un subtítulo muy breve opcional (máx. 8 palabras), y en `ETIQUETA:` pon el curso o asignatura (sin repetir el nombre del autor dentro de ETIQUETA). PROHIBIDO escribir párrafos largos o textos de bienvenida en `TEXTO_CANVA` de la página 1 (pon solo el curso o 2-4 palabras clave; todo el contenido desarrollado empieza en la página 2).
4. ELECCIÓN DE DISEÑO VISUAL: Si vas a poner un párrafo continuo único, usa `clean-text` o `split-image`; usa `cards` o `two-col` únicamente cuando separes 2 a 4 puntos cortos en líneas distintas (uno por línea), para que ninguna tarjeta quede vacía.
5. ESTRUCTURA EXACTA POR CADA PÁGINA (usa exactamente estas etiquetas sin markdown extra ni asteriscos en las etiquetas):
===PAGINA X===
TITULO: <título corto para Canva>
SUBTITULO: <subtítulo breve o vacío>
LAYOUT_CANVA: <elige UNO entre: cover | cards | two-col | big-stat | split-image | clean-text>
ETIQUETA: <etiqueta breve superior ej. 02 · ÍNDICE, o dato grande si LAYOUT_CANVA es big-stat ej. 47%>
FUENTE: <modern | editorial | bold | minimal>
PALETA: {{"bg":"#...","surface":"#...","text":"#...","accent":"#..."}}
TEXTO_CANVA:
<texto o puntos cortos separados por salto de línea para pegar en Canva (siempre con frases completas)>
{notes_rule}
{design_rule}

Devuelve ÚNICAMENTE los bloques ===PAGINA X=== solicitados, sin saludos ni despedidas."""


_VALID_LAYOUTS = {"cover", "cards", "two-col", "big-stat", "split-image", "clean-text"}


def _safe_parse_palette(raw_val: str) -> dict | None:
    if not raw_val:
        return None
    try:
        m = re.search(r"\{.*\}", raw_val)
        if not m:
            return None
        obj = json.loads(m.group(0))
        if isinstance(obj, dict) and any(str(v).startswith("#") for v in obj.values()):
            return {
                k: str(v).strip()
                for k, v in obj.items()
                if k in {"bg", "surface", "text", "muted", "accent"} and re.match(r"^#[0-9a-fA-F]{3,8}$", str(v).strip())
            }
    except Exception:
        pass
    return None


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
        layout_m = re.search(r"^(?:[-*]\s+)?\*{0,2}LAYOUT_CANVA\*{0,2}:\s*(.+)$", body, re.MULTILINE | re.IGNORECASE)
        kicker_m = re.search(r"^(?:[-*]\s+)?\*{0,2}ETIQUETA\*{0,2}:\s*(.*)$", body, re.MULTILINE | re.IGNORECASE)
        font_m = re.search(r"^(?:[-*]\s+)?\*{0,2}FUENTE\*{0,2}:\s*(.+)$", body, re.MULTILINE | re.IGNORECASE)
        palette_m = re.search(r"^(?:[-*]\s+)?\*{0,2}PALETA\*{0,2}:\s*(.+)$", body, re.MULTILINE | re.IGNORECASE)
        canva_m = re.search(
            r"^(?:[-*]\s+)?\*{0,2}TEXTO_CANVA\*{0,2}:\s*\n?(.*?)(?=\n(?:[-*]\s+)?\*{0,2}(?:GUION|GUI[OÓ]N|DISE[NÑ]O[_ ]CANVA|LAYOUT_CANVA|ETIQUETA|FUENTE|PALETA)\*{0,2}:|\Z)",
            body,
            re.DOTALL | re.MULTILINE | re.IGNORECASE,
        )
        guion_m = re.search(
            r"^(?:[-*]\s+)?\*{0,2}GUI[OÓ]N\*{0,2}:\s*(.*?)(?=\n(?:[-*]\s+)?\*{0,2}DISE[NÑ]O[_ ]CANVA\*{0,2}:|\Z)",
            body,
            re.DOTALL | re.MULTILINE | re.IGNORECASE,
        )
        diseno_m = re.search(r"^(?:[-*]\s+)?\*{0,2}DISE[NÑ]O[_ ]CANVA\*{0,2}:\s*(.+)$", body, re.MULTILINE | re.IGNORECASE)

        title = _normalize_valencian_possessives(title_m.group(1).strip().strip("*\"")) if title_m else f"Página {page_num}"
        subtitle = _normalize_valencian_possessives(sub_m.group(1).strip().strip("*\"")) if sub_m else ""
        if subtitle.lower() in {"(vacío)", "vacío", "ninguno", "-"}:
            subtitle = ""

        layout_raw = (layout_m.group(1).strip().lower() if layout_m else "")
        layout = layout_raw if layout_raw in _VALID_LAYOUTS else ("cover" if page_num == 1 else "cards")

        kicker = kicker_m.group(1).strip().strip("*\"") if kicker_m else ""
        if kicker.lower() in {"(vacío)", "vacío", "ninguno", "-"}:
            kicker = ""

        font_raw = (font_m.group(1).strip().lower() if font_m else "")
        font_preset = font_raw if font_raw in {"modern", "editorial", "bold", "minimal"} else ""

        slide_palette = _safe_parse_palette(palette_m.group(1)) if palette_m else None

        canva_text = _normalize_valencian_possessives(canva_m.group(1).strip()) if canva_m else ""
        speaker_notes = _normalize_valencian_possessives(guion_m.group(1).strip()) if guion_m else ""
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

        if canva_text:
            canva_text = _cap_words(canva_text, MAX_SLIDE_WORDS)

        entry = {
            "page": page_num,
            "title": title,
            "subtitle": subtitle,
            "layout": layout,
            "kicker": kicker,
            "font_preset": font_preset,
            "palette": slide_palette,
            "canva_text": canva_text,
            "speaker_notes": speaker_notes,
            "canva_design": canva_design,
        }
        prev = next((x for x in slides if x["page"] == page_num), None)
        if prev is not None:
            for k in ("title", "subtitle", "layout", "kicker", "font_preset", "palette", "canva_text", "speaker_notes", "canva_design"):
                if entry.get(k):
                    prev[k] = entry[k]
        else:
            slides.append(entry)

    return slides


async def stream_canva_presentation(req: PresentationRequest) -> AsyncIterator[str]:
    import asyncio

    try:
        api_key = _get_api_key()
        model = _resolve_model(req.model)
    except Exception as exc:
        yield _sse("error", {"error": str(exc)})
        return

    timeout = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)

    ref_parts: list[dict] = []
    for f in (req.info_files or [])[:5]:
        ref_parts.extend(_file_to_gemini_parts(f, "ARCHIVO PARA SACAR INFORMACIÓN Y DATOS"))
    for f in (req.base_files or [])[:5]:
        ref_parts.extend(_file_to_gemini_parts(f, "ARCHIVO BASE PARA IMITAR ESTILO Y ESTRUCTURA"))
    for cf in (req.canva_example_files or [])[:6]:
        ref_parts.extend(_file_to_gemini_parts(cf, "CANVA DE EJEMPLO DEL USUARIO"))

    # Modo Texto oral: genera párrafos continuos (humanizados o estándar según req.humanize_copy)
    if req.standard == "oral":
        system_prompt = build_oral_system_prompt(req)
        user_prompt = f"Tema de la exposición oral: {req.topic}\nRedacta ahora la exposición completa en párrafos continuos."
        yield _sse("meta", {"model": model, "mode": "oral", "total_pages": 1, "batches": 1})

        raw_oral = ""
        min_expected = min(req.min_words_per_slide or 80, 60)
        async with httpx.AsyncClient(timeout=timeout) as client:
            for oral_try in range(2):
                attempt_raw = ""
                cur_prompt = (
                    user_prompt
                    if oral_try == 0
                    else f"{user_prompt}\nExplica el tema completo con tus propias palabras cotidianas, desarrollando varios párrafos largos y claros (sin cortar el texto)."
                )
                if oral_try > 0:
                    await asyncio.sleep(1.2)
                    yield _sse("token", {"token": "\n\n"})
                try:
                    async for tok in _iter_gemini_tokens(
                        client,
                        api_key,
                        model,
                        system_prompt,
                        cur_prompt,
                        temperature=(0.9 if oral_try == 0 else 0.72) if req.humanize_copy else 0.55,
                        top_p=0.95,
                        extra_parts=ref_parts or None,
                        pace_seconds=0.0,
                    ):
                        attempt_raw += tok
                        yield _sse("token", {"token": tok})
                except Exception as exc:
                    yield _sse("error", {"error": f"Error conectando con Gemini: {exc}"})
                    return

                raw_oral = attempt_raw
                if _word_count(raw_oral) >= min_expected:
                    break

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
            if b_idx > 1:
                await asyncio.sleep(0.35)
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
                async for tok in _iter_gemini_tokens(
                    client,
                    api_key,
                    model,
                    system_prompt,
                    user_prompt,
                    temperature=0.82 if req.humanize_copy else 0.55,
                    top_p=0.94,
                    extra_parts=ref_parts if (b_idx == 1 and ref_parts) else None,
                    pace_seconds=0.0,
                ):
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

    _DEFAULT_DESIGN_BY_LAYOUT = {
        "cover": "Portada limpia con título protagonista centrado y acento visual",
        "cards": "Tarjetas limpias organizadas en cuadrícula equilibrada",
        "two-col": "Dos columnas comparativas con contraste claro",
        "big-stat": "Número o dato protagonista grande a la izquierda y explicación a la derecha",
        "split-image": "Texto breve a la izquierda con imagen 16:9 enmarcada a la derecha",
        "clean-text": "Diseño editorial limpio con barra lateral de acento",
    }

    final_slides = parse_presentation_slides("\n\n".join(all_raw_parts), req.humanize_copy, protected_terms)
    deck_theme = None
    for s in final_slides:
        if s.get("palette"):
            deck_theme = dict(s["palette"])
            if s.get("font_preset"):
                deck_theme["font_preset"] = s["font_preset"]
            break
    if req.include_canva_tips:
        for s in final_slides:
            if not s.get("canva_design"):
                s["canva_design"] = _DEFAULT_DESIGN_BY_LAYOUT.get(s.get("layout", "cards"), _DEFAULT_DESIGN_BY_LAYOUT["cards"])
    yield _sse("done", {
        "mode": "slides",
        "slides": final_slides,
        "theme": deck_theme,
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


@app.post("/api/extract_text")
async def extract_document_text(req: UploadedFilePayload) -> dict:
    """Extrae texto legible de archivos DOCX, PDF o texto plano para Humanizar o Detectar IA."""
    name_lower = (req.name or "").lower()
    mime = (req.mime or "").lower().split(";")[0].strip()
    raw_b64 = req.data_b64.split(",", 1)[1] if "," in req.data_b64 else req.data_b64
    try:
        raw_bytes = base64.b64decode(raw_b64)
    except Exception:
        raise HTTPException(status_code=400, detail="Archivo no válido o vacío.")

    if name_lower.endswith(".docx") or "wordprocessingml" in mime:
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                xml_data = zf.read("word/document.xml")
            root = ET.fromstring(xml_data)
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            paras = ["".join(t.text for t in p.findall(".//w:t", ns) if t.text) for p in root.findall(".//w:p", ns)]
            txt = "\n\n".join(p.strip() for p in paras if p.strip()).strip()
            if txt:
                return {"text": txt, "name": req.name}
        except Exception:
            pass
        raise HTTPException(status_code=400, detail="No se pudo leer el contenido de este DOCX.")

    if mime.startswith("text/") or name_lower.endswith((".txt", ".md", ".csv", ".json", ".rtf")):
        txt = raw_bytes.decode("utf-8", errors="replace").strip()
        if not txt:
            raise HTTPException(status_code=400, detail="El archivo de texto está vacío.")
        return {"text": txt, "name": req.name}

    if name_lower.endswith(".pdf") or mime == "application/pdf":
        # 1. Intentar pypdf si está disponible en el entorno
        try:
            import pypdf  # type: ignore
            reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
            pages_txt = [(pg.extract_text() or "").strip() for pg in reader.pages]
            joined = "\n\n".join(p for p in pages_txt if p).strip()
            if len(joined) > 20:
                return {"text": joined, "name": req.name}
        except Exception:
            pass

        # 2. Respaldo multimodal con Gemini para PDFs complejos o escaneados
        api_key = _get_api_key()
        model = _resolve_model(None)
        clean_b64 = base64.b64encode(raw_bytes).decode("ascii")
        timeout = httpx.Timeout(connect=10.0, read=60.0, write=20.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await _post_gemini_json(
                client,
                model,
                api_key,
                {
                    "contents": [{
                        "role": "user",
                        "parts": [
                            {"inlineData": {"mimeType": "application/pdf", "data": clean_b64}},
                            {"text": "Extrae TODO el texto legible de este PDF tal cual está escrito (en párrafos ordenados), sin resumir y sin añadir comentarios ni encabezados tuyos."},
                        ],
                    }],
                    "generationConfig": {"temperature": 0.1},
                },
                pace_seconds=0.0,
            )
        if resp.status_code == 200:
            out_txt = resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "").strip()
            if out_txt:
                return {"text": out_txt, "name": req.name}
        raise HTTPException(status_code=502, detail="No se pudo extraer texto de este PDF.")

    raise HTTPException(status_code=400, detail="Formato no compatible. Sube PDF, DOCX o TXT.")


@app.post("/api/detect")
async def detect_ai(req: DetectRequest) -> dict:
    if _word_count(req.text) > DETECTOR_MAX_WORDS:
        raise HTTPException(
            status_code=400,
            detail=f"El detector admite como máximo {DETECTOR_MAX_WORDS} palabras.",
        )
    return analyze_ai_signals(req.text)


@app.post("/api/humanize")
async def humanize_stream(req: HumanizeRequest) -> StreamingResponse:
    if _word_count(req.text) > HUMANIZER_MAX_WORDS:
        raise HTTPException(
            status_code=400,
            detail=f"El humanizador admite como máximo {HUMANIZER_MAX_WORDS} palabras.",
        )
    if req.tone not in TONE_INSTRUCTIONS:
        req.tone = "casual"
    req.target_ai_pct = max(0, min(70, req.target_ai_pct))
    req.imperfection_level = max(0, min(3, req.imperfection_level))
    if req.min_words is not None:
        req.min_words = None if req.min_words <= 0 else min(HUMANIZER_MAX_WORDS, req.min_words)
    if req.max_words is not None:
        req.max_words = None if req.max_words <= 0 else min(HUMANIZER_MAX_WORDS, req.max_words)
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
    req.num_pages = max(1, min(MAX_SLIDES, req.num_pages or 1))
    if req.min_words_per_slide is not None:
        if req.min_words_per_slide <= 0:
            req.min_words_per_slide = None
        elif req.standard != "oral":
            req.min_words_per_slide = min(MAX_SLIDE_WORDS, req.min_words_per_slide)
    if req.max_words_per_slide is not None:
        if req.max_words_per_slide <= 0:
            req.max_words_per_slide = None
        elif req.standard != "oral":
            req.max_words_per_slide = min(MAX_SLIDE_WORDS, req.max_words_per_slide)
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
            r = await _post_gemini_json(
                client,
                model,
                api_key,
                {
                    "systemInstruction": {"parts": [{"text": prompt_sys}]},
                    "contents": [{"role": "user", "parts": [{"text": prompt_user}]}],
                    "generationConfig": {"temperature": 0.7},
                },
                pace_seconds=0.0,
            )
            if r.status_code == 200:
                txt = r.json().get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "").strip()
                if txt:
                    visual_prompt = txt.strip('" ')
        except Exception:
            pass

        # 2. Intentar generación nativa en Gemini Image (sin reintentos largos si no hay cuota gratuita)
        for img_model in ("gemini-3.1-flash-image", "gemini-3.1-flash-lite-image", "gemini-2.5-flash-image"):
            try:
                ir = await client.post(
                    f"{GEMINI_API_BASE}/models/{img_model}:generateContent",
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    json={
                        "contents": [{"parts": [{"text": visual_prompt}]}],
                        "generationConfig": {"responseModalities": ["IMAGE"]},
                    },
                    timeout=16.0,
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

        # 3. Búsqueda gratuita de foto real en Wikimedia Commons + Pollinations 16:9
        _stop = {"de", "del", "la", "las", "el", "los", "y", "e", "o", "en", "al", "con", "por", "para", "un", "una", "sobre", "the", "of", "and", "to", "in", "a", "an", "estilo"}
        topic_tokens = [w for w in re.findall(r"[A-Za-zÀ-ÿ0-9]+", f"{req.topic} {req.title}") if w.lower() not in _stop and len(w) > 2]
        prompt_tokens = [w for w in re.findall(r"[A-Za-z0-9]+", visual_prompt) if w.lower() not in _stop and len(w) > 3]
        for cand_q in (" ".join(topic_tokens[:4]).strip(), " ".join(prompt_tokens[:4]).strip()):
            if not cand_q:
                continue
            try:
                wm_url = (
                    f"https://commons.wikimedia.org/w/api.php?action=query&generator=search"
                    f"&gsrsearch={quote(cand_q)}&gsrnamespace=6&gsrlimit=6&prop=imageinfo"
                    f"&iiprop=url|mime&iiurlwidth=1280&format=json&origin=*"
                )
                wmr = await client.get(wm_url, headers={"User-Agent": "EstudioTexto/1.0 (contact@example.com)"}, timeout=8.0)
                if wmr.status_code == 200:
                    pages = list((wmr.json().get("query", {}).get("pages") or {}).values())
                    for pg in pages:
                        info = (pg.get("imageinfo") or [{}])[0]
                        mime = (info.get("mime") or "").lower()
                        thumb_url = info.get("thumburl") or info.get("url") or ""
                        if thumb_url and mime in {"image/jpeg", "image/png", "image/webp"}:
                            img_r = await client.get(thumb_url, headers={"User-Agent": "EstudioTexto/1.0"}, timeout=10.0)
                            if img_r.status_code == 200 and len(img_r.content) > 3000:
                                b64_wm = base64.b64encode(img_r.content).decode("ascii")
                                out_mime = img_r.headers.get("content-type", mime).split(";")[0].strip()
                                return {
                                    "image_data_url": f"data:{out_mime};base64,{b64_wm}",
                                    "prompt": visual_prompt,
                                    "mime": out_mime,
                                }
            except Exception:
                pass

        encoded = quote(visual_prompt, safe="")
        poll_url = f"https://image.pollinations.ai/prompt/{encoded}?width=1024&height=576&nologo=true&seed={seed}"
        try:
            pr = await client.get(
                poll_url,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=14.0,
            )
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

        # 4. Último respaldo: ilustración vectorial editorial limpia generada por Gemini
        svg_sys = (
            "Generate a subtle modern editorial background illustration SVG (viewBox='0 0 1024 576', width='1024', height='576') "
            "using soft gradients and clean abstract architectural shapes matching the presentation theme. "
            "Do NOT draw generic mountain/sun placeholder icons, cartoon stick figures, or text inside the SVG. "
            "Return ONLY the raw <svg ...>...</svg> markup."
        )
        try:
            sr = await _post_gemini_json(
                client,
                model,
                api_key,
                {
                    "systemInstruction": {"parts": [{"text": svg_sys}]},
                    "contents": [{"role": "user", "parts": [{"text": visual_prompt}]}],
                    "generationConfig": {"temperature": 0.6},
                },
                pace_seconds=0.0,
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

    # 5. Garantía 100% sin fallo: arte geométrico minimalista estilo Canva (nunca icono genérico)
    palettes = [
        ("#0f172a", "#1e293b", "#38bdf8"),
        ("#1c1917", "#292524", "#f59e0b"),
        ("#132a1e", "#1e3f2d", "#34d399"),
        ("#1e1b4b", "#312e81", "#a78bfa"),
    ]
    c_bg, c_mid, c_acc = palettes[seed % len(palettes)]
    svg_fallback = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 576" width="1024" height="576">'
        f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="{c_mid}"/><stop offset="100%" stop-color="{c_bg}"/></linearGradient></defs>'
        f'<rect width="1024" height="576" fill="url(#g)"/>'
        f'<circle cx="790" cy="140" r="240" fill="{c_acc}" fill-opacity="0.18"/>'
        f'<circle cx="240" cy="460" r="210" fill="{c_acc}" fill-opacity="0.12"/>'
        f'<circle cx="790" cy="140" r="145" fill="none" stroke="{c_acc}" stroke-opacity="0.35" stroke-width="2"/>'
        f'<rect x="170" y="135" width="320" height="306" rx="28" fill="{c_acc}" fill-opacity="0.09" stroke="{c_acc}" stroke-opacity="0.28" stroke-width="2"/>'
        f'<rect x="530" y="185" width="320" height="206" rx="28" fill="#ffffff" fill-opacity="0.06" stroke="#ffffff" stroke-opacity="0.18" stroke-width="2"/>'
        f'</svg>'
    )
    b64_fb = base64.b64encode(svg_fallback.encode("utf-8")).decode("ascii")
    return {
        "image_data_url": f"data:image/svg+xml;base64,{b64_fb}",
        "prompt": visual_prompt,
        "mime": "image/svg+xml",
    }


# ---------------------------------------------------------------------------
# Analizador de ejemplo de Canva (PDF, capturas, PPTX, texto o enlace)
# ---------------------------------------------------------------------------
def _file_to_gemini_parts(f: UploadedFilePayload, prefix_label: str) -> list[dict]:
    """Convierte PDF, imágenes, PPTX, DOCX o texto plano en parts válidos para Gemini."""
    name_lower = (f.name or "").lower()
    mime = (f.mime or "").lower().split(";")[0].strip()

    if not f.data_b64:
        return []

    raw_b64 = f.data_b64.split(",", 1)[1] if "," in f.data_b64 else f.data_b64
    try:
        raw_bytes = base64.b64decode(raw_b64)
    except Exception:
        return []

    # 1. PowerPoint (.pptx exportado desde Canva) -> extraer colores reales y texto diapositiva por diapositiva
    if name_lower.endswith(".pptx") or "presentationml" in mime:
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                hex_colors: list[str] = []
                for theme_name in [n for n in zf.namelist() if re.match(r"ppt/theme/theme\d+\.xml$", n)][:2]:
                    t_raw = zf.read(theme_name).decode("utf-8", errors="ignore")
                    for c_val in re.findall(r'val=["\']([0-9a-fA-F]{6})["\']', t_raw):
                        hx = f"#{c_val.lower()}"
                        if hx not in hex_colors:
                            hex_colors.append(hx)
                slide_names = [n for n in zf.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)]
                slide_names.sort(key=lambda s: int(re.search(r"(\d+)", s).group(1)))
                slides_txt: list[str] = []
                ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
                for idx, sname in enumerate(slide_names, start=1):
                    s_bytes = zf.read(sname)
                    root = ET.fromstring(s_bytes)
                    for clr in root.findall(".//a:srgbClr", ns):
                        cv = (clr.attrib.get("val") or "").strip()
                        if re.match(r"^[0-9a-fA-F]{6}$", cv):
                            hx = f"#{cv.lower()}"
                            if hx not in hex_colors:
                                hex_colors.append(hx)
                    texts = [t.text.strip() for t in root.findall(".//a:t", ns) if t.text and t.text.strip()]
                    if texts:
                        slides_txt.append(f"Diapositiva {idx}: " + " | ".join(texts))
                color_line = f"Colores hex detectados en este Canva: {', '.join(hex_colors[:10])}\n" if hex_colors else ""
                extracted = "\n".join(slides_txt).strip()
                if extracted or color_line:
                    return [{"text": f"[{prefix_label} (PPTX): {f.name}]\n{color_line}{extracted[:45000]}"}]
        except Exception:
            pass

    # 2. Word (.docx) -> extraer texto de word/document.xml con stdlib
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

    # 3. Texto plano / Markdown / CSV / JSON
    if mime.startswith("text/") or name_lower.endswith((".txt", ".md", ".csv", ".json", ".rtf")):
        txt = raw_bytes.decode("utf-8", errors="replace").strip()
        if txt:
            return [{"text": f"[{prefix_label}: {f.name}]\n{txt[:45000]}"}]

    # 4. PDF e Imágenes nativas soportadas por Gemini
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

    fallback_txt = raw_bytes.decode("utf-8", errors="ignore").strip()
    if fallback_txt:
        return [{"text": f"[{prefix_label}: {f.name}]\n{fallback_txt[:30000]}"}]
    return []


async def _fetch_canva_url_preview(url: str) -> tuple[str, str]:
    """Intenta leer metadatos públicos de un enlace de Canva; devuelve (texto, aviso)."""
    from html import unescape as html_unescape

    clean_url = url.strip()
    if not clean_url:
        return "", ""
    if not re.match(r"^https?://", clean_url, re.IGNORECASE):
        clean_url = f"https://{clean_url}"

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36",
        "Accept-Language": "es-ES,es;q=0.9,en;q=0.8",
    }
    try:
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
            resp = await client.get(clean_url, headers=headers)
        if resp.status_code >= 400:
            return "", (
                f"No se pudo abrir el enlace ({resp.status_code}). Canva protege las presentaciones con JavaScript o privacidad; "
                "descárgala en PDF desde Canva o sube capturas para analizar todas las diapositivas."
            )
        html_raw = resp.text[:150000]
        lower = html_raw.lower()
        if any(marker in lower for marker in ("just a moment", "cf-browser-verification", "enable javascript", "captcha")):
            return "", (
                "Canva bloqueó la lectura automática del enlace (verificación del navegador). "
                "Descarga el Canva como PDF o sube capturas de pantalla para analizarlo por completo."
            )
        title_m = re.search(r"<title[^>]*>(.*?)</title>", html_raw, re.IGNORECASE | re.DOTALL)
        desc_m = re.search(
            r'<meta[^>]+(?:name=["\']description["\']|property=["\']og:description["\'])[^>]+content=["\']([^"\']+)["\']',
            html_raw,
            re.IGNORECASE,
        )
        og_title_m = re.search(
            r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']',
            html_raw,
            re.IGNORECASE,
        )
        pieces: list[str] = []
        if og_title_m:
            pieces.append(f"Título del Canva: {html_unescape(og_title_m.group(1).strip())}")
        elif title_m:
            t_txt = re.sub(r"\s+", " ", html_unescape(title_m.group(1))).strip()
            if t_txt and "canva" not in t_txt.lower():
                pieces.append(f"Título: {t_txt}")
        if desc_m:
            pieces.append(f"Descripción: {html_unescape(desc_m.group(1).strip())}")

        body_clean = re.sub(r"<(script|style|noscript)[^>]*>[\s\S]*?</\1>", " ", html_raw, flags=re.IGNORECASE)
        body_clean = re.sub(r"<[^>]+>", " ", body_clean)
        body_clean = re.sub(r"\s+", " ", html_unescape(body_clean)).strip()
        if body_clean and len(body_clean) > 60 and "canva.com" in clean_url.lower():
            # Evitar ruido genérico si es solo el shell de login de Canva
            if "iniciar sesión" not in body_clean.lower() and "log in" not in body_clean.lower():
                pieces.append(f"Texto visible: {body_clean[:6000]}")
        elif body_clean and "canva.com" not in clean_url.lower():
            pieces.append(f"Texto visible: {body_clean[:6000]}")

        if not pieces:
            return "", (
                "El enlace de Canva no expone el texto ni el diseño de las diapositivas en HTML estático. "
                "En Canva ve a Compartir -> Descargar -> PDF estándar y súbelo aquí (o sube capturas)."
            )
        return "\n".join(pieces), "Nota: un enlace de Canva solo muestra metadatos básicos; para analizar cada diapositiva al detalle, sube también el PDF o capturas."
    except Exception:
        return "", (
            "No se pudo conectar con ese enlace de Canva. "
            "Sube el PDF exportado desde Canva o capturas de sus diapositivas para analizarlo."
        )


@app.post("/api/canva/analyze")
async def analyze_canva_example(req: CanvaAnalyzeRequest) -> dict:
    if not req.files and not req.canva_url.strip() and not req.pasted_text.strip():
        raise HTTPException(status_code=400, detail="Sube el PDF o capturas de tu Canva, o pega el texto/enlace de tu presentación.")

    url_text = ""
    url_warning = ""
    if req.canva_url.strip():
        url_text, url_warning = await _fetch_canva_url_preview(req.canva_url)
        if not url_text and not req.files and not req.pasted_text.strip():
            raise HTTPException(status_code=400, detail=url_warning or "No se pudo leer el enlace de Canva.")

    api_key = _get_api_key()
    model = _resolve_model(None)

    parts: list[dict] = []
    for f in req.files[:8]:
        parts.extend(_file_to_gemini_parts(f, "PRESENTACIÓN CANVA DE EJEMPLO"))
    if req.pasted_text.strip():
        parts.append({"text": f"[CONTENIDO PEGADO DEL CANVA]\n{req.pasted_text.strip()[:25000]}"})
    if url_text:
        parts.append({"text": f"[INFORMACIÓN EXTRAÍDA DEL ENLACE ({req.canva_url.strip()})]\n{url_text}"})
    if req.personalization.strip():
        parts.append({"text": f"[PERSONALIZACIÓN QUE QUIERE EL USUARIO]\n{req.personalization.strip()}"})

    sys_prompt = """Eres un director de arte experto en Canva y diseñador editorial generativo.
Analiza a fondo la presentación de Canva proporcionada (sus PDFs, capturas reales, diapositivas PPTX o descripción) y, teniendo en cuenta cualquier preferencia de personalización del usuario, genera un SISTEMA DE DISEÑO VISUAL REALISTA, ESPECÍFICO Y PERSONALIZADO listo para replicarse en un editor 16:9.

Devuelve ÚNICAMENTE un JSON válido con estas claves exactas:
{
  "style_summary": "Diagnóstico específico en 2-3 frases del estilo, ritmo y personalidad visual de este Canva.",
  "visual_theme": "Descripción concreta de colores, jerarquía visual, uso de espacio en blanco, bordes y tarjetas.",
  "personalized_feedback": "Recomendación específica y personalizada para mejorar o adaptar este estilo a lo que pide el usuario.",
  "palette": {
    "bg": "#hex color real dominante de fondo (ej. #0f172a o #f7f3eb)",
    "surface": "#hex color real de tarjetas o cajas sobre el fondo",
    "text": "#hex color principal de lectura con alto contraste respecto a bg/surface",
    "muted": "#hex color secundario para subtítulos",
    "accent": "#hex color llamativo para botones, badges o cifras grandes"
  },
  "typography": {
    "heading_font": "Una de estas fuentes reales: Plus Jakarta Sans | Playfair Display | Space Grotesk | Montserrat | Lora",
    "body_font": "Una de estas fuentes reales: Plus Jakarta Sans | Inter | Lora",
    "preset": "una clave exacta entre: modern | editorial | bold | minimal"
  },
  "design_dna": {
    "density": "minimalista | equilibrada | informativa",
    "layout_sequence": ["cover", "cards", "two-col", "big-stat", "split-image"]
  },
  "slide_structure": ["Pág 1: tipo de composición, jerarquía y propósito", "Pág 2: ..."],
  "tone_and_writing": "Cómo están redactados los títulos, subtítulos y cuerpo.",
  "detected_pages": entero o null,
  "suggested_min_words": entero o null,
  "suggested_max_words": entero o null,
  "prompt_blueprint": "Instrucciones concretas y accionables para recrear exactamente este diseño y estructura en el editor Canva."
}"""

    parts.append({"text": "Analiza este Canva en detalle, extrae colores hex exactos, fuentes y secuencia de layouts y devuelve el JSON."})

    timeout = httpx.Timeout(connect=10.0, read=90.0, write=30.0, pool=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await _post_gemini_json(
            client,
            model,
            api_key,
            {
                "systemInstruction": {"parts": [{"text": sys_prompt}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {
                    "temperature": 0.25,
                    "responseMimeType": "application/json",
                },
            },
            pace_seconds=0.0,
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Error analizando el Canva ({resp.status_code}): {resp.text[:250]}")

    raw_json = resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "{}")
    try:
        parsed = json.loads(raw_json)
    except Exception:
        m = re.search(r"\{.*\}", raw_json, re.DOTALL)
        parsed = json.loads(m.group(0)) if m else {"style_summary": raw_json, "slide_structure": [], "prompt_blueprint": raw_json}

    if url_warning:
        parsed["warning"] = url_warning

    # Garantizar estructura completa de palette/typography/design_dna para el editor visual
    raw_pal = parsed.get("palette") if isinstance(parsed.get("palette"), dict) else {}
    parsed["palette"] = {
        "bg": raw_pal.get("bg") or "#0f172a",
        "surface": raw_pal.get("surface") or "#1e293b",
        "text": raw_pal.get("text") or "#f8fafc",
        "muted": raw_pal.get("muted") or "#cbd5e1",
        "accent": raw_pal.get("accent") or "#38bdf8",
    }
    raw_typo = parsed.get("typography") if isinstance(parsed.get("typography"), dict) else {}
    parsed["typography"] = {
        "heading_font": raw_typo.get("heading_font") or "Plus Jakarta Sans",
        "body_font": raw_typo.get("body_font") or "Plus Jakarta Sans",
        "preset": raw_typo.get("preset") or "modern",
    }
    raw_dna = parsed.get("design_dna") if isinstance(parsed.get("design_dna"), dict) else {}
    parsed["design_dna"] = {
        "density": raw_dna.get("density") or "equilibrada",
        "layout_sequence": raw_dna.get("layout_sequence") or ["cover", "cards", "two-col", "big-stat"],
    }
    return parsed


# ---------------------------------------------------------------------------
# Chatbot asistente dentro de Presentaciones (cambiar formato, tono, páginas...)
# ---------------------------------------------------------------------------
class PresentationChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    history: list[dict] = Field(default_factory=list)
    topic: str = Field(default="")
    num_pages: int | None = None
    standard: str = Field(default="estandar")
    custom_standard: str = Field(default="")
    audience_level: str = Field(default="")
    author_name: str = Field(default="")
    requirements: str = Field(default="")
    min_words_per_slide: int | None = None
    max_words_per_slide: int | None = None
    canva_example_analysis: str = Field(default="")
    visual_theme: dict | None = None
    info_files: list[UploadedFilePayload] = Field(default_factory=list)
    base_files: list[UploadedFilePayload] = Field(default_factory=list)
    canva_example_files: list[UploadedFilePayload] = Field(default_factory=list)
    slides: list[dict] = Field(default_factory=list)
    oral_text: str = Field(default="")
    include_notes: bool = Field(default=False)
    include_canva_tips: bool = Field(default=True)
    humanize_copy: bool = Field(default=True)


@app.post("/api/presentation/chat")
async def presentation_chat_endpoint(req: PresentationChatRequest) -> dict:
    api_key = _get_api_key()
    model = _resolve_model(None)

    current_slides_txt = ""
    if req.slides:
        parts_s = []
        for s in req.slides:
            parts_s.append(
                f"Página {s.get('page')}: {s.get('title', '')}\n"
                f"Subtítulo: {s.get('subtitle', '')}\n"
                f"Texto Canva: {s.get('canva_text', '')}\n"
                f"Guion: {s.get('speaker_notes', '')}\n"
                f"Diseño Canva: {s.get('canva_design', '')}"
            )
        current_slides_txt = "\n\n---\n\n".join(parts_s)
    elif req.oral_text.strip():
        current_slides_txt = f"[MODO TEXTO ORAL ACTUAL]\n{req.oral_text.strip()}"
    else:
        current_slides_txt = "(Aún no hay diapositivas generadas; puedes crearlas o preguntar primero si te faltan datos.)"

    hist_lines: list[str] = []
    for h in req.history[-10:]:
        role_label = "Usuario" if h.get("role") == "user" else "Asistente"
        txt = str(h.get("content", "")).strip()
        if txt:
            hist_lines.append(f"{role_label}: {txt[:800]}")
    hist_block = "\n".join(hist_lines)

    human_rule_line = (
        '4. Mantén tono humano sin clichés de IA ("cabe destacar", "en conclusión", "fundamental", "crucial", "panorama", "entramado", "potenciar", "en el vertiginoso mundo actual", "guiones largos —").'
        if req.humanize_copy
        else "4. Redacta de forma directa, clara y estándar sin aplicar estilos de humanización anti-detección."
    )

    sys_prompt = f"""Eres un asistente experto en presentaciones de Canva integrado justo al lado del editor visual 16:9 del usuario.
Tienes acceso completo a TODO lo que el usuario ha puesto en la configuración de la presentación (tema, tipo, estándar personalizado, número de páginas, mínimo y máximo de palabras, curso/público, requisitos, archivos, el tema visual actual y todas las diapositivas del editor).

REGLAS IMPORTANTES:
1. Lee y respeta SIEMPRE todos los parámetros configurados (incluido el mínimo y máximo de palabras por página, número de páginas, público, requisitos y si humanizar texto está activo o desactivado).
2. SI TIENES DUDAS o ves datos incompletos o contradictorios (por ejemplo: falta el tema, falta saber el curso/enfoque, mínimo de palabras > máximo de palabras, el usuario pide revisar sus ajustes antes de generar, o no queda claro cómo aplicar un requisito o archivo), pon "action": "ask_questions", resume brevemente qué ajustes has leído y haz 1 a 4 preguntas concretas en "reply" y en "questions".
3. Si el usuario pide crear su propio Canva desde cero, cambiar formato, estilo, colores, tipografía, diseño de páginas ("pon tarjetas", "pon dato grande", "cambia a fondo oscuro", etc.), ajustar longitud, añadir/quitar páginas, traducir o pasar a texto oral, pon "action": "update_slides" (o "update_oral") y devuelve TODOS los bloques actualizados con "layout", "kicker" y opcionalmente "theme" con colores hex reales y "font_preset" (`modern` | `editorial` | `bold` | `minimal`). Si solo conversa, pon "action": "reply_only".
{human_rule_line}
5. Respeta si include_notes es true/false (a menos que el usuario te pida explícitamente añadir o quitar el guion de lo que decir).

Devuelve ÚNICAMENTE un JSON válido con esta estructura exacta:
{{
  "reply": "Mensaje corto, cercano y claro en español explicando qué has leído/cambiado o planteando tus dudas.",
  "action": "ask_questions | update_slides | update_oral | reply_only",
  "questions": ["Pregunta concreta 1 si tienes dudas", "Pregunta 2 (vacío [] si no hay dudas)"],
  "theme": {{
    "bg": "#hex fondo o null si no cambia",
    "surface": "#hex tarjetas o null",
    "text": "#hex texto principal o null",
    "accent": "#hex color acento o null",
    "font_preset": "modern | editorial | bold | minimal"
  }},
  "slides": [
    {{
      "page": 1,
      "title": "Título corto",
      "subtitle": "Subtítulo breve o cadena vacía",
      "layout": "cover | cards | two-col | big-stat | split-image | clean-text",
      "kicker": "Etiqueta superior breve o dato grande si layout es big-stat (ej. 47%)",
      "canva_text": "Texto listo para copiar en Canva (máx {MAX_SLIDE_WORDS} palabras)",
      "speaker_notes": "Guion hablado si corresponde o cadena vacía",
      "canva_design": "Sugerencia de plantilla Canva y búsqueda si corresponde o cadena vacía"
    }}
  ],
  "oral_text": "Cadena vacía salvo si action es update_oral",
  "updated_num_pages": entero o null
}}"""

    info_names = ", ".join(f.name for f in req.info_files[:5]) or "(ninguno)"
    base_names = ", ".join(f.name for f in req.base_files[:5]) or "(ninguno)"
    canva_names = ", ".join(f.name for f in req.canva_example_files[:6]) or "(ninguno)"

    ctx_prompt = (
        f"CONFIGURACIÓN COMPLETA QUE HA PUESTO EL USUARIO EN LA PRESENTACIÓN:\n"
        f"- Tema: {req.topic or '(no especificado)'}\n"
        f"- Tipo elegido: {req.standard}\n"
        f"- Descripción personalizada: {req.custom_standard or '(ninguna)'}\n"
        f"- Número de páginas puesto: {req.num_pages if req.num_pages is not None else '(sin especificar)'}\n"
        f"- Mínimo de palabras por página: {req.min_words_per_slide if req.min_words_per_slide is not None else '(no indicado)'}\n"
        f"- Máximo de palabras por página: {req.max_words_per_slide if req.max_words_per_slide is not None else '(no indicado)'}\n"
        f"- Público/curso: {req.audience_level or '(no indicado)'}\n"
        f"- Nombre del autor: {req.author_name or '(no indicado)'}\n"
        f"- Requisitos/rúbrica: {req.requirements or '(ninguno)'}\n"
        f"- Archivos para sacar información: {info_names}\n"
        f"- Archivos para basarse: {base_names}\n"
        f"- Archivos Canva de ejemplo: {canva_names}\n"
        f"- Guía de Canva ejemplo: {req.canva_example_analysis or '(ninguna)'}\n"
        f"- Qué decir por diapositiva (include_notes): {'ON' if req.include_notes else 'OFF'}\n"
        f"- Sugerir diseño Canva (include_canva_tips): {'ON' if req.include_canva_tips else 'OFF'}\n"
        f"- Humanizar texto (humanize_copy): {'ON' if req.humanize_copy else 'OFF'}\n\n"
        f"ESTADO ACTUAL DE LA PRESENTACIÓN:\n{current_slides_txt[:22000]}\n\n"
        + (f"HISTORIAL RECIENTE DEL CHAT:\n{hist_block}\n\n" if hist_block else "")
        + f"MENSAJE ACTUAL DEL USUARIO:\n{req.message.strip()}"
    )

    chat_parts: list[dict] = []
    for f in req.info_files[:5]:
        chat_parts.extend(_file_to_gemini_parts(f, "ARCHIVO PARA SACAR INFORMACIÓN"))
    for f in req.base_files[:5]:
        chat_parts.extend(_file_to_gemini_parts(f, "ARCHIVO PARA BASARSE"))
    for f in req.canva_example_files[:6]:
        chat_parts.extend(_file_to_gemini_parts(f, "CANVA DE EJEMPLO"))
    chat_parts.append({"text": ctx_prompt})

    timeout = httpx.Timeout(connect=10.0, read=90.0, write=30.0, pool=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await _post_gemini_json(
            client,
            model,
            api_key,
            {
                "systemInstruction": {"parts": [{"text": sys_prompt}]},
                "contents": [{"role": "user", "parts": chat_parts}],
                "generationConfig": {
                    "temperature": 0.72 if req.humanize_copy else 0.45,
                    "responseMimeType": "application/json",
                },
            },
            pace_seconds=0.0,
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Error en el chatbot ({resp.status_code}): {resp.text[:250]}")

    raw_json = resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "{}")
    try:
        parsed = json.loads(raw_json)
    except Exception:
        m = re.search(r"\{.*\}", raw_json, re.DOTALL)
        parsed = json.loads(m.group(0)) if m else {"reply": raw_json, "action": "reply_only", "slides": [], "oral_text": ""}

    action = parsed.get("action") or "reply_only"
    rng = random.Random(101)
    protected_terms = set(re.findall(r"[a-záéíóúñü]+", f"{req.topic} {req.requirements}".lower()))

    if action == "update_slides" and isinstance(parsed.get("slides"), list):
        clean_slides: list[dict] = []
        for idx, s in enumerate(parsed["slides"][:MAX_SLIDES], start=1):
            if not isinstance(s, dict):
                continue
            title = str(s.get("title") or f"Página {idx}").strip()
            subtitle = str(s.get("subtitle") or "").strip()
            canva_text = str(s.get("canva_text") or "").strip()
            speaker_notes = str(s.get("speaker_notes") or "").strip()
            canva_design = str(s.get("canva_design") or "").strip()
            if req.humanize_copy:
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
                        seed=idx + 31,
                    )
            if canva_text:
                canva_text = _cap_words(canva_text, MAX_SLIDE_WORDS)
            raw_layout = str(s.get("layout") or "").strip().lower()
            layout = raw_layout if raw_layout in _VALID_LAYOUTS else ("cover" if idx == 1 else "cards")
            kicker = str(s.get("kicker") or "").strip()
            clean_slides.append({
                "page": int(s.get("page") or idx),
                "title": _normalize_valencian_possessives(title),
                "subtitle": _normalize_valencian_possessives(subtitle),
                "layout": layout,
                "kicker": _normalize_valencian_possessives(kicker),
                "palette": s.get("palette") if isinstance(s.get("palette"), dict) else None,
                "canva_text": _normalize_valencian_possessives(canva_text),
                "speaker_notes": _normalize_valencian_possessives(speaker_notes),
                "canva_design": canva_design,
            })
        parsed["slides"] = clean_slides
        parsed["updated_num_pages"] = len(clean_slides)
    elif action == "update_oral" and parsed.get("oral_text"):
        oral = str(parsed["oral_text"]).strip()
        if req.humanize_copy:
            oral = postprocess_text(
                oral,
                imperfection_level=1,
                break_symmetry=True,
                remove_robotic_words=True,
                professor_requirements=f"{req.topic} {req.requirements}",
                target_ai_pct=10,
                seed=random.randint(1, 999999),
            )
        parsed["oral_text"] = oral
        parsed["after"] = analyze_ai_signals(oral)

    return parsed


class TtsRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=6000)
    voice: str = Field("Kore", max_length=40)
    style: str = Field("natural, clear and engaging student presentation tone", max_length=180)


@app.post("/api/tts")
async def generate_tts(req: TtsRequest) -> dict:
    """Genera audio hablado (WAV) usando Gemini 3.8 TTS a partir del guion o discurso oral."""
    api_key = _get_api_key()
    clean_text = _normalize_valencian_possessives(req.text.strip())[:4500]
    if not clean_text:
        raise HTTPException(status_code=400, detail="Escribe texto o notas para generar audio.")

    allowed_voices = {"Kore", "Puck", "Charon", "Aoede", "Fenrir", "Zephyr", "Leda", "Orus"}
    voice_name = req.voice.strip() if req.voice.strip() in allowed_voices else "Kore"
    style_note = (req.style or "natural, clear and engaging").strip()[:160]

    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    timeout = httpx.Timeout(connect=10.0, read=60.0, write=15.0, pool=10.0)
    last_err = ""

    async with httpx.AsyncClient(timeout=timeout) as client:
        for tts_model in ("gemini-3.8-flash-lite-tts", "gemini-3.8-flash-tts"):
            payload = {
                "model": tts_model,
                "input": [{
                    "type": "user_input",
                    "content": [{
                        "type": "text",
                        "text": clean_text,
                        "annotations": [{
                            "type": "speech_metadata",
                            "style": style_note,
                        }],
                    }],
                }],
                "response_format": {"type": "audio"},
                "generation_config": {
                    "speech_config": [{"voice": voice_name}],
                },
            }
            resp = await client.post(f"{GEMINI_API_BASE}/interactions", json=payload, headers=headers)
            if resp.status_code == 200:
                data = resp.json()
                for step in reversed(data.get("steps", [])):
                    if step.get("type") == "model_output":
                        for item in reversed(step.get("content", [])):
                            if item.get("type") == "audio" and item.get("data"):
                                return {
                                    "audio_b64": item["data"],
                                    "mime_type": item.get("mime_type") or "audio/wav",
                                    "model": tts_model,
                                    "voice": voice_name,
                                }
                last_err = "Respuesta de Gemini TTS sin bloque de audio."
            else:
                last_err = f"HTTP {resp.status_code}: {resp.text[:220]}"
                if resp.status_code not in (404, 429, 503):
                    break

    raise HTTPException(status_code=502, detail=last_err or "No se pudo generar el audio con Gemini TTS.")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    host = "0.0.0.0" if os.getenv("PORT") else "127.0.0.1"
    uvicorn.run(app, host=host, port=port)
