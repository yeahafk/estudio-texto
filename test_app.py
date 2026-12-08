"""End-to-end + unit tests for Humanizador IA Pro (2-pass Qwen3 + Python post-processing)."""

from __future__ import annotations

import base64
import json
import threading
import time
import unittest

import httpx
import uvicorn

from main import (
    _cap_words,
    _word_count,
    analyze_ai_signals,
    app,
    parse_presentation_slides,
    postprocess_text,
)


class TestHumanizadorPro(unittest.TestCase):
    def test_symmetry_breaker_and_imperfection_levels(self) -> None:
        # 6 frases seguidas casi idénticas (8-9 palabras cada una -> CV muy bajo)
        uniform_text = (
            "Los sistemas modernos procesan datos de forma bastante rápida. "
            "Las empresas actuales buscan herramientas para mejorar sus ventas. "
            "Muchos equipos remotos necesitan plataformas con buena comunicación diaria. "
            "El trabajo digital ofrece ventajas claras para los empleados. "
            "Asimismo, resulta fundamental cuidar el impacto en el entorno. "
            "En conclusión, estos cambios marcan un panorama muy crucial."
        )
        before = analyze_ai_signals(uniform_text)
        self.assertLess(before["burstiness_cv"], 0.30)
        self.assertGreater(before["ai_probability"], 60)

        p1 = postprocess_text(uniform_text, imperfection_level=1, break_symmetry=True, remove_robotic_words=True, seed=7)
        after = analyze_ai_signals(p1)
        print("\n[Unit CV Booster] Before:", before, "\n[Unit CV Booster] After:", after)
        self.assertGreater(after["burstiness_cv"], 0.65)
        self.assertLess(after["ai_probability"], 15)
        self.assertEqual(after["cliches_found"], [])

        p2 = postprocess_text(
            "Además, el sistema está funcionando aún más rápido cada día; pero conviene revisar.",
            imperfection_level=2,
            break_symmetry=False,
            remove_robotic_words=False,
            seed=11,
        )
        self.assertNotIn(";", p2)

        p3 = postprocess_text(
            "¿Cómo funcionan exactamente estas aplicaciones extraordinarias hoy? El resultado sorprende bastante.",
            imperfection_level=3,
            break_symmetry=False,
            remove_robotic_words=False,
            seed=19,
        )
        self.assertNotIn("¿", p3)

        # Palabra requerida por el profesor ("entorno") no debe ser eliminada si está en professor_requirements
        p_prof = postprocess_text(
            "El entorno digital cambia rápido. Hoy todos lo usan.",
            imperfection_level=0,
            break_symmetry=False,
            remove_robotic_words=True,
            professor_requirements="Mencionar obligatoriamente el término entorno digital.",
            seed=5,
        )
        self.assertIn("entorno", p_prof.lower())

        # Escala aproximada con target_ai_pct=45 produce mayor probabilidad que target_ai_pct=10
        p_low = analyze_ai_signals(postprocess_text(uniform_text, target_ai_pct=10, seed=7))
        p_mid = analyze_ai_signals(postprocess_text(uniform_text, target_ai_pct=45, seed=7))
        self.assertLess(p_low["ai_probability"], p_mid["ai_probability"])

        # Límite de 250 palabras por diapositiva y humanize_copy=False sin humanizar
        long_slide = " ".join(["palabra"] * 270)
        capped = _cap_words(long_slide, 250)
        self.assertLessEqual(_word_count(capped), 250)

        raw_slide = (
            "===PAGINA 1===\n"
            "TITULO: Prueba directa\n"
            "SUBTITULO: Sin retoque\n"
            "TEXTO_CANVA:\n"
            "Cabe destacar que este texto — no debe humanizarse automáticamente.\n"
        )
        parsed_no_hum = parse_presentation_slides(raw_slide, humanize_copy=False)
        self.assertEqual(len(parsed_no_hum), 1)
        self.assertIn("Cabe destacar", parsed_no_hum[0]["canva_text"])
        self.assertIn("—", parsed_no_hum[0]["canva_text"])

    def test_live_two_pass_sse_under_15_and_cv_over_065(self) -> None:
        config = uvicorn.Config(app, host="127.0.0.1", port=8009, log_level="warning")
        server = uvicorn.Server(config)
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        try:
            # Esperar a que arranque uvicorn
            for _ in range(30):
                try:
                    if httpx.get("http://127.0.0.1:8009/api/status", timeout=2.0).status_code == 200:
                        break
                except Exception:
                    time.sleep(0.15)

            sample = (
                "En el vertiginoso mundo actual, la inteligencia artificial representa un punto de inflexión "
                "fascinante que está transformando profundamente el panorama laboral. Cabe destacar que esta "
                "herramienta no solo optimiza tareas repetitivas, sino que también permite potenciar la "
                "creatividad humana en el entorno digital. Asimismo, es fundamental subrayar el entramado de "
                "retos éticos que surgen debido a su impacto social. No obstante, las empresas que logren "
                "adaptarse serán testigo de un crecimiento robusto y sostenido. En conclusión, abrazar "
                "estas innovaciones resulta crucial para garantizar el éxito en última instancia."
            )

            done_payload = None
            streamed_tokens = []
            event_name = ""

            with httpx.Client(timeout=120.0) as client:
                r_idx = client.get("http://127.0.0.1:8009/")
                self.assertEqual(r_idx.status_code, 200)
                self.assertIn("Toque espontáneo", r_idx.text)
                self.assertIn("Personalizado", r_idx.text)
                self.assertIn("Lo que pide el profesor", r_idx.text)
                self.assertIn("Porcentaje de IA buscado (aprox.)", r_idx.text)
                self.assertIn("arcBefore", r_idx.text)
                self.assertIn("arcAfter", r_idx.text)
                self.assertIn("Presentaciones", r_idx.text)
                self.assertIn("Crear texto para Canva", r_idx.text)
                self.assertIn("Texto oral (en párrafos)", r_idx.text)
                self.assertIn("Generar imagen", r_idx.text)
                self.assertIn("Qué decir por diapositiva", r_idx.text)
                self.assertIn("presNotesState", r_idx.text)
                self.assertIn("minWordsInput", r_idx.text)
                self.assertIn("maxWordsInput", r_idx.text)
                self.assertIn("presMinWords", r_idx.text)
                self.assertIn("presMaxWords", r_idx.text)
                self.assertIn('id="slidesContainer" class="space-y-4"', r_idx.text)
                self.assertIn("Seguir ejemplo de Canva", r_idx.text)
                self.assertIn("Analizar mi Canva", r_idx.text)
                self.assertIn("Chatbot de presentación", r_idx.text)
                self.assertIn("presChatInput", r_idx.text)
                self.assertIn("Cargar archivo para sacar información", r_idx.text)
                self.assertIn("Cargar archivo para basarse", r_idx.text)
                self.assertIn("presHumanState", r_idx.text)
                self.assertIn("Preguntar dudas", r_idx.text)
                self.assertIn("Revisar ajustes y dudas", r_idx.text)
                self.assertIn("canvaEditorSection", r_idx.text)
                self.assertIn("canvaStage", r_idx.text)
                self.assertIn("canvaPersonalizeInput", r_idx.text)
                self.assertIn("btnApplyCanvaToEditor", r_idx.text)
                self.assertIn("Descargar PDF (16:9)", r_idx.text)
                self.assertIn("presAuthor", r_idx.text)
                self.assertIn("solveCanvaScene", r_idx.text)
                self.assertIn("applyStageScale", r_idx.text)
                self.assertIn("btnThemeToggle", r_idx.text)
                self.assertIn("rewriteFileInput", r_idx.text)
                self.assertIn("btnFloatingChatToggle", r_idx.text)
                self.assertIn("btnStudyCards", r_idx.text)
                self.assertIn("studyCardsModal", r_idx.text)
                self.assertIn("presTimerDisplay", r_idx.text)
                self.assertIn("btnPresNotesToggle", r_idx.text)
                self.assertIn("btnEdAutoLayout", r_idx.text)
                self.assertIn("rewriteDropCard", r_idx.text)
                self.assertIn("topic-starter-chip", r_idx.text)
                self.assertIn("quick-refine-btn", r_idx.text)
                self.assertIn("est_draft_v1", r_idx.text)
                self.assertIn("btnEdSpeakNotes", r_idx.text)
                self.assertIn("btnPresSpeak", r_idx.text)
                self.assertIn("generateGeminiSpeech", r_idx.text)
                self.assertIn("statLines", r_idx.text)
                self.assertNotIn("Cargar ejemplo", r_idx.text)
                self.assertNotIn('id="btnSample"', r_idx.text)
                self.assertNotIn("data-pages=\"8\"", r_idx.text)
                self.assertNotIn("Analizar lo que hay que hacer", r_idx.text)
                self.assertNotIn("<header", r_idx.text)
                self.assertLess(r_idx.text.index("</main>"), r_idx.text.index("arcBefore"))
                self.assertNotIn("qwen", r_idx.text.lower())
                self.assertNotRegex(r_idx.text.lower(), r"\bpro\b|\bultra\b")
                for icon in ("🎓", "💬", "⚡", "🧠", "✨", "📋", "📄", "🔍"):
                    self.assertNotIn(icon, r_idx.text)

                from pathlib import Path
                root = Path(__file__).resolve().parent
                self.assertTrue((root / "docs" / "index.html").exists())
                self.assertIn(".env", (root / ".gitignore").read_text(encoding="utf-8"))

                with client.stream(
                    "POST",
                    "http://127.0.0.1:8009/api/humanize",
                    json={
                        "text": sample,
                        "tone": "personalizado",
                        "custom_tone": "Como un estudiante de segundo de carrera explicando el tema claro y sin rodeos.",
                        "professor_requirements": "Incluir al menos un ejemplo práctico de oficina o clase.",
                        "target_ai_pct": 10,
                        "min_words": 70,
                        "max_words": 180,
                        "imperfection_level": 1,
                        "break_symmetry": True,
                        "remove_robotic_words": True,
                        "ultra_fast": False,
                        "seed": 42,
                    },
                ) as resp:
                    self.assertEqual(resp.status_code, 200)
                    for line in resp.iter_lines():
                        if line.startswith("event:"):
                            event_name = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            data = json.loads(line.split(":", 1)[1].strip())
                            if event_name == "token":
                                streamed_tokens.append(data["token"])
                            elif event_name == "done":
                                done_payload = data
                            elif event_name == "error":
                                self.fail(f"SSE error: {data}")

            self.assertIsNotNone(done_payload)
            final_text = done_payload["final_text"]
            after = done_payload["after"]
            print("\n[Live Qwen3 + Pass 2] Tokens streamed:", len(streamed_tokens))
            print("[Live Qwen3 + Pass 2] Final text:\n", final_text)
            print("[Live Qwen3 + Pass 2] Metrics after:", after)

            self.assertGreater(len(streamed_tokens), 2)
            self.assertGreater(len(final_text), 100)
            self.assertNotIn("<think>", final_text.lower())
            self.assertNotIn("</think>", final_text.lower())
            self.assertNotIn("—", final_text)
            self.assertGreater(after["burstiness_cv"], 0.65)
            self.assertLess(after["ai_probability"], 15)

            # Probar nueva pestaña /api/presentation (SSE optimizado para Canva)
            pres_done = None
            pres_event = ""
            with httpx.Client(timeout=120.0) as client:
                with client.stream(
                    "POST",
                    "http://127.0.0.1:8009/api/presentation",
                    json={
                        "topic": "La Revolución Industrial",
                        "num_pages": 4,
                        "standard": "estandar",
                        "audience_level": "4º ESO Historia",
                        "requirements": "Incluir máquina de vapor y condiciones obreras.",
                        "min_words_per_slide": 15,
                        "max_words_per_slide": 40,
                        "include_notes": True,
                        "include_canva_tips": True,
                        "humanize_copy": True,
                    },
                ) as p_resp:
                    self.assertEqual(p_resp.status_code, 200)
                    for line in p_resp.iter_lines():
                        if line.startswith("event:"):
                            pres_event = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            pdata = json.loads(line.split(":", 1)[1].strip())
                            if pres_event == "done":
                                pres_done = pdata
                            elif pres_event == "error":
                                self.fail(f"Presentation SSE error: {pdata}")

            self.assertIsNotNone(pres_done)
            slides = pres_done["slides"]
            print("\n[Live Canva Slides] Count:", len(slides))
            for s in slides:
                print(f"  - Pág {s['page']}: {s['title']} | Canva: {s['canva_design']}")
            self.assertGreaterEqual(len(slides), 3)
            self.assertTrue(all(s["title"] and s["canva_text"] and s["canva_design"] for s in slides))

            # Probar modo Texto oral (en párrafos humanizados, sin diapositivas)
            oral_done = None
            oral_event = ""
            with httpx.Client(timeout=120.0) as client:
                with client.stream(
                    "POST",
                    "http://127.0.0.1:8009/api/presentation",
                    json={
                        "topic": "La Revolución Industrial",
                        "standard": "oral",
                        "audience_level": "4º ESO Historia",
                        "requirements": "Incluir máquina de vapor y condiciones obreras.",
                        "min_words_per_slide": 120,
                        "max_words_per_slide": 260,
                        "humanize_copy": True,
                    },
                ) as o_resp:
                    self.assertEqual(o_resp.status_code, 200)
                    for line in o_resp.iter_lines():
                        if line.startswith("event:"):
                            oral_event = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            odata = json.loads(line.split(":", 1)[1].strip())
                            if oral_event == "done":
                                oral_done = odata
                            elif oral_event == "error":
                                self.fail(f"Oral SSE error: {odata}")

            self.assertIsNotNone(oral_done)
            self.assertEqual(oral_done["mode"], "oral")
            oral_text = oral_done["oral_text"]
            oral_after = oral_done["after"]
            print("\n[Live Oral Speech]\n", oral_text)
            print("[Live Oral Metrics]:", oral_after)
            self.assertNotIn("===PAGINA", oral_text)
            self.assertLess(oral_after["ai_probability"], 15)
            self.assertGreater(oral_after["burstiness_cv"], 0.65)

            # Verificar que num_pages=1 y min_words_per_slide=0 no devuelven 422
            with httpx.Client(timeout=60.0) as client:
                with client.stream(
                    "POST",
                    "http://127.0.0.1:8009/api/presentation",
                    json={"topic": "Tema breve", "num_pages": 1, "min_words_per_slide": 0},
                ) as edge_resp:
                    self.assertEqual(edge_resp.status_code, 200)

            # Probar generación de imagen por diapositiva (/api/slide_image)
            with httpx.Client(timeout=60.0) as client:
                r_img = client.post(
                    "http://127.0.0.1:8009/api/slide_image",
                    json={
                        "topic": "La Revolución Industrial",
                        "title": slides[0]["title"],
                        "canva_text": slides[0]["canva_text"],
                        "canva_design": slides[0]["canva_design"],
                    },
                )
                self.assertEqual(r_img.status_code, 200)
                img_data = r_img.json()
                self.assertTrue(img_data["image_data_url"].startswith("data:image/"))
                print("\n[Live Slide Image] Prompt:", img_data["prompt"], "| MIME:", img_data["mime"])

            # Probar "Seguir ejemplo de Canva" (/api/canva/analyze + /api/presentation con ejemplo)
            canva_sample_b64 = base64.b64encode(
                (
                    "Diapositiva 1: Título gigante centrado 'Energía limpia hoy' + subtítulo breve sobre fondo azul oscuro.\n"
                    "Diapositiva 2: 3 tarjetas limpias con un número grande arriba y 8 palabras debajo cada una.\n"
                    "Diapositiva 3: Comparativa en dos columnas cortas (Ventajas vs Retos), tono muy directo y sin párrafos largos."
                ).encode("utf-8")
            ).decode("ascii")

            with httpx.Client(timeout=120.0) as client:
                r_canva = client.post(
                    "http://127.0.0.1:8009/api/canva/analyze",
                    json={
                        "files": [{"name": "mi_canva.txt", "mime": "text/plain", "data_b64": canva_sample_b64}],
                        "canva_url": "",
                        "pasted_text": "Fondo azul marino minimalista con tarjetas blancas redondeadas.",
                        "personalization": "Hazlo más oscuro con acento turquesa y frases de máximo 12 palabras.",
                    },
                )
                self.assertEqual(r_canva.status_code, 200)
                canva_data = r_canva.json()
                print("\n[Live Canva Analyze]:", canva_data)
                self.assertTrue(canva_data.get("style_summary"))
                self.assertTrue(canva_data.get("visual_theme"))
                self.assertTrue(canva_data.get("prompt_blueprint"))
                self.assertIsInstance(canva_data.get("palette"), dict)
                self.assertTrue(str(canva_data["palette"].get("bg", "")).startswith("#"))
                self.assertIsInstance(canva_data.get("typography"), dict)
                self.assertTrue(canva_data["typography"].get("heading_font"))
                self.assertIsInstance(canva_data.get("design_dna"), dict)
                self.assertTrue(canva_data.get("personalized_feedback"))

            canva_pres_done = None
            canva_pres_ev = ""
            with httpx.Client(timeout=120.0) as client:
                with client.stream(
                    "POST",
                    "http://127.0.0.1:8009/api/presentation",
                    json={
                        "topic": "Las energías renovables en España",
                        "num_pages": 3,
                        "standard": "ejemplo_canva",
                        "canva_example_analysis": canva_data["prompt_blueprint"],
                        "min_words_per_slide": 12,
                        "max_words_per_slide": 35,
                        "include_notes": False,
                        "include_canva_tips": True,
                        "humanize_copy": True,
                    },
                ) as cp_resp:
                    self.assertEqual(cp_resp.status_code, 200)
                    for line in cp_resp.iter_lines():
                        if line.startswith("event:"):
                            canva_pres_ev = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            cpdata = json.loads(line.split(":", 1)[1].strip())
                            if canva_pres_ev == "done":
                                canva_pres_done = cpdata
                            elif canva_pres_ev == "error":
                                self.fail(f"Canva example presentation error: {cpdata}")

            self.assertIsNotNone(canva_pres_done)
            ex_slides = canva_pres_done["slides"]
            print("\n[Live Presentation From Canva Example] Count:", len(ex_slides))
            for s in ex_slides:
                print(f"  - Pág {s['page']}: {s['title']} | Diseño: {s['canva_design']}")
            self.assertGreaterEqual(len(ex_slides), 3)

            # Probar chatbot lateral de presentaciones (/api/presentation/chat)
            with httpx.Client(timeout=120.0) as client:
                r_chat = client.post(
                    "http://127.0.0.1:8009/api/presentation/chat",
                    json={
                        "message": "Cambia el formato de las diapositivas a preguntas y respuestas cortas",
                        "topic": "Las energías renovables en España",
                        "num_pages": len(ex_slides),
                        "slides": ex_slides,
                        "include_notes": False,
                        "include_canva_tips": True,
                        "humanize_copy": True,
                    },
                )
                self.assertEqual(r_chat.status_code, 200)
                chat_data = r_chat.json()
                print("\n[Live Presentation Chat]:", chat_data.get("reply"), "| action:", chat_data.get("action"))
                self.assertEqual(chat_data.get("action"), "update_slides")
                self.assertGreaterEqual(len(chat_data.get("slides", [])), 3)
                self.assertIn("layout", chat_data["slides"][0])

            # Verificar límites (2000 humanizer, 3000 detector) y archivos info/base + humanize_copy=False
            with httpx.Client(timeout=60.0) as client:
                too_long_hum = " ".join(["texto"] * 2005)
                r_hum_lim = client.post("http://127.0.0.1:8009/api/humanize", json={"text": too_long_hum})
                self.assertEqual(r_hum_lim.status_code, 400)

                ok_det = " ".join(["palabra"] * 2500)
                r_det_ok = client.post("http://127.0.0.1:8009/api/detect", json={"text": ok_det})
                self.assertEqual(r_det_ok.status_code, 200)

                too_long_det = " ".join(["palabra"] * 3005)
                r_det_lim = client.post("http://127.0.0.1:8009/api/detect", json={"text": too_long_det})
                self.assertEqual(r_det_lim.status_code, 400)

                # Probar extracción DOCX en /api/extract_text y normalización valenciana (meua/teua/seua)
                import io, zipfile
                buf_docx = io.BytesIO()
                with zipfile.ZipFile(buf_docx, "w") as zf:
                    zf.writestr("word/document.xml", '<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Texto extraído desde DOCX de prueba.</w:t></w:r></w:p></w:body></w:document>')
                r_ext = client.post(
                    "http://127.0.0.1:8009/api/extract_text",
                    json={"name": "prueba.docx", "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "data_b64": base64.b64encode(buf_docx.getvalue()).decode("ascii")},
                )
                self.assertEqual(r_ext.status_code, 200)
                self.assertIn("Texto extraído desde DOCX", r_ext.json()["text"])
                from main import _normalize_valencian_possessives
                self.assertEqual(_normalize_valencian_possessives("La seva casa i la teva idea."), "La seua casa i la teua idea.")

                info_b64 = base64.b64encode("Dato clave: El hidrógeno verde crece un 35% en España.".encode("utf-8")).decode("ascii")
                base_b64 = base64.b64encode("Base de formato: Título de 3 palabras y 2 viñetas directas.".encode("utf-8")).decode("ascii")
                nohum_done = None
                nohum_ev = ""
                with client.stream(
                    "POST",
                    "http://127.0.0.1:8009/api/presentation",
                    json={
                        "topic": "Hidrógeno verde",
                        "num_pages": 2,
                        "standard": "estandar",
                        "info_files": [{"name": "datos.txt", "mime": "text/plain", "data_b64": info_b64}],
                        "base_files": [{"name": "base.txt", "mime": "text/plain", "data_b64": base_b64}],
                        "include_notes": False,
                        "include_canva_tips": True,
                        "humanize_copy": False,
                    },
                ) as nh_resp:
                    self.assertEqual(nh_resp.status_code, 200)
                    for line in nh_resp.iter_lines():
                        if line.startswith("event:"):
                            nohum_ev = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            nhdata = json.loads(line.split(":", 1)[1].strip())
                            if nohum_ev == "done":
                                nohum_done = nhdata
                self.assertIsNotNone(nohum_done)
                self.assertGreaterEqual(len(nohum_done["slides"]), 2)
                for s in nohum_done["slides"]:
                    self.assertLessEqual(_word_count(s["canva_text"]), 250)

                # Probar que la IA lee el mínimo/máximo de palabras, archivos y pregunta sus dudas
                r_doubts = client.post(
                    "http://127.0.0.1:8009/api/presentation/chat",
                    json={
                        "message": "Lee todo lo que he puesto en la presentación (incluido el mínimo de palabras y archivos) y dime si tienes dudas antes de empezar.",
                        "topic": "Energía",
                        "num_pages": 5,
                        "min_words_per_slide": 27,
                        "max_words_per_slide": 55,
                        "info_files": [{"name": "datos.txt", "mime": "text/plain", "data_b64": info_b64}],
                        "include_notes": False,
                        "humanize_copy": True,
                    },
                )
                self.assertEqual(r_doubts.status_code, 200)
                doubts_data = r_doubts.json()
                print("\n[Live Chat Doubts Check]:", doubts_data.get("reply"), "| action:", doubts_data.get("action"), "| questions:", doubts_data.get("questions"))
                self.assertEqual(doubts_data.get("action"), "ask_questions")
                self.assertGreaterEqual(len(doubts_data.get("questions", [])), 1)
                combined_doubts = f"{doubts_data.get('reply', '')} {' '.join(doubts_data.get('questions', []))}"
                self.assertTrue(any(tok in combined_doubts for tok in ("27", "55", "35%")))

                # Probar Gemini 3.8 TTS (/api/tts) con texto breve
                r_tts = client.post(
                    "http://127.0.0.1:8009/api/tts",
                    json={"text": "Hola, esta es una prueba rápida de voz.", "voice": "Kore"},
                )
                self.assertEqual(r_tts.status_code, 200)
                tts_data = r_tts.json()
                self.assertTrue(len(tts_data.get("audio_b64", "")) > 200)
                print("\n[Live Gemini 3.8 TTS]:", tts_data.get("model"), tts_data.get("mime_type"), "bytes:", len(tts_data.get("audio_b64", "")))
        finally:
            server.should_exit = True
            t.join(timeout=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
