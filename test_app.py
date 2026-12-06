"""End-to-end + unit tests for Humanizador IA Pro (2-pass Qwen3 + Python post-processing)."""

from __future__ import annotations

import base64
import json
import threading
import time
import unittest

import httpx
import uvicorn

from main import analyze_ai_signals, app, postprocess_text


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
                self.assertIn("Tareas", r_idx.text)
                self.assertIn("Analizar lo que hay que hacer", r_idx.text)
                self.assertIn("PDF o archivo de ejemplo", r_idx.text)
                self.assertIn("Hacer la tarea", r_idx.text)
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

            # Probar nueva pestaña Tareas (/api/task/analyze y /api/task/solve con TXT + ejemplo)
            task_b64 = base64.b64encode(
                (
                    "Actividad de Lengua: Escribe una redaccion argumentativa de 120 a 220 palabras "
                    "sobre por que leer libros en papel sigue teniendo ventajas frente a las pantallas."
                ).encode("utf-8")
            ).decode("ascii")
            example_b64 = base64.b64encode(
                (
                    "Ejemplo de entrega: Empieza directo con una opinion personal breve, "
                    "usa dos ejemplos cotidianos y cierra sin decir 'en conclusion'."
                ).encode("utf-8")
            ).decode("ascii")

            with httpx.Client(timeout=120.0) as client:
                r_ana = client.post(
                    "http://127.0.0.1:8009/api/task/analyze",
                    json={
                        "files": [{"name": "enunciado.txt", "mime": "text/plain", "data_b64": task_b64}],
                        "example_files": [{"name": "ejemplo.txt", "mime": "text/plain", "data_b64": example_b64}],
                        "extra_text": "",
                    },
                )
                self.assertEqual(r_ana.status_code, 200)
                ana_data = r_ana.json()
                print("\n[Live Task Analyze]:", ana_data)
                self.assertTrue(ana_data.get("summary"))
                self.assertTrue(ana_data.get("detected_format_key"))

            task_done = None
            task_event = ""
            with httpx.Client(timeout=120.0) as client:
                with client.stream(
                    "POST",
                    "http://127.0.0.1:8009/api/task/solve",
                    json={
                        "files": [{"name": "enunciado.txt", "mime": "text/plain", "data_b64": task_b64}],
                        "example_files": [{"name": "ejemplo.txt", "mime": "text/plain", "data_b64": example_b64}],
                        "analysis_summary": ana_data.get("summary", ""),
                        "output_format": "ensayo",
                        "min_words": 100,
                        "max_words": 230,
                        "humanize_output": True,
                        "follow_example": True,
                    },
                ) as t_resp:
                    self.assertEqual(t_resp.status_code, 200)
                    for line in t_resp.iter_lines():
                        if line.startswith("event:"):
                            task_event = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            tdata = json.loads(line.split(":", 1)[1].strip())
                            if task_event == "done":
                                task_done = tdata
                            elif task_event == "error":
                                self.fail(f"Task SSE error: {tdata}")

            self.assertIsNotNone(task_done)
            task_final = task_done["final_text"]
            task_after = task_done["after"]
            print("\n[Live Task Solve]:\n", task_final)
            print("[Live Task Solve Metrics]:", task_after)
            self.assertGreater(len(task_final), 120)
            self.assertLess(task_after["ai_probability"], 15)
        finally:
            server.should_exit = True
            t.join(timeout=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
