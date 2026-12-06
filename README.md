# Estudio de texto (Reescritor + Presentaciones para Canva)

## Ejecutar en tu ordenador (Windows)
```powershell
pip install -r requirements.txt
python main.py
```
Abre `http://127.0.0.1:8000`.

## Cómo subirlo a GitHub sin exponer tu clave
El archivo `.gitignore` ya bloquea `.env` para que tu `GEMINI_API_KEY` **no se suba** a GitHub:
```powershell
git init
git add .
git commit -m "Subida inicial"
git branch -M main
git remote add origin https://github.com/TU_USUARIO/TU_REPO.git
git push -u origin main
```

## Opciones para hostearlo GRATIS
1. **GitHub Pages (`https://TU_USUARIO.github.io/TU_REPO/`)**:
   - En GitHub ve a **Settings → Pages → Source: Deploy from a branch → Branch: `main` / `/docs`**.
   - Al abrir la URL, configura arriba tu servidor backend o tu clave (guardada solo en tu navegador).
2. **Render.com (Backend Python + Web completa gratis)**:
   - Crea cuenta gratis en Render → **New + → Web Service** → conecta tu repo de GitHub.
   - Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - En **Environment Variables** añade `GEMINI_API_KEY`.
3. **Hugging Face Spaces (Docker gratis)**:
   - Crea un Space tipo **Docker**, sube los archivos (`Dockerfile`, `main.py`, `index.html`, `requirements.txt`) y añade `GEMINI_API_KEY` en **Settings → Variables and secrets**.
