# FocusIA - Locale su PC

Assistente AI evolutivo eseguito localmente sul PC, senza Render.

- Frontend: Dashboard con chat, timer Pomodoro, task, upload PDF
- Backend: Flask locale + Supabase (database Postgres)
- AI: API OpenAI/Groq + Hugging Face fallback
- Evoluzione: Prompt evolution, feedback loop, curiosity learning
- Hardware consigliato: 16 GB RAM; GPU 8 GB pronta per modelli locali futuri (es. Ollama)

## Avvio su Windows

1. Installa Python 3.11 o 3.12.
2. Copia `.env.example` in `.env` e inserisci le tue chiavi.
3. Doppio clic su `avvia_focusia.bat`.
4. Apri http://127.0.0.1:5000

In alternativa:

```bat
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Variabili ambiente: `OPENAI_API_KEY`, `HUGGINGFACE_TOKEN`, `GROQ_API_KEY`, `SUPABASE_URL`, `SUPABASE_KEY`, `FOCUSIA_HOST`, `FOCUSIA_PORT`.

## Copyright

Copyright (C) 2025 Xhulio Guranjaku. Tutti i diritti riservati.
