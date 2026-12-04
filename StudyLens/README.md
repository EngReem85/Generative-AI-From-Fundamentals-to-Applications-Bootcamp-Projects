# StudyLens AI

Turns a photo of any study page (a book page, lecture slide, chart, equation or table) into a summary, key concepts, important terms, an explanation and review questions, with follow-up questions and self-testing. Flask backend + HTML/JS frontend.

Two versions:

| Folder | Model | Needs |
|:---|:---|:---|
| [`gemini-api/`](gemini-api/) | Google Gemini (free API key) | Internet + a key in `backend/.env` |
| [`local/`](local/) | Runs locally with [Ollama](https://ollama.com) | No key, works offline after the model is downloaded; images never leave your machine |

Each folder has its own README with setup steps.
