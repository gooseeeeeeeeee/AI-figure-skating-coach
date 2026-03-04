## FS_Coach

FS_Coach is a FastAPI-based backend for analyzing jump videos and generating coaching advice using a Gemini model and a video analysis model from `CCF_BDCI_Competition`.

### Setup

1. Create a Python virtual environment and install dependencies (see `CCF_BDCI_Competition/requirements.txt` and your own runtime requirements).
2. Copy `.env.example` to `.env` (or `.env.local`) and fill in your own `GEMINI_API_KEY`.
3. Run the FastAPI app (for example with `uvicorn app:app --reload` if that matches your entrypoint).

### API Key Configuration

This project uses Gemini via the `google-genai` client. The API key is **not** committed to the repository. Instead:

- Put your real key in `.env` or `.env.local` as `GEMINI_API_KEY=...`.
- Never commit `.env` or other local secrets; they are listed in `.gitignore`.

### License

See `LICENSE` for the full license text.
