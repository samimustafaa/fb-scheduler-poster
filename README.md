# Facebook AI Video Scheduler (FastAPI Starter)

A starter Python web app with an HTML upload form, Gemini AI title/caption generation, and Meta Graph API video scheduling.

## Quick Start

1. Create and activate a virtual environment, then install dependencies:
   ```bash
  ~ python -m venv .venv~
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and add your API keys:
   ```bash
   cp .env.example .env
   ```
   - Leave `DRY_RUN=true` to test the form and AI flow locally without posting to Facebook.
   - Set `DRY_RUN=false` and fill in `FB_PAGE_ID` and `FB_PAGE_ACCESS_TOKEN` for live scheduling.

3. Run the server:
   ```bash
   uvicorn main:app --reload
   ```

4. Open `http://127.0.0.1:8000` in your browser.
