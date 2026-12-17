# DocuMind backend (Level 1, LangChain + Chroma)
Cited answers over PDF, Word and web pages using hybrid search (vector + BM25 + RRF) and a reranker.

    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env          # add GOOGLE_API_KEY
    uvicorn app.main:app --reload # API docs: http://localhost:8000/docs
    python -m unittest discover -s tests -t .

No login yet: run locally only until Level 3.

## API
POST /api/documents/file, POST /api/documents/url, GET and DELETE /api/documents,
POST /api/chat, POST /api/search, GET /health

## Evaluation
Write 15 questions in eval/questions.json (5 or more using exact codes, names or numbers),
upload your documents, then run `python eval/run_eval.py`.
