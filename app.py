from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
import uvicorn
from movie_search import (
    MOVIES, EMBED_MODEL, EXPLAIN_MODEL,
    get_embedding, build_corpus_embeddings,
    semantic_search, explain_recommendations
)
import numpy as np

# Global variables for embeddings and movies
embeddings = None
movies = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global embeddings, movies
    print("🔌 Building embeddings on startup...")
    embeddings, movies = build_corpus_embeddings(MOVIES)
    print(f"✅ Loaded {len(movies)} movies")
    yield

app = FastAPI(title="Movie Search API with Frontend", lifespan=lifespan)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

def score_label(score: float) -> str:
    if score >= 0.82:  return "🔥 Exceptional Match"
    if score >= 0.72:  return "✅ Strong Match"
    if score >= 0.60:  return "○ Good Match"
    return "△ Partial Match"

def format_cli_output(query: str, results: list[dict], explanation: str) -> str:
    """Format output exactly like CLI display_results function"""
    W = 72
    output = "\n" + "═" * W + "\n"
    output += f"  🎬  CINEMATIC SEARCH: \"{query}\"\n"
    output += "═" * W + "\n"

    output += f"\n📊 TOP {len(results)} SEMANTIC MATCHES:\n\n"
    for i, r in enumerate(results, 1):
        genres = " · ".join(r["genre"])
        output += f"  {i}. {r['title']} ({r['year']})  [{genres}]\n"
        output += f"     Director: {r['director']}  |  IMDb: {r['rating']}/10\n"
        output += f"     Match: {score_label(r['score'])}  ({r['score']*100:.1f}%)\n"
        output += f"     \"{r['plot'][:90]}…\"\n\n"

    output += "─" * W + "\n"
    output += "🤖  AI EXPLANATION\n\n"
    output += explanation + "\n\n"
    output += "═" * W

    return output

@app.get("/")
async def serve_frontend():
    """Serve the HTML frontend"""
    return FileResponse("frontend.html", media_type="text/html")

@app.post("/search")
async def search(request: SearchRequest):
    """
    POST endpoint for semantic movie search
    Returns the same formatted output as CLI
    """
    try:
        if embeddings is None or movies is None:
            raise HTTPException(status_code=500, detail="Embeddings not loaded")

        # Call your semantic_search function
        results = semantic_search(request.query, embeddings, movies, request.top_k)

        if not results:
            return {"response": "❌ No results found. Is Ollama running?"}

        # Call your explain_recommendations function
        explanation = explain_recommendations(request.query, results)

        # Format the same output as CLI
        output = format_cli_output(request.query, results, explanation)

        return {"response": output}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "ok", "movies_loaded": len(movies) if movies else 0}

if __name__ == "__main__":
    print("🎬 Starting Movie Search API with Frontend...")
    print("📱 Frontend: http://localhost:8000")
    print("🔧 API Docs: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)