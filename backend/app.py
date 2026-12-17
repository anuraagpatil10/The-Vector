from __future__ import annotations

from pathlib import Path
from typing import List

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .chunking import chunk_text
from .demo import load_demo
from .distances import get_dist_fn
from .documentdb import DocumentDB
from .ollama_client import OllamaClient
from .vectordb import VectorDB

DIMS = 16
ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"

db = VectorDB(DIMS)
doc_db = DocumentDB()
ollama = OllamaClient()
load_demo(db)

app = FastAPI(title="The-Vector", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class InsertBody(BaseModel):
    metadata: str
    category: str = "cs"
    embedding: List[float]


class DocInsertBody(BaseModel):
    title: str
    text: str


class AskBody(BaseModel):
    question: str
    k: int = Field(default=3, ge=1, le=20)


def parse_vec(s: str) -> List[float]:
    out: List[float] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(float(part))
        except ValueError:
            pass
    return out


@app.on_event("startup")
def _startup() -> None:
    up = ollama.is_available()
    print("=== VectorDB Engine (Python) ===", flush=True)
    print("http://localhost:8080", flush=True)
    print(f"{db.size()} demo vectors | {DIMS} dims | HNSW+KD-Tree+BruteForce", flush=True)
    print(f"Ollama: {'ONLINE' if up else 'OFFLINE (install from ollama.com)'}", flush=True)
    if up:
        print(
            f"  embed model: {ollama.embed_model}  gen model: {ollama.gen_model}",
            flush=True,
        )


@app.get("/search")
def search(
    v: str = Query(...),
    k: int = Query(5),
    metric: str = Query("cosine"),
    algo: str = Query("hnsw"),
):
    q = parse_vec(v)
    if len(q) != DIMS:
        return {"error": f"need {DIMS}D vector"}
    out = db.search(q, k, metric, algo)
    return {
        "results": [
            {
                "id": h.id,
                "metadata": h.meta,
                "category": h.cat,
                "distance": round(h.dist, 6),
                "embedding": [round(x, 4) for x in h.emb],
            }
            for h in out.hits
        ],
        "latencyUs": out.us,
        "algo": out.algo,
        "metric": out.metric,
    }


@app.post("/insert")
def insert(body: InsertBody):
    if len(body.embedding) != DIMS:
        return {"error": "invalid body"}
    id_ = db.insert(body.metadata, body.category, body.embedding, get_dist_fn("cosine"))
    return {"id": id_}


@app.delete("/delete/{id_}")
def delete(id_: int):
    return {"ok": db.remove(id_)}


@app.get("/items")
def items():
    return [
        {
            "id": v.id,
            "metadata": v.metadata,
            "category": v.category,
            "embedding": [round(x, 4) for x in v.emb],
        }
        for v in db.all()
    ]


@app.get("/benchmark")
def benchmark(
    v: str = Query(...),
    k: int = Query(5),
    metric: str = Query("cosine"),
):
    q = parse_vec(v)
    if len(q) != DIMS:
        return {"error": f"need {DIMS}D vector"}
    b = db.benchmark(q, k, metric)
    return {
        "bruteforceUs": b.bf_us,
        "kdtreeUs": b.kd_us,
        "hnswUs": b.hnsw_us,
        "itemCount": b.n,
    }


@app.get("/hnsw-info")
def hnsw_info():
    gi = db.hnsw_info()
    return {
        "topLayer": gi.top_layer,
        "nodeCount": gi.node_count,
        "nodesPerLayer": gi.nodes_per_layer,
        "edgesPerLayer": gi.edges_per_layer,
        "nodes": [
            {
                "id": n.id,
                "metadata": n.metadata,
                "category": n.category,
                "maxLyr": n.max_lyr,
            }
            for n in gi.nodes
        ],
        "edges": [{"src": e.src, "dst": e.dst, "lyr": e.lyr} for e in gi.edges],
    }


@app.post("/doc/insert")
def doc_insert(body: DocInsertBody):
    if not body.title or not body.text:
        return {"error": "need title and text"}
    chunks = chunk_text(body.text, 250, 30)
    ids: List[int] = []
    for i, chunk in enumerate(chunks):
        emb = ollama.embed(chunk)
        if not emb:
            return {
                "error": (
                    "Ollama unavailable. Install from https://ollama.com then run: "
                    "ollama pull nomic-embed-text && ollama pull llama3.2"
                )
            }
        title = (
            f"{body.title} [{i + 1}/{len(chunks)}]"
            if len(chunks) > 1
            else body.title
        )
        ids.append(doc_db.insert(title, chunk, emb))
    return {"ids": ids, "chunks": len(chunks), "dims": doc_db.dims}


@app.delete("/doc/delete/{id_}")
def doc_delete(id_: int):
    return {"ok": doc_db.remove(id_)}


@app.get("/doc/list")
def doc_list():
    docs = doc_db.all()
    out = []
    for d in docs:
        preview = d.text[:120] + ("…" if len(d.text) > 120 else "")
        out.append(
            {
                "id": d.id,
                "title": d.title,
                "preview": preview,
                "words": len(d.text.split()) or 1,
            }
        )
    return out


@app.post("/doc/search")
def doc_search(body: AskBody):
    if not body.question:
        return {"error": "need question"}
    q_emb = ollama.embed(body.question)
    if not q_emb:
        return {"error": "Ollama unavailable"}
    hits = doc_db.search(q_emb, body.k)
    return {
        "contexts": [
            {
                "id": item.id,
                "title": item.title,
                "distance": round(dist, 4),
            }
            for dist, item in hits
        ]
    }


@app.post("/doc/ask")
def doc_ask(body: AskBody):
    if not body.question:
        return {"error": "need question"}
    q_emb = ollama.embed(body.question)
    if not q_emb:
        return {"error": "Ollama unavailable"}

    hits = doc_db.search(q_emb, body.k)
    ctx_parts = []
    for i, (dist, item) in enumerate(hits):
        ctx_parts.append(f"[{i + 1}] {item.title}:\n{item.text}\n\n")
    prompt = (
        "You are a helpful assistant. Answer the user's question directly. "
        "Use the provided context if it contains relevant information. "
        "If it doesn't, just use your own general knowledge. "
        "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like "
        "'the context doesn't mention'. "
        "Just answer the question naturally.\n\n"
        f"Context:\n{''.join(ctx_parts)}"
        f"Question: {body.question}\n\n"
        "Answer:"
    )
    answer = ollama.generate(prompt)
    return {
        "answer": answer,
        "model": ollama.gen_model,
        "contexts": [
            {
                "id": item.id,
                "title": item.title,
                "text": item.text,
                "distance": round(dist, 4),
            }
            for dist, item in hits
        ],
        "docCount": doc_db.size(),
    }


@app.get("/status")
def status():
    return {
        "ollamaAvailable": ollama.is_available(),
        "embedModel": ollama.embed_model,
        "genModel": ollama.gen_model,
        "docCount": doc_db.size(),
        "docDims": doc_db.dims,
        "demoDims": DIMS,
        "demoCount": db.size(),
    }


@app.get("/stats")
def stats():
    return {
        "count": db.size(),
        "dims": DIMS,
        "algorithms": ["bruteforce", "kdtree", "hnsw"],
        "metrics": ["euclidean", "cosine", "manhattan"],
    }


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")
