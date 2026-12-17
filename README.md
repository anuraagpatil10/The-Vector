# The-Vector — Build a Vector Database from Scratch (Python + JavaScript)

A fully working **Vector Database** with a web UI.  
Implements **HNSW**, **KD-Tree**, and **Brute Force** search side-by-side, plus a **RAG pipeline** powered by a local LLM via Ollama.

> Educational project showing how production vector databases like Pinecone, Weaviate, and Chroma work under the hood.

---

## Stack

| Layer | Tech |
|---|---|
| Backend | Python 3.10+ · FastAPI · HNSW / KD-Tree / Brute Force |
| Frontend | HTML · CSS · Vanilla JavaScript |
| Embeddings / LLM | Ollama (`nomic-embed-text`, `llama3.2`) |

---

## Prerequisites

1. **Python 3.10+**
2. **Ollama** — https://ollama.com  
   ```powershell
   ollama pull nomic-embed-text
   ollama pull llama3.2
   ```

---

## Run

```powershell
cd d:\OneDrive\Desktop\The-Vector
python -m pip install -r requirements.txt
python run.py
```

Open **http://localhost:8080**

You should see:
```
=== VectorDB Engine (Python) ===
http://localhost:8080
20 demo vectors | 16 dims | HNSW+KD-Tree+BruteForce
Ollama: ONLINE
```

---

## Project Structure

```
The-Vector/
├── backend/
│   ├── app.py            ← FastAPI REST API
│   ├── indexes.py        ← HNSW, KD-Tree, BruteForce
│   ├── vectordb.py       ← Demo 16D index
│   ├── documentdb.py     ← 768D doc / RAG index
│   ├── ollama_client.py  ← Local Ollama HTTP client
│   ├── distances.py      ← Cosine / Euclidean / Manhattan
│   ├── chunking.py       ← Text chunker
│   └── demo.py           ← Seed vectors
├── frontend/
│   ├── index.html
│   ├── css/styles.css
│   └── js/app.js
├── run.py
├── requirements.txt
└── README.md
```

---

## Using the App

### Tab 1: Search (Demo Vectors)
- Query concepts: `binary tree`, `sushi`, `basketball`
- Switch algorithms: HNSW / KD-Tree / Brute Force
- Compare latency with **COMPARE ALL ALGOS**

### Tab 2: Documents
- Paste text → **EMBED & INSERT** (Ollama `nomic-embed-text`, 768D)

### Tab 3: Ask AI (RAG)
- Question → embed → HNSW retrieve → `llama3.2` answer

---

## REST API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/search?v=...&k=5&metric=cosine&algo=hnsw` | K-NN search |
| `POST` | `/insert` | Insert demo vector |
| `DELETE` | `/delete/:id` | Delete demo vector |
| `GET` | `/items` | List demo vectors |
| `GET` | `/benchmark?v=...` | Compare algorithms |
| `GET` | `/hnsw-info` | Graph layer stats |
| `POST` | `/doc/insert` | Embed & store document |
| `GET` | `/doc/list` | List documents |
| `DELETE` | `/doc/delete/:id` | Delete document chunk |
| `POST` | `/doc/ask` | RAG: retrieve + generate |
| `GET` | `/status` | Ollama + DB status |

---

## License

MIT
