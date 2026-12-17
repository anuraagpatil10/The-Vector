from __future__ import annotations

from typing import List, Optional

import httpx


class OllamaClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 11434) -> None:
        self.base = f"http://{host}:{port}"
        self.embed_model = "nomic-embed-text"
        self.gen_model = "llama3.2"

    def is_available(self) -> bool:
        try:
            with httpx.Client(timeout=2.0) as cli:
                r = cli.get(f"{self.base}/api/tags")
                return r.status_code == 200
        except Exception:
            return False

    def embed(self, text: str) -> List[float]:
        try:
            with httpx.Client(timeout=30.0) as cli:
                r = cli.post(
                    f"{self.base}/api/embeddings",
                    json={"model": self.embed_model, "prompt": text},
                )
                if r.status_code != 200:
                    return []
                return list(r.json().get("embedding") or [])
        except Exception:
            return []

    def generate(self, prompt: str) -> str:
        try:
            with httpx.Client(timeout=180.0) as cli:
                r = cli.post(
                    f"{self.base}/api/generate",
                    json={"model": self.gen_model, "prompt": prompt, "stream": False},
                )
                if r.status_code != 200:
                    return "ERROR: Ollama unavailable. Run: ollama serve"
                return r.json().get("response") or ""
        except Exception:
            return "ERROR: Ollama unavailable. Run: ollama serve"
