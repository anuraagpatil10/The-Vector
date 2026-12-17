from __future__ import annotations

import threading
from typing import Dict, List, Tuple

from .distances import cosine
from .indexes import BruteForce, HNSW
from .models import DocItem, VectorItem


class DocumentDB:
    def __init__(self) -> None:
        self.store: Dict[int, DocItem] = {}
        self.hnsw = HNSW(16, 200)
        self.bf = BruteForce()
        self._mu = threading.Lock()
        self._next_id = 1
        self.dims = 0

    def insert(self, title: str, text: str, emb: List[float]) -> int:
        with self._mu:
            if self.dims == 0:
                self.dims = len(emb)
            item = DocItem(self._next_id, title, text, emb)
            self._next_id += 1
            self.store[item.id] = item
            vi = VectorItem(item.id, title, "doc", emb)
            self.hnsw.insert(vi, cosine)
            self.bf.insert(vi)
            return item.id

    def search(
        self, q: List[float], k: int, max_dist: float = 0.7
    ) -> List[Tuple[float, DocItem]]:
        with self._mu:
            if not self.store:
                return []
            raw = (
                self.bf.knn(q, k, cosine)
                if len(self.store) < 10
                else self.hnsw.knn(q, k, 50, cosine)
            )
            return [
                (d, self.store[id_])
                for d, id_ in raw
                if id_ in self.store and d <= max_dist
            ]

    def remove(self, id_: int) -> bool:
        with self._mu:
            if id_ not in self.store:
                return False
            del self.store[id_]
            self.hnsw.remove(id_)
            self.bf.remove(id_)
            return True

    def all(self) -> List[DocItem]:
        with self._mu:
            return list(self.store.values())

    def size(self) -> int:
        with self._mu:
            return len(self.store)
