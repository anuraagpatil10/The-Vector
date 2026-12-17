from __future__ import annotations

import threading
import time
from typing import Dict, List

from .distances import DistFn, get_dist_fn
from .indexes import BruteForce, HNSW, KDTree
from .models import BenchOut, GraphInfo, Hit, SearchOut, VectorItem


class VectorDB:
    def __init__(self, dims: int) -> None:
        self.dims = dims
        self.store: Dict[int, VectorItem] = {}
        self.bf = BruteForce()
        self.kdt = KDTree(dims)
        self.hnsw = HNSW(16, 200)
        self._mu = threading.Lock()
        self._next_id = 1

    def insert(self, meta: str, cat: str, emb: List[float], dist: DistFn) -> int:
        with self._mu:
            v = VectorItem(self._next_id, meta, cat, emb)
            self._next_id += 1
            self.store[v.id] = v
            self.bf.insert(v)
            self.kdt.insert(v)
            self.hnsw.insert(v, dist)
            return v.id

    def remove(self, id_: int) -> bool:
        with self._mu:
            if id_ not in self.store:
                return False
            del self.store[id_]
            self.bf.remove(id_)
            self.hnsw.remove(id_)
            self.kdt.rebuild(list(self.store.values()))
            return True

    def search(self, q: List[float], k: int, metric: str, algo: str) -> SearchOut:
        with self._mu:
            dfn = get_dist_fn(metric)
            t0 = time.perf_counter()
            if algo == "bruteforce":
                raw = self.bf.knn(q, k, dfn)
            elif algo == "kdtree":
                raw = self.kdt.knn(q, k, dfn)
            else:
                raw = self.hnsw.knn(q, k, 50, dfn)
            us = int((time.perf_counter() - t0) * 1_000_000)
            hits = [
                Hit(
                    id=id_,
                    meta=self.store[id_].metadata,
                    cat=self.store[id_].category,
                    emb=self.store[id_].emb,
                    dist=d,
                )
                for d, id_ in raw
                if id_ in self.store
            ]
            return SearchOut(hits=hits, us=us, algo=algo, metric=metric)

    def benchmark(self, q: List[float], k: int, metric: str) -> BenchOut:
        with self._mu:
            dfn = get_dist_fn(metric)

            def timed(fn) -> int:
                t0 = time.perf_counter()
                fn()
                return int((time.perf_counter() - t0) * 1_000_000)

            return BenchOut(
                bf_us=timed(lambda: self.bf.knn(q, k, dfn)),
                kd_us=timed(lambda: self.kdt.knn(q, k, dfn)),
                hnsw_us=timed(lambda: self.hnsw.knn(q, k, 50, dfn)),
                n=len(self.store),
            )

    def all(self) -> List[VectorItem]:
        with self._mu:
            return list(self.store.values())

    def hnsw_info(self) -> GraphInfo:
        with self._mu:
            return self.hnsw.get_info()

    def size(self) -> int:
        with self._mu:
            return len(self.store)
