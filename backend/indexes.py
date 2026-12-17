from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .distances import DistFn
from .models import GraphEdge, GraphInfo, GraphNode, VectorItem


class BruteForce:
    def __init__(self) -> None:
        self.items: List[VectorItem] = []

    def insert(self, v: VectorItem) -> None:
        self.items.append(v)

    def knn(self, q: List[float], k: int, dist: DistFn) -> List[Tuple[float, int]]:
        scored = [(dist(q, v.emb), v.id) for v in self.items]
        scored.sort(key=lambda x: x[0])
        return scored[:k]

    def remove(self, id_: int) -> None:
        self.items = [v for v in self.items if v.id != id_]


@dataclass
class KDNode:
    item: VectorItem
    left: Optional["KDNode"] = None
    right: Optional["KDNode"] = None


class KDTree:
    def __init__(self, dims: int) -> None:
        self.dims = dims
        self.root: Optional[KDNode] = None

    def insert(self, v: VectorItem) -> None:
        self.root = self._ins(self.root, v, 0)

    def _ins(self, n: Optional[KDNode], v: VectorItem, d: int) -> KDNode:
        if n is None:
            return KDNode(v)
        ax = d % self.dims
        if v.emb[ax] < n.item.emb[ax]:
            n.left = self._ins(n.left, v, d + 1)
        else:
            n.right = self._ins(n.right, v, d + 1)
        return n

    def knn(self, q: List[float], k: int, dist: DistFn) -> List[Tuple[float, int]]:
        # max-heap of (-dist, id) so we can pop farthest; store as (dist, id) via negation
        heap: List[Tuple[float, int]] = []

        def visit(n: Optional[KDNode], depth: int) -> None:
            if n is None:
                return
            dn = dist(q, n.item.emb)
            if len(heap) < k:
                heapq.heappush(heap, (-dn, n.item.id))
            elif dn < -heap[0][0]:
                heapq.heapreplace(heap, (-dn, n.item.id))

            ax = depth % self.dims
            diff = q[ax] - n.item.emb[ax]
            closer = n.left if diff < 0 else n.right
            farther = n.right if diff < 0 else n.left
            visit(closer, depth + 1)
            if len(heap) < k or abs(diff) < -heap[0][0]:
                visit(farther, depth + 1)

        visit(self.root, 0)
        out = [(-neg_d, id_) for neg_d, id_ in heap]
        out.sort(key=lambda x: x[0])
        return out

    def rebuild(self, items: List[VectorItem]) -> None:
        self.root = None
        for v in items:
            self.insert(v)


@dataclass
class HNSWNode:
    item: VectorItem
    max_lyr: int
    nbrs: List[List[int]] = field(default_factory=list)


class HNSW:
    def __init__(self, m: int = 16, ef_build: int = 200) -> None:
        self.M = m
        self.M0 = 2 * m
        self.ef_build = ef_build
        self.mL = 1.0 / math.log(m)
        self.top_layer = -1
        self.entry_pt = -1
        self.G: Dict[int, HNSWNode] = {}
        self.rng = random.Random(42)

    def _rand_level(self) -> int:
        return int(math.floor(-math.log(self.rng.random()) * self.mL))

    def _search_layer(
        self, q: List[float], ep: int, ef: int, lyr: int, dist: DistFn
    ) -> List[Tuple[float, int]]:
        vis = {ep: True}
        # min-heap candidates by distance
        cands: List[Tuple[float, int]] = []
        # max-heap found by distance (store -dist)
        found: List[Tuple[float, int]] = []

        d0 = dist(q, self.G[ep].item.emb)
        heapq.heappush(cands, (d0, ep))
        heapq.heappush(found, (-d0, ep))

        while cands:
            cd, cid = heapq.heappop(cands)
            if len(found) >= ef and cd > -found[0][0]:
                break
            if lyr >= len(self.G[cid].nbrs):
                continue
            for nid in self.G[cid].nbrs[lyr]:
                if nid in vis or nid not in self.G:
                    continue
                vis[nid] = True
                nd = dist(q, self.G[nid].item.emb)
                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(cands, (nd, nid))
                    heapq.heappush(found, (-nd, nid))
                    if len(found) > ef:
                        heapq.heappop(found)

        res = [(-neg, i) for neg, i in found]
        res.sort(key=lambda x: x[0])
        return res

    @staticmethod
    def _select_nbrs(cands: List[Tuple[float, int]], max_m: int) -> List[int]:
        return [cands[i][1] for i in range(min(len(cands), max_m))]

    def insert(self, item: VectorItem, dist: DistFn) -> None:
        id_ = item.id
        lvl = self._rand_level()
        self.G[id_] = HNSWNode(item=item, max_lyr=lvl, nbrs=[[] for _ in range(lvl + 1)])

        if self.entry_pt == -1:
            self.entry_pt = id_
            self.top_layer = lvl
            return

        ep = self.entry_pt
        for lc in range(self.top_layer, lvl, -1):
            if lc < len(self.G[ep].nbrs):
                W = self._search_layer(item.emb, ep, 1, lc, dist)
                if W:
                    ep = W[0][1]

        for lc in range(min(self.top_layer, lvl), -1, -1):
            W = self._search_layer(item.emb, ep, self.ef_build, lc, dist)
            max_m = self.M0 if lc == 0 else self.M
            sel = self._select_nbrs(W, max_m)
            self.G[id_].nbrs[lc] = sel

            for nid in sel:
                if nid not in self.G:
                    continue
                while len(self.G[nid].nbrs) <= lc:
                    self.G[nid].nbrs.append([])
                conn = self.G[nid].nbrs[lc]
                conn.append(id_)
                if len(conn) > max_m:
                    ds = [
                        (dist(self.G[nid].item.emb, self.G[c].item.emb), c)
                        for c in conn
                        if c in self.G
                    ]
                    ds.sort(key=lambda x: x[0])
                    self.G[nid].nbrs[lc] = [ds[i][1] for i in range(min(max_m, len(ds)))]
            if W:
                ep = W[0][1]

        if lvl > self.top_layer:
            self.top_layer = lvl
            self.entry_pt = id_

    def knn(self, q: List[float], k: int, ef: int, dist: DistFn) -> List[Tuple[float, int]]:
        if self.entry_pt == -1:
            return []
        ep = self.entry_pt
        for lc in range(self.top_layer, 0, -1):
            if lc < len(self.G[ep].nbrs):
                W = self._search_layer(q, ep, 1, lc, dist)
                if W:
                    ep = W[0][1]
        W = self._search_layer(q, ep, max(ef, k), 0, dist)
        return W[:k]

    def remove(self, id_: int) -> None:
        if id_ not in self.G:
            return
        for nid, nd in self.G.items():
            for layer in nd.nbrs:
                if id_ in layer:
                    layer[:] = [x for x in layer if x != id_]
        if self.entry_pt == id_:
            self.entry_pt = -1
            for nid in self.G:
                if nid != id_:
                    self.entry_pt = nid
                    break
        del self.G[id_]

    def get_info(self) -> GraphInfo:
        max_l = max(self.top_layer + 1, 1)
        nodes_per = [0] * max_l
        edges_per = [0] * max_l
        nodes: List[GraphNode] = []
        edges: List[GraphEdge] = []

        for id_, nd in self.G.items():
            nodes.append(
                GraphNode(
                    id=id_,
                    metadata=nd.item.metadata,
                    category=nd.item.category,
                    max_lyr=nd.max_lyr,
                )
            )
            for lc in range(nd.max_lyr + 1):
                if lc >= max_l:
                    break
                nodes_per[lc] += 1
                if lc < len(nd.nbrs):
                    for nid in nd.nbrs[lc]:
                        if id_ < nid:
                            edges_per[lc] += 1
                            edges.append(GraphEdge(src=id_, dst=nid, lyr=lc))

        return GraphInfo(
            top_layer=self.top_layer,
            node_count=len(self.G),
            nodes_per_layer=nodes_per,
            edges_per_layer=edges_per,
            nodes=nodes,
            edges=edges,
        )

    def __len__(self) -> int:
        return len(self.G)
