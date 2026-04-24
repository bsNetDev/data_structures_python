from __future__ import annotations

import heapq
import math
from collections import defaultdict, deque
from itertools import count
from typing import Callable, Generic, Hashable, Iterator, Optional, TypeVar

N = TypeVar("N", bound=Hashable)


class NegativeCycleError(RuntimeError):
    """Raised when Bellman–Ford detects a negative-weight cycle reachable from the source."""


class DirectedCycleError(RuntimeError):
    """Raised when topological_sort is called on a graph that is not a DAG."""


class DirectedGraph(Generic[N]):
    """Weighted directed graph as an adjacency list."""

    __slots__ = ("_adj", "_vertices")

    def __init__(self) -> None:
        self._adj: dict[N, list[tuple[N, float]]] = defaultdict(list)
        self._vertices: set[N] = set()

    def add_vertex(self, u: N) -> None:
        self._vertices.add(u)
        if u not in self._adj:
            self._adj[u] = []

    def add_edge(self, u: N, v: N, weight: float) -> None:
        self.add_vertex(u)
        self.add_vertex(v)
        self._adj[u].append((v, float(weight)))

    def __contains__(self, vertex: object) -> bool:
        return vertex in self._vertices

    def __len__(self) -> int:
        return len(self._vertices)

    def vertices(self) -> Iterator[N]:
        return iter(self._vertices)

    def edges_from(self, u: N) -> Iterator[tuple[N, float]]:
        return iter(self._adj.get(u, ()))

    def edge_list(self) -> list[tuple[N, N, float]]:
        out: list[tuple[N, N, float]] = []
        for u in self._vertices:
            for v, w in self._adj.get(u, ()):
                out.append((u, v, w))
        return out

    def breadth_first_search(
        self,
        start: N,
    ) -> tuple[list[N], dict[N, int], dict[N, Optional[N]]]:
        """
        Layered traversal from ``start`` (unweighted edge count).
        Returns ``(visit_order, depth_edges, parent)`` where ``parent[start]`` is ``None``.
        """
        self.add_vertex(start)
        order: list[N] = []
        depth: dict[N, int] = {start: 0}
        parent: dict[N, Optional[N]] = {start: None}
        seen: set[N] = {start}
        q: deque[N] = deque([start])
        while q:
            u = q.popleft()
            order.append(u)
            du = depth[u]
            for v, _ in self._adj.get(u, ()):
                if v not in seen:
                    seen.add(v)
                    depth[v] = du + 1
                    parent[v] = u
                    q.append(v)
        return order, depth, parent

    def depth_first_preorder(self, start: N) -> list[N]:
        """Preorder along outgoing edges from ``start`` (iterative, skips already-visited nodes)."""
        self.add_vertex(start)
        order: list[N] = []
        seen: set[N] = set()
        stack: list[N] = [start]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            order.append(u)
            for v, _ in reversed(self._adj.get(u, ())):
                stack.append(v)
        return order

    def depth_first_postorder(self, start: N) -> list[N]:
        """Postorder on the subgraph reachable from ``start`` (recursive)."""
        self.add_vertex(start)
        visited: set[N] = set()
        out: list[N] = []

        def visit(u: N) -> None:
            visited.add(u)
            for v, _ in self._adj.get(u, ()):
                if v not in visited:
                    visit(v)
            out.append(u)

        visit(start)
        return out

    def depth_first_preorder_forest(self) -> list[N]:
        """Preorder visiting every vertex; a new root is chosen whenever a vertex is still unseen."""
        visited: set[N] = set()
        order: list[N] = []
        for root in list(self._vertices):
            if root in visited:
                continue
            stack: list[N] = [root]
            while stack:
                u = stack.pop()
                if u in visited:
                    continue
                visited.add(u)
                order.append(u)
                for v, _ in reversed(self._adj.get(u, ())):
                    stack.append(v)
        return order

    def depth_first_postorder_forest(self) -> list[N]:
        """Postorder over all vertices (recursive)."""
        visited: set[N] = set()
        out: list[N] = []

        def visit(u: N) -> None:
            visited.add(u)
            for v, _ in self._adj.get(u, ()):
                if v not in visited:
                    visit(v)
            out.append(u)

        for s in list(self._vertices):
            if s not in visited:
                visit(s)
        return out

    def topological_sort(self) -> list[N]:
        """
        Kahn's algorithm. Returns a topological ordering of all vertices.
        Raises DirectedCycleError if the graph contains a directed cycle.
        """
        indegree: dict[N, int] = {v: 0 for v in self._vertices}
        for u in self._vertices:
            for v, _ in self._adj.get(u, ()):
                indegree[v] += 1
        q: deque[N] = deque(v for v in self._vertices if indegree[v] == 0)
        result: list[N] = []
        while q:
            u = q.popleft()
            result.append(u)
            for v, _ in self._adj.get(u, ()):
                indegree[v] -= 1
                if indegree[v] == 0:
                    q.append(v)
        if len(result) != len(self._vertices):
            raise DirectedCycleError("graph contains a directed cycle")
        return result

    @staticmethod
    def reconstruct_path(predecessor: dict[N, Optional[N]], target: N) -> list[N]:
        if target not in predecessor:
            raise KeyError("target not reachable from search origin")
        path: list[N] = []
        cur: Optional[N] = target
        while cur is not None:
            path.append(cur)
            cur = predecessor[cur]
        path.reverse()
        return path

    def dijkstra(
        self,
        start: N,
    ) -> tuple[dict[N, float], dict[N, Optional[N]]]:
        """
        Non-negative edge weights required for correctness.
        Returns (distance_from_start, predecessor) with predecessor[start] is None.
        """
        self.add_vertex(start)
        dist: dict[N, float] = {start: 0.0}
        pred: dict[N, Optional[N]] = {start: None}
        pq: list[tuple[float, int, N]] = []
        tie = count()
        heapq.heappush(pq, (0.0, next(tie), start))
        while pq:
            d, _, u = heapq.heappop(pq)
            if d > dist.get(u, math.inf):
                continue
            for v, w in self._adj.get(u, ()):
                if w < 0:
                    raise ValueError("Dijkstra requires non-negative edge weights")
                nd = d + w
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    pred[v] = u
                    heapq.heappush(pq, (nd, next(tie), v))
        return dist, pred

    def astar(
        self,
        start: N,
        goal: N,
        heuristic: Callable[[N], float] | None = None,
    ) -> tuple[float, list[N]] | None:
        """
        A* with optional admissible heuristic h(n) (default 0 → uniform-cost / Dijkstra-style).
        Edge weights must be non-negative. Returns (cost_to_goal, path) or None if unreachable.
        """
        self.add_vertex(start)
        self.add_vertex(goal)
        h = heuristic or (lambda _: 0.0)

        g_score: dict[N, float] = {start: 0.0}
        pred: dict[N, Optional[N]] = {start: None}
        pq: list[tuple[float, float, int, N]] = []
        tie = count()
        heapq.heappush(pq, (h(start), 0.0, next(tie), start))

        while pq:
            f, g_u, _, u = heapq.heappop(pq)
            if g_u > g_score.get(u, math.inf):
                continue
            if u == goal:
                return g_u, self.reconstruct_path(pred, goal)
            for v, w in self._adj.get(u, ()):
                if w < 0:
                    raise ValueError("A* requires non-negative edge weights")
                tentative = g_u + w
                if tentative < g_score.get(v, math.inf):
                    g_score[v] = tentative
                    pred[v] = u
                    heapq.heappush(
                        pq,
                        (tentative + h(v), tentative, next(tie), v),
                    )
        return None

    def bellman_ford(self, start: N) -> tuple[dict[N, float], dict[N, Optional[N]]]:
        """
        Single-source shortest paths; allows negative edge weights.
        Raises NegativeCycleError if a negative cycle is reachable from start.
        """
        self.add_vertex(start)
        dist: dict[N, float] = {u: math.inf for u in self._vertices}
        pred: dict[N, Optional[N]] = {start: None}
        dist[start] = 0.0

        edges = self.edge_list()
        n = len(self._vertices)
        for _ in range(max(1, n) - 1):
            changed = False
            for u, v, w in edges:
                if dist[u] == math.inf:
                    continue
                nd = dist[u] + w
                if nd < dist[v]:
                    dist[v] = nd
                    pred[v] = u
                    changed = True
            if not changed:
                break

        for u, v, w in edges:
            if dist[u] == math.inf:
                continue
            if dist[u] + w < dist[v]:
                raise NegativeCycleError("negative-weight cycle reachable from start")

        return dist, pred

    def floyd_warshall(
        self,
    ) -> tuple[dict[N, dict[N, float]], dict[N, dict[N, Optional[N]]], bool]:
        """
        All-pairs shortest paths. dist[u][v] is length; next_hop[u][v] is first vertex on a
        shortest path from u to v (None if no path). Third value is True iff a negative cycle exists.
        """
        verts = list(self._vertices)
        idx: dict[N, int] = {v: i for i, v in enumerate(verts)}
        m = len(verts)
        inf = math.inf

        dist_m: list[list[float]] = [[inf] * m for _ in range(m)]
        nxt_m: list[list[Optional[int]]] = [[None] * m for _ in range(m)]

        for i in range(m):
            dist_m[i][i] = 0.0
            nxt_m[i][i] = i

        for u in verts:
            iu = idx[u]
            for v, w in self._adj.get(u, ()):
                iv = idx[v]
                if w < dist_m[iu][iv]:
                    dist_m[iu][iv] = w
                    nxt_m[iu][iv] = iv

        for k in range(m):
            for i in range(m):
                if dist_m[i][k] == inf:
                    continue
                for j in range(m):
                    if dist_m[k][j] == inf:
                        continue
                    nd = dist_m[i][k] + dist_m[k][j]
                    if nd < dist_m[i][j]:
                        dist_m[i][j] = nd
                        nxt_m[i][j] = nxt_m[i][k]

        neg_cycle = any(dist_m[i][i] < 0 for i in range(m))

        dist: dict[N, dict[N, float]] = defaultdict(dict)
        nxt: dict[N, dict[N, Optional[N]]] = defaultdict(dict)
        for i, u in enumerate(verts):
            for j, v in enumerate(verts):
                d = dist_m[i][j]
                dist[u][v] = d
                nh = nxt_m[i][j]
                nxt[u][v] = verts[nh] if nh is not None else None

        return dist, nxt, neg_cycle

    def path_from_floyd_next(
        self,
        next_hop: dict[N, dict[N, Optional[N]]],
        source: N,
        target: N,
    ) -> list[N]:
        """Rebuild a path using the `next` matrix returned by floyd_warshall."""
        if source not in next_hop or target not in next_hop[source]:
            raise KeyError("unknown vertices")
        if source == target:
            return [source]
        if next_hop[source][target] is None:
            raise ValueError("no path from source to target")
        path: list[N] = [source]
        cur = source
        while cur != target:
            nxt = next_hop[cur].get(target)
            if nxt is None:
                raise ValueError("no path from source to target")
            path.append(nxt)
            cur = nxt
        return path