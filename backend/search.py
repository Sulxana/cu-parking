"""AI direction 1 — Search: choosing the best free spot with A*.

The yard is modelled as a graph. Nodes are points on the driving lane,
the gate, the building door and the access point of every spot; edges
join neighbouring points, weighted by their distance in metres.

For every free spot the driver may use, A* finds
  - the driving route: gate -> spot
  - the walking route: spot -> building door
and the spot gets a cost:
  cost = walk + 0.3 * drive + manoeuvre penalty
The spot with the lowest cost is "the best spot". The same search
explains its choice in plain words (metres on foot, type of spot).

Coordinates are in decimetres (10 = 1 m), as in spots.py.
"""
import heapq
import math

GATE = (160, 427)          # vehicle gate on the east side of the plaza
DOOR = (57, 444)           # building entrance: the one-storey annex
# Penalty in "metres" for how hard the manoeuvre is.
MANOEUVRE = {"angled": 0.0, "perpendicular": 2.0, "parallel": 8.0}
RAISED_PAD = 1.5           # zone B is on a raised pad: a small extra step


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1]) / 10  # metres


class YardGraph:
    def __init__(self, spots):
        self.nodes = {}            # name -> (x, z)
        self.edges = {}            # name -> [(neighbour, metres)]
        self.access = {}           # spot id -> access node name
        # Driving lane: north lane, plaza, south lane (centre lines).
        lane = [(84, z) for z in range(10, 375, 20)] + [(90, 400), (110, 427), (90, 470), (84, 520)] + \
               [(82, z) for z in range(560, 931, 20)]
        prev = None
        for i, p in enumerate(lane):
            name = f"L{i}"
            self._add(name, p)
            if prev:
                self._link(prev, name)
            prev = name
        self._add("GATE", GATE)
        self._link("GATE", self._nearest(GATE))
        self._add("DOOR", DOOR)
        self._link("DOOR", self._nearest(DOOR))
        for s in spots:
            ax, az = self._access_point(s)
            name = "S:" + s["id"]
            self._add(name, (ax, az))
            self._link(name, self._nearest((ax, az), lane_only=True))
            self.access[s["id"]] = name

    def _add(self, name, p):
        self.nodes[name] = p
        self.edges.setdefault(name, [])

    def _link(self, a, b):
        d = _dist(self.nodes[a], self.nodes[b])
        self.edges[a].append((b, d))
        self.edges[b].append((a, d))

    def _nearest(self, p, lane_only=True):
        cands = [n for n in self.nodes if n.startswith("L")] if lane_only else list(self.nodes)
        return min(cands, key=lambda n: _dist(self.nodes[n], p))

    @staticmethod
    def _access_point(s):
        """Where a car enters the spot from the lane: the edge facing the lane."""
        pts = s["pts"]
        cx = sum(p[0] for p in pts) / len(pts)
        cz = sum(p[1] for p in pts) / len(pts)
        if cx < 84:                       # west side of the lane: east edge
            return max(p[0] for p in pts), cz
        return min(p[0] for p in pts), cz  # east side: west edge

    def astar(self, start, goal):
        """A*: returns (metres, path). Heuristic: straight-line distance."""
        goal_p = self.nodes[goal]
        frontier = [(_dist(self.nodes[start], goal_p), 0.0, start, [start])]
        best = {start: 0.0}
        while frontier:
            _, g, node, path = heapq.heappop(frontier)
            if node == goal:
                return g, path
            for nxt, w in self.edges[node]:
                ng = g + w
                if ng < best.get(nxt, float("inf")):
                    best[nxt] = ng
                    heapq.heappush(frontier, (ng + _dist(self.nodes[nxt], goal_p), ng, nxt, path + [nxt]))
        return float("inf"), []


_graph_cache = {}


def _graph(spots):
    key = tuple(s["id"] for s in spots)
    if key not in _graph_cache:
        _graph_cache[key] = YardGraph(spots)
    return _graph_cache[key]


def between(spots, a, b):
    """A* from one spot to another: (metres, points of the route)."""
    graph = _graph(spots)
    metres, path = graph.astar(graph.access[a], graph.access[b])
    return metres, [graph.nodes[n] for n in path]


def best_spots(spots, free_ids, allowed, limit=3, preferred=lambda s: False):
    """Rank the free spots the driver may use. Returns a list of dicts, best first."""
    graph = _graph(spots)
    ranked = []
    for s in spots:
        if s["id"] not in free_ids or not allowed(s):
            continue
        node = graph.access[s["id"]]
        drive, path = graph.astar("GATE", node)
        walk, _ = graph.astar(node, "DOOR")
        penalty = MANOEUVRE.get(s["kind"], 2.0) + (RAISED_PAD if s["zone"] == "B" else 0)
        cost = walk + 0.3 * drive + penalty
        ranked.append({"spot": s["id"], "zone": s["zone"], "kind": s["kind"],
                       "walk_m": round(walk), "drive_m": round(drive),
                       "cost": round(cost, 1), "type": s["type"], "preferred": preferred(s),
                       "path": [graph.nodes[n] for n in path]})
    # A driver's own special spot (disabled, VIP, staff) comes first, then the lowest cost.
    ranked.sort(key=lambda r: (not r["preferred"], r["cost"]))
    return ranked[:limit]
