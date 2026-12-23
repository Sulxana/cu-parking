"""AI direction 1 — Search: choosing the best free spot with A*.

Two maps of the same yard:
  - cars keep to the driving lane: a graph of lane points, the gate and the
    access point of every spot, edges weighted by metres. There is one lane,
    so there is one way to every spot: A* measures it.
  - people walk anywhere except through buildings, fences and other cars: a
    grid of half-metre cells with 8 directions. Here there are thousands of
    ways, they change with every car that comes or leaves, and A* finds the
    shortest one.

For every free spot the driver may use, A* finds
  - the driving route: gate -> spot
  - the walking route: spot -> building door, around the cars that stand now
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


# ---- walking: a grid of half-metre cells ----
CELL = 5                                    # decimetres
COLS, ROWS = 34, 188                        # the yard: 17 m x 94 m
# Nobody walks through these (x0, z0, x1, z1): the annex, two booths, the technical building, the mesh cage.
WALLS = [(0, 374, 57, 513), (148, 330, 165, 355), (148, 359, 165, 384), (129, 613, 167, 799), (147, 802, 167, 937)]
FENCE = [(147, 0, 167, 328)]                # behind the fence
DIAG = math.sqrt(2)
STEPS = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, DIAG), (1, -1, DIAG), (-1, 1, DIAG), (-1, -1, DIAG)]


def _inside(p, pts):
    """Is the point inside the four-sided spot? (the same side of every edge)"""
    side = [(b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) for a, b in zip(pts, pts[1:] + pts[:1])]
    return all(v >= 0 for v in side) or all(v <= 0 for v in side)


def _middle(cell):
    return cell[0] * CELL + CELL / 2, cell[1] * CELL + CELL / 2


def _cell(p):
    return min(COLS - 1, max(0, int(p[0] // CELL))), min(ROWS - 1, max(0, int(p[1] // CELL)))


class WalkGrid:
    def __init__(self, spots, taken):
        """taken: ids of the spots with a car (or a booking) on them: nobody walks through those."""
        self.blocked = set()
        cars = [s["pts"] for s in spots if s["id"] in taken]
        for x in range(COLS):
            for z in range(ROWS):
                p = _middle((x, z))
                if any(a <= p[0] < c and b <= p[1] < d for a, b, c, d in WALLS + FENCE):
                    self.blocked.add((x, z))
        for pts in cars:
            (x0, z0), (x1, z1) = (_cell((f(p[0] for p in pts), f(p[1] for p in pts))) for f in (min, max))
            self.blocked |= {(x, z) for x in range(x0, x1 + 1) for z in range(z0, z1 + 1) if _inside(_middle((x, z)), pts)}

    def walk(self, start, goal, guided=True):
        """A* between two points: (metres, points of the route, number of cells looked at).
        guided=False switches the heuristic off (that is Dijkstra): the same route, found with more work."""
        a, b = _cell(start), _cell(goal)
        open_ = lambda c: 0 <= c[0] < COLS and 0 <= c[1] < ROWS and (c not in self.blocked or c in (a, b))

        def h(c):                                       # the shortest way if nothing stood in between
            dx, dz = abs(c[0] - b[0]), abs(c[1] - b[1])
            return max(dx, dz) + (DIAG - 1) * min(dx, dz) if guided else 0.0
        best, came, done = {a: 0.0}, {}, set()
        frontier = [(h(a), 0.0, a)]
        while frontier:
            _, g, c = heapq.heappop(frontier)
            if c in done:
                continue
            done.add(c)
            if c == b:
                path = [c]
                while c in came:
                    c = came[c]
                    path.append(c)
                return g * CELL / 10, [start] + [_middle(p) for p in path[::-1][1:-1]] + [goal], len(done)
            for dx, dz, w in STEPS:
                n = (c[0] + dx, c[1] + dz)
                if n in done or not open_(n):
                    continue
                if dx and dz and not (open_((c[0] + dx, c[1])) and open_((c[0], c[1] + dz))):
                    continue                            # no squeezing past the corner of a car
                if g + w < best.get(n, float("inf")) - 1e-9:
                    best[n], came[n] = g + w, c
                    heapq.heappush(frontier, (g + w + h(n), g + w, n))
        return float("inf"), [], len(done)


last = None                                 # the last choice of a spot: (the winner, the taken spots at that moment)
_grid_cache = {}


def _grid(spots, taken):
    """The grid for this state of the yard; rebuilt only when a car comes or leaves."""
    key = frozenset(taken)
    if key not in _grid_cache:
        if len(_grid_cache) > 20:
            _grid_cache.clear()
        _grid_cache[key] = (WalkGrid(spots, key), {})
    return _grid_cache[key]


def walk_from(spots, spot_id, taken):
    """The walking route from a spot to the building: (metres, points, cells looked at)."""
    grid, routes = _grid(spots, set(taken) - {spot_id})
    if spot_id not in routes:
        graph = _graph(spots)
        routes[spot_id] = grid.walk(graph.nodes[graph.access[spot_id]], DOOR)
    return routes[spot_id]


def effort(spots, spot_id, taken):
    """How much work the heuristic saves on this route: cells looked at (with it, without it)."""
    graph = _graph(spots)
    grid, _ = _grid(spots, set(taken) - {spot_id})
    return walk_from(spots, spot_id, taken)[2], grid.walk(graph.nodes[graph.access[spot_id]], DOOR, guided=False)[2]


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
    taken = {s["id"] for s in spots} - set(free_ids)        # these cars are in the way of somebody who walks
    ranked = []
    for s in spots:
        if s["id"] not in free_ids or not allowed(s):
            continue
        node = graph.access[s["id"]]
        drive, path = graph.astar("GATE", node)
        walk, foot, _ = walk_from(spots, s["id"], taken)
        penalty = MANOEUVRE.get(s["kind"], 2.0) + (RAISED_PAD if s["zone"] == "B" else 0)
        cost = walk + 0.3 * drive + penalty
        ranked.append({"spot": s["id"], "zone": s["zone"], "kind": s["kind"],
                       "walk_m": round(walk), "drive_m": round(drive),
                       "cost": round(cost, 1), "type": s["type"], "preferred": preferred(s),
                       "path": [graph.nodes[n] for n in path], "foot": foot})
    # A driver's own special spot (disabled, VIP, staff) comes first, then the lowest cost.
    ranked.sort(key=lambda r: (not r["preferred"], r["cost"]))
    return ranked[:limit]
