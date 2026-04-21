"""
Orbit Wars — Multi-Agent Competitive System v3

Architecture (strict blackboard pattern):
  GameState           — parses obs, orbital math, per-planet reservation
  DefenseAgent        — reinforce planets under attack             (priority 10)
  ExpansionAgent      — capture neutral planets, multi-fleet/turn  (priority 5)
  AttackAgent         — attack enemies w/ travel-time garrison     (priority 3+)
  ConsolidationAgent  — funnel idle ships to productive planets    (priority 1)
  Coordinator         — sorts proposals by priority, reserves all ships

Key invariant: ONLY the Coordinator calls gs.reserve(). Agents use local
tracking dicts so they don't double-propose the same target/ships.
Coordinator uses strict allocation for capture proposals (must send exact
amount) and partial allocation for defense/consolidation.
"""

import math
from typing import List, Tuple, Optional, Dict

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
SUN_X, SUN_Y  = 50.0, 50.0
SUN_RADIUS    = 5.5
INNER_THRESH  = 30.0        # planets within this dist of sun rotate
MAX_SPEED     = 6.0         # speed = min(fleet_size, 6) units/turn
MIN_FLEET     = 6           # minimum fleet for maximum travel speed
KEEP_SHIPS    = 1           # always keep at least this many on each planet
AIM_ITERS     = 10          # Newton iterations for rotating-planet intercept
ATTACK_RATIO  = 1.5         # send 1.5× projected enemy garrison
MAX_FLEETS_PER_SRC = 4      # max fleets from one planet per turn


# ══════════════════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════════════

class Planet:
    __slots__ = ('id', 'owner', 'x', 'y', 'radius', 'ships', 'production')
    def __init__(self, id, owner, x, y, radius, ships, production):
        self.id = id;  self.owner = owner
        self.x = x;    self.y = y
        self.radius = radius;  self.ships = ships;  self.production = production


class Fleet:
    __slots__ = ('id', 'owner', 'x', 'y', 'angle', 'from_planet_id', 'ships')
    def __init__(self, id, owner, x, y, angle, from_planet_id, ships):
        self.id = id;  self.owner = owner
        self.x = x;    self.y = y
        self.angle = angle;  self.from_planet_id = from_planet_id;  self.ships = ships


class Proposal:
    __slots__ = ('from_id', 'angle', 'ships', 'priority', 'agent', 'strict')
    def __init__(self, from_id, angle, ships, priority, agent, strict=True):
        self.from_id = from_id;  self.angle = angle
        self.ships = ships;      self.priority = priority
        self.agent = agent;      self.strict = strict  # exact send required?


# ══════════════════════════════════════════════════════════════════════════════
# GAME STATE
# ══════════════════════════════════════════════════════════════════════════════

class GameState:
    def __init__(self, obs):
        if isinstance(obs, dict):
            self.player           = obs.get('player', 0)
            raw_planets           = obs.get('planets', [])
            raw_fleets            = obs.get('fleets', [])
            self.angular_velocity = obs.get('angular_velocity', 0.0)
        else:
            self.player           = obs.player
            raw_planets           = obs.planets
            raw_fleets            = obs.fleets
            self.angular_velocity = obs.angular_velocity

        self.planets: List[Planet] = [Planet(*p) for p in raw_planets]
        self.fleets:  List[Fleet]  = [Fleet(*f)  for f in raw_fleets]

        me = self.player
        self.mine     = [p for p in self.planets if p.owner == me]
        self.enemies  = [p for p in self.planets if p.owner >= 0 and p.owner != me]
        self.neutrals = [p for p in self.planets if p.owner < 0]

        self._pmap: Dict[int, Planet] = {p.id: p for p in self.planets}
        self._reserved: Dict[int, float] = {p.id: 0.0 for p in self.mine}

    # ── Lookup ────────────────────────────────────────────────────────────────
    def get(self, pid: int) -> Optional[Planet]:
        return self._pmap.get(pid)

    # ── Geometry ──────────────────────────────────────────────────────────────
    @staticmethod
    def dist(x1: float, y1: float, x2: float, y2: float) -> float:
        return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    @staticmethod
    def speed(ships: int) -> float:
        return min(float(ships), MAX_SPEED)

    @staticmethod
    def ttime(x1: float, y1: float, x2: float, y2: float, ships: int) -> float:
        d = GameState.dist(x1, y1, x2, y2)
        s = GameState.speed(ships)
        return d / s if s > 0 else 1e9

    def is_inner(self, p: Planet) -> bool:
        return self.dist(p.x, p.y, SUN_X, SUN_Y) < INNER_THRESH

    def pos_at(self, p: Planet, t: float) -> Tuple[float, float]:
        """Predicted (x, y) of planet p after t turns."""
        if not self.is_inner(p) or self.angular_velocity == 0:
            return p.x, p.y
        r = self.dist(p.x, p.y, SUN_X, SUN_Y)
        a = math.atan2(p.y - SUN_Y, p.x - SUN_X) + self.angular_velocity * t
        return SUN_X + r * math.cos(a), SUN_Y + r * math.sin(a)

    def aim(self, sx: float, sy: float, target: Planet, ships: int
            ) -> Tuple[float, float, float, float]:
        """
        Iterative intercept for a rotating planet.
        Returns (angle_rad, intercept_x, intercept_y, travel_time).
        Uses correct fleet size for travel-time calculation.
        """
        ships = max(1, ships)
        tx, ty = target.x, target.y
        for _ in range(AIM_ITERS):
            t = self.ttime(sx, sy, tx, ty, ships)
            nx, ny = self.pos_at(target, t)
            if self.dist(tx, ty, nx, ny) < 0.05:
                break
            tx, ty = nx, ny
        t_final = self.ttime(sx, sy, tx, ty, ships)
        return math.atan2(ty - sy, tx - sx), tx, ty, t_final

    def hits_sun(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        dx, dy = x2 - x1, y2 - y1
        len2 = dx * dx + dy * dy
        if len2 < 1e-9:
            return self.dist(x1, y1, SUN_X, SUN_Y) < SUN_RADIUS
        t = max(0.0, min(1.0, ((SUN_X - x1) * dx + (SUN_Y - y1) * dy) / len2))
        return self.dist(x1 + t * dx, y1 + t * dy, SUN_X, SUN_Y) < SUN_RADIUS

    # ── Ship budget (managed exclusively by Coordinator) ──────────────────────
    def avail(self, pid: int) -> int:
        p = self._pmap.get(pid)
        if p is None:
            return 0
        return max(0, int(p.ships - self._reserved.get(pid, 0) - KEEP_SHIPS))

    def reserve(self, pid: int, n: float):
        self._reserved[pid] = self._reserved.get(pid, 0) + n

    # ── Fleet intelligence ────────────────────────────────────────────────────
    def fleet_toward(self, f: Fleet, p: Planet, tol: float = 0.25) -> bool:
        exp = math.atan2(p.y - f.y, p.x - f.x)
        diff = abs(f.angle - exp) % (2 * math.pi)
        return min(diff, 2 * math.pi - diff) < tol

    def incoming(self, planet: Planet, friendly: bool) -> float:
        total = 0.0
        for f in self.fleets:
            if (f.owner == self.player) != friendly:
                continue
            if self.fleet_toward(f, planet):
                total += f.ships
        return total

    # ── Snapshot helpers ──────────────────────────────────────────────────────
    @property
    def my_production(self) -> float:
        return sum(p.production for p in self.mine)

    @property
    def enemy_production(self) -> float:
        return sum(p.production for p in self.enemies)


# ══════════════════════════════════════════════════════════════════════════════
# AGENTS  (never call gs.reserve; only read gs.avail as a hint)
# ══════════════════════════════════════════════════════════════════════════════

class DefenseAgent:
    """
    Detect incoming enemy fleets, compute shortfall, send minimum reinforcements.
    Uses strict=False so coordinator sends whatever ships are available.
    """

    def propose(self, gs: GameState) -> List[Proposal]:
        props = []
        for planet in gs.mine:
            threat = gs.incoming(planet, friendly=False)
            if threat <= 0:
                continue
            shortfall = int(threat - planet.ships) + KEEP_SHIPS + 1
            if shortfall <= 0:
                continue

            for src in sorted(gs.mine, key=lambda p: gs.dist(p.x, p.y, planet.x, planet.y)):
                if src.id == planet.id or shortfall <= 0:
                    continue
                av = gs.avail(src.id)
                send = min(av, shortfall)
                if send < 1:
                    continue
                angle, tx, ty, _ = gs.aim(src.x, src.y, planet, send)
                if gs.hits_sun(src.x, src.y, tx, ty):
                    continue
                props.append(Proposal(src.id, angle, send,
                                      priority=10.0, agent='defense', strict=False))
                shortfall -= send
        return props


class ExpansionAgent:
    """
    Capture neutral planets scored by production / (dist × ships_needed).
    Proposes up to MAX_FLEETS_PER_SRC fleets per source per turn.
    Uses local source_used tracking (no gs.reserve calls).
    """

    def propose(self, gs: GameState) -> List[Proposal]:
        if not gs.neutrals:
            return []

        en_route: Dict[int, float] = {}
        for f in gs.fleets:
            if f.owner == gs.player:
                for p in gs.neutrals:
                    if gs.fleet_toward(f, p):
                        en_route[p.id] = en_route.get(p.id, 0) + f.ships

        committed: Dict[int, float] = {}   # target_id → ships this turn
        src_used:  Dict[int, float] = {}   # src_id → ships this turn (local only)
        props = []

        for src in sorted(gs.mine, key=lambda p: -p.ships):
            for _ in range(MAX_FLEETS_PER_SRC):
                # Local budget estimate (coordinator may reduce this further)
                budget = max(0, gs.avail(src.id) - src_used.get(src.id, 0))
                if budget < MIN_FLEET:
                    break

                best_score, best_prop, best_tid = -1.0, None, -1
                for target in gs.neutrals:
                    needed = max(MIN_FLEET, int(target.ships) + 1)
                    covered = en_route.get(target.id, 0) + committed.get(target.id, 0)
                    remaining = max(0, needed - covered)
                    if remaining == 0 or remaining > budget:
                        continue
                    angle, tx, ty, _ = gs.aim(src.x, src.y, target, remaining)
                    if gs.hits_sun(src.x, src.y, tx, ty):
                        continue
                    dist = gs.dist(src.x, src.y, tx, ty)
                    score = target.production / ((dist + 1) * (remaining + 1))
                    if score > best_score:
                        best_score = score
                        best_prop = Proposal(src.id, angle, remaining,
                                             priority=5.0 + score,
                                             agent='expansion', strict=True)
                        best_tid = target.id

                if best_prop is None:
                    break

                props.append(best_prop)
                committed[best_tid] = committed.get(best_tid, 0) + best_prop.ships
                src_used[src.id] = src_used.get(src.id, 0) + best_prop.ships

        return props


class AttackAgent:
    """
    Attack enemy planets when we can project enough ships to overwhelm garrison.
    Proposes up to MAX_FLEETS_PER_SRC fleets per source per turn.
    """

    def propose(self, gs: GameState) -> List[Proposal]:
        if not gs.enemies:
            return []

        en_route: Dict[int, float] = {}
        for f in gs.fleets:
            if f.owner == gs.player:
                for e in gs.enemies:
                    if gs.fleet_toward(f, e):
                        en_route[e.id] = en_route.get(e.id, 0) + f.ships

        # Sort enemies: high production, low garrison first
        enemies_sorted = sorted(
            gs.enemies,
            key=lambda p: p.production / (p.ships + 1),
            reverse=True
        )

        committed: Dict[int, float] = {}
        src_used:  Dict[int, float] = {}
        props = []

        for src in sorted(gs.mine, key=lambda p: -p.ships):
            for _ in range(MAX_FLEETS_PER_SRC):
                budget = max(0, gs.avail(src.id) - src_used.get(src.id, 0))
                if budget < MIN_FLEET:
                    break

                best_score, best_prop, best_tid = -1.0, None, -1
                for target in enemies_sorted:
                    # First pass: estimate travel time with probe
                    probe = min(budget, max(MIN_FLEET, int(target.ships * ATTACK_RATIO) + 1))
                    angle, tx, ty, t = gs.aim(src.x, src.y, target, probe)
                    if gs.hits_sun(src.x, src.y, tx, ty):
                        continue
                    # Compute needed ships with travel-time garrison
                    future = target.ships + target.production * t
                    needed = max(MIN_FLEET, int(future * ATTACK_RATIO) + 1)
                    already = en_route.get(target.id, 0) + committed.get(target.id, 0)
                    remaining = max(0, needed - already)
                    if remaining == 0 or remaining > budget:
                        continue
                    # Re-aim with correct fleet size
                    angle, tx, ty, _ = gs.aim(src.x, src.y, target, remaining)
                    if gs.hits_sun(src.x, src.y, tx, ty):
                        continue
                    dist = gs.dist(src.x, src.y, tx, ty)
                    score = target.production / ((dist + 1) * (remaining + 1))
                    if score > best_score:
                        best_score = score
                        best_prop = Proposal(src.id, angle, remaining,
                                             priority=3.0 + score,
                                             agent='attack', strict=True)
                        best_tid = target.id

                if best_prop is None:
                    break

                props.append(best_prop)
                committed[best_tid] = committed.get(best_tid, 0) + best_prop.ships
                src_used[src.id] = src_used.get(src.id, 0) + best_prop.ships

        return props


class ConsolidationAgent:
    """Move idle ships from low-production planets to productive ones."""

    def propose(self, gs: GameState) -> List[Proposal]:
        if len(gs.mine) < 2:
            return []

        avg_prod = gs.my_production / max(1, len(gs.mine))
        props = []

        for src in gs.mine:
            av = gs.avail(src.id)
            if av < 10 or src.production >= avg_prod:
                continue
            dest = max(
                (p for p in gs.mine if p.id != src.id),
                key=lambda p: p.production / (gs.dist(src.x, src.y, p.x, p.y) + 1),
                default=None
            )
            if dest is None:
                continue
            send = int(av * 0.6)
            if send < MIN_FLEET:
                continue
            angle, tx, ty, _ = gs.aim(src.x, src.y, dest, send)
            if not gs.hits_sun(src.x, src.y, tx, ty):
                props.append(Proposal(src.id, angle, send,
                                      priority=1.0, agent='consolidation', strict=False))

        return props


# ══════════════════════════════════════════════════════════════════════════════
# COORDINATOR  —  sole manager of ship reservations
# ══════════════════════════════════════════════════════════════════════════════

class Coordinator:
    """
    Processes proposals in descending priority order.
    - strict=True  (capture) → skip if insufficient ships
    - strict=False (defense/consolidation) → send min(requested, available)
    """

    def __init__(self):
        self._agents = [
            DefenseAgent(),
            ExpansionAgent(),
            AttackAgent(),
            ConsolidationAgent(),
        ]
        self._turn = 0

    def decide(self, gs: GameState) -> List:
        self._turn += 1

        all_props: List[Proposal] = []
        for ag in self._agents:
            try:
                all_props.extend(ag.propose(gs))
            except Exception:
                pass

        all_props.sort(key=lambda p: p.priority, reverse=True)

        moves = []
        for prop in all_props:
            av = gs.avail(prop.from_id)

            if prop.strict:
                if av < prop.ships:
                    continue
                send = prop.ships
            else:
                send = min(prop.ships, av)
                if send < 1:
                    continue

            gs.reserve(prop.from_id, send)
            moves.append([prop.from_id, prop.angle, int(send)])

        return moves


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

_coordinator = Coordinator()


def agent(obs, config=None):
    gs = GameState(obs)
    return _coordinator.decide(gs)
