"""
Orbit Wars — Multi-Agent Competitive System

Architecture (blackboard pattern):
  GameState        — parses obs, utility math, per-planet ship reservation
  DefenseAgent     — reinforce planets under incoming attack          (priority 10)
  ExpansionAgent   — capture neutral planets by production/dist       (priority 5)
  CometAgent       — capture high-production transient neutrals       (priority 4)
  AttackAgent      — attack enemy planets with travel-time garrison   (priority 3+)
  ConsolidationAgent — funnel idle ships toward the front             (priority 1)
  Coordinator      — collects proposals, deconflicts, returns moves
"""

import math
from typing import List, Tuple, Optional, Dict

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
SUN_X, SUN_Y  = 50.0, 50.0
SUN_RADIUS    = 5.0         # conservative — ships that cross this are destroyed
INNER_THRESH  = 30.0        # planets within this dist of sun rotate
MAX_SPEED     = 6.0         # speed = min(fleet_size, 6)  units/turn
KEEP_SHIPS    = 3           # always leave this many ships per planet
MIN_FLEET     = 6           # minimum fleet for maximum travel speed
AIM_ITERS     = 10          # Newton iterations for rotating-planet intercept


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
    __slots__ = ('from_id', 'angle', 'ships', 'priority', 'agent')
    def __init__(self, from_id, angle, ships, priority, agent):
        self.from_id = from_id;  self.angle = angle
        self.ships = ships;      self.priority = priority;  self.agent = agent


# ══════════════════════════════════════════════════════════════════════════════
# GAME STATE  —  shared blackboard read by all agents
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
        """Predicted (x, y) of planet p after t turns (handles orbital rotation)."""
        if not self.is_inner(p) or self.angular_velocity == 0:
            return p.x, p.y
        r = self.dist(p.x, p.y, SUN_X, SUN_Y)
        a = math.atan2(p.y - SUN_Y, p.x - SUN_X) + self.angular_velocity * t
        return SUN_X + r * math.cos(a), SUN_Y + r * math.sin(a)

    def aim(self, sx: float, sy: float, target: Planet, ships: int
            ) -> Tuple[float, float, float, float]:
        """
        Iteratively solve for the intercept angle to a (possibly rotating) planet.
        Returns (angle_rad, intercept_x, intercept_y, travel_time).
        """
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
        """True if the straight-line path from (x1,y1) to (x2,y2) passes through the sun."""
        dx, dy = x2 - x1, y2 - y1
        len2 = dx * dx + dy * dy
        if len2 < 1e-9:
            return self.dist(x1, y1, SUN_X, SUN_Y) < SUN_RADIUS
        t = max(0.0, min(1.0, ((SUN_X - x1) * dx + (SUN_Y - y1) * dy) / len2))
        return self.dist(x1 + t * dx, y1 + t * dy, SUN_X, SUN_Y) < SUN_RADIUS

    # ── Ship budget (per-turn reservation system) ─────────────────────────────
    def avail(self, pid: int) -> int:
        p = self._pmap.get(pid)
        if p is None:
            return 0
        return max(0, int(p.ships - self._reserved.get(pid, 0) - KEEP_SHIPS))

    def reserve(self, pid: int, n: float):
        self._reserved[pid] = self._reserved.get(pid, 0) + n

    # ── Fleet threat analysis ─────────────────────────────────────────────────
    def fleet_toward(self, f: Fleet, p: Planet, tol: float = 0.25) -> bool:
        """True if fleet f appears to be heading toward planet p."""
        exp_angle = math.atan2(p.y - f.y, p.x - f.x)
        diff = abs(f.angle - exp_angle) % (2 * math.pi)
        return min(diff, 2 * math.pi - diff) < tol

    def incoming(self, planet: Planet, friendly: bool) -> float:
        """Sum of fleet ships (friendly or enemy) apparently aimed at planet."""
        total = 0.0
        for f in self.fleets:
            is_mine = (f.owner == self.player)
            if friendly != is_mine:
                continue
            if self.fleet_toward(f, planet):
                total += f.ships
        return total

    # ── Garrison projection ───────────────────────────────────────────────────
    def future_garrison(self, p: Planet, turns: float) -> float:
        """Rough garrison estimate turns steps from now."""
        base = p.ships + (p.production * turns if p.owner >= 0 else 0)
        return base - self.incoming(p, friendly=False) + self.incoming(p, friendly=True)

    # ── Economy snapshot ──────────────────────────────────────────────────────
    @property
    def my_production(self) -> float:
        return sum(p.production for p in self.mine)

    @property
    def my_total_ships(self) -> float:
        mine_ships  = sum(p.ships for p in self.mine)
        mine_fleets = sum(f.ships for f in self.fleets if f.owner == self.player)
        return mine_ships + mine_fleets


# ══════════════════════════════════════════════════════════════════════════════
# AGENTS
# ══════════════════════════════════════════════════════════════════════════════

class DefenseAgent:
    """Detect incoming enemy fleets and reinforce threatened planets."""

    def propose(self, gs: GameState) -> List[Proposal]:
        props = []
        for planet in gs.mine:
            threat = gs.incoming(planet, friendly=False)
            if threat <= 0:
                continue
            shortfall = int(threat - planet.ships) + KEEP_SHIPS + 1
            if shortfall <= 0:
                continue
            sources = sorted(
                [p for p in gs.mine if p.id != planet.id],
                key=lambda p: gs.dist(p.x, p.y, planet.x, planet.y)
            )
            for src in sources:
                if shortfall <= 0:
                    break
                av = gs.avail(src.id)
                send = min(av, shortfall)
                if send < 1:
                    continue
                angle, tx, ty, _ = gs.aim(src.x, src.y, planet, send)
                if gs.hits_sun(src.x, src.y, tx, ty):
                    continue
                props.append(Proposal(src.id, angle, send, priority=10.0, agent='defense'))
                shortfall -= send
        return props


class ExpansionAgent:
    """Capture neutral planets, scored by production / (dist * ships_needed)."""

    def propose(self, gs: GameState) -> List[Proposal]:
        if not gs.neutrals:
            return []

        # Fleet coverage already en route to each neutral
        en_route: Dict[int, float] = {}
        for f in gs.fleets:
            if f.owner == gs.player:
                for p in gs.neutrals:
                    if gs.fleet_toward(f, p):
                        en_route[p.id] = en_route.get(p.id, 0) + f.ships

        props = []
        proposed: Dict[int, float] = {}  # within-turn dedup

        for src in gs.mine:
            av = gs.avail(src.id)
            if av < MIN_FLEET:
                continue

            best_score, best_prop = -1.0, None
            for target in gs.neutrals:
                angle, tx, ty, t = gs.aim(src.x, src.y, target, av)
                if gs.hits_sun(src.x, src.y, tx, ty):
                    continue

                needed = max(MIN_FLEET, int(target.ships) + 1)
                covered = en_route.get(target.id, 0) + proposed.get(target.id, 0)
                remaining = max(0, needed - covered)
                if remaining == 0 or remaining > av:
                    continue

                dist = gs.dist(src.x, src.y, tx, ty)
                score = target.production / ((dist + 1) * (remaining + 1))
                if score > best_score:
                    best_score = score
                    best_prop = Proposal(src.id, angle, remaining,
                                        priority=5.0 + score, agent='expansion')
                    best_target_id = target.id

            if best_prop is not None:
                props.append(best_prop)
                proposed[best_target_id] = proposed.get(best_target_id, 0) + best_prop.ships

        return props


class CometAgent:
    """Opportunistically capture high-production neutral planets (comets)."""
    COMET_PROD_THRESHOLD = 0.0   # any producing neutral qualifies
    MAX_DIST = 40.0

    def propose(self, gs: GameState) -> List[Proposal]:
        comets = sorted(
            [p for p in gs.neutrals if p.production > self.COMET_PROD_THRESHOLD],
            key=lambda p: -p.production
        )
        props = []
        for comet in comets[:3]:
            candidates = sorted(
                gs.mine,
                key=lambda p: gs.dist(p.x, p.y, comet.x, comet.y)
            )
            for src in candidates:
                if gs.dist(src.x, src.y, comet.x, comet.y) > self.MAX_DIST:
                    break
                av = gs.avail(src.id)
                needed = max(MIN_FLEET, int(comet.ships) + 1)
                if av < needed:
                    continue
                angle, tx, ty, _ = gs.aim(src.x, src.y, comet, needed)
                if gs.hits_sun(src.x, src.y, tx, ty):
                    continue
                props.append(Proposal(src.id, angle, needed,
                                      priority=4.0 + comet.production, agent='comet'))
                break  # one source per comet
        return props


class AttackAgent:
    """Attack enemy planets; adjusts needed ships for travel-time garrison growth."""
    RATIO = 1.6   # we aim for 1.6× the projected enemy garrison

    def propose(self, gs: GameState) -> List[Proposal]:
        if not gs.enemies:
            return []

        props = []
        # Track what we've already committed toward each enemy this turn
        committed: Dict[int, float] = {}
        # Pre-compute friendly fleets already en route to each enemy
        en_route: Dict[int, float] = {}
        for f in gs.fleets:
            if f.owner == gs.player:
                for e in gs.enemies:
                    if gs.fleet_toward(f, e):
                        en_route[e.id] = en_route.get(e.id, 0) + f.ships

        # Sort enemy planets by value (production / radius) descending
        sorted_enemies = sorted(gs.enemies, key=lambda p: -p.production)

        for src in gs.mine:
            av = gs.avail(src.id)
            if av < MIN_FLEET:
                continue

            best_score, best_prop = -1.0, None
            best_target_id = -1
            for target in sorted_enemies:
                angle, tx, ty, t = gs.aim(src.x, src.y, target, av)
                if gs.hits_sun(src.x, src.y, tx, ty):
                    continue

                future = target.ships + target.production * t
                needed = max(MIN_FLEET, int(future * self.RATIO) + 1)
                already = en_route.get(target.id, 0) + committed.get(target.id, 0)
                remaining = max(0, needed - already)
                if remaining == 0 or remaining > av:
                    continue

                dist = gs.dist(src.x, src.y, tx, ty)
                score = target.production / ((dist + 1) * (remaining + 1))
                if score > best_score:
                    best_score = score
                    best_prop = Proposal(src.id, angle, remaining,
                                        priority=3.0 + score, agent='attack')
                    best_target_id = target.id

            if best_prop is not None:
                props.append(best_prop)
                committed[best_target_id] = committed.get(best_target_id, 0) + best_prop.ships

        return props


class ConsolidationAgent:
    """Move idle ships from low-production planets toward productive ones."""

    def propose(self, gs: GameState) -> List[Proposal]:
        if len(gs.mine) < 2:
            return []

        avg_prod = gs.my_production / max(1, len(gs.mine))
        props = []

        for src in gs.mine:
            av = gs.avail(src.id)
            if av < 10 or src.production >= avg_prod:
                continue
            # Destination: highest production/distance friendly planet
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
                props.append(Proposal(src.id, angle, send, priority=1.0, agent='consolidation'))

        return props


# ══════════════════════════════════════════════════════════════════════════════
# COORDINATOR  —  collects proposals, deconflicts ship budgets, returns moves
# ══════════════════════════════════════════════════════════════════════════════

class Coordinator:
    """
    Blackboard coordinator. Each turn:
      1. All agents read GameState and emit Proposals.
      2. Proposals are sorted by descending priority.
      3. Greedily accepted until no ships remain.
    """

    def __init__(self):
        self._agents = [
            DefenseAgent(),
            CometAgent(),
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
                pass  # never crash; silently skip a broken agent

        all_props.sort(key=lambda p: p.priority, reverse=True)

        moves = []
        for prop in all_props:
            av = gs.avail(prop.from_id)
            if av < 1:
                continue
            send = min(prop.ships, av)
            if send < 1:
                continue
            gs.reserve(prop.from_id, send)
            moves.append([prop.from_id, prop.angle, int(send)])

        return moves


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

_coordinator = Coordinator()   # persists across turns (allows future turn-tracking)


def agent(obs, config=None):
    gs = GameState(obs)
    return _coordinator.decide(gs)
