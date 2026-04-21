"""
Orbit Wars — Multi-Agent Competitive System v5

Architecture (blackboard pattern):
  GameState           — obs parsing, orbital math, budget management
  DefenseAgent        — reinforce planets under incoming attack          (priority 10)
  ExpansionAgent      — capture neutrals; travel-time-aware, 5× static  (priority 5-9)
  AttackAgent         — attack enemies; multi-planet coordination        (priority 3-7)
  BlitzAgent          — all-in attack when we have overwhelming advantage (priority 6)
  ConsolidationAgent  — funnel idle ships to productive planets          (priority 1)
  Coordinator         — priority sort, strict/partial allocation

Key fixes vs v4:
  - Expansion: travel-time-aware garrison (target accumulates ships while fleet travels)
  - Expansion: 5× static bonus (was 1.4×) — mirrors starter's focus on outer ring
  - Expansion: partial sends allowed (strict=False) for multi-planet coordination
  - Attack: partial sends allowed — multiple planets contribute to same target
  - Attack: ratio range 1.1–1.5 (more aggressive)
  - en_route tolerance tightened to 0.12 (fewer false positives)
"""

import math
from typing import List, Tuple, Optional, Dict

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS  (verified against orbit_wars.py source)
# ══════════════════════════════════════════════════════════════════════════════
SUN_X, SUN_Y         = 50.0, 50.0
SUN_RADIUS           = 10.0   # exact value from source
ROTATION_LIMIT       = 50.0   # planet rotates if orbital_r + radius < 50
MAX_SPEED            = 6.0    # shipSpeed default
MIN_FLEET            = 6      # practical minimum fleet size
KEEP_SHIPS           = 2      # always keep at least this many on each planet
AIM_ITERS            = 10     # Newton iterations for rotating-planet intercept
MAX_FLEETS_PER_SRC   = 5      # max fleets from one planet per turn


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
        self.agent = agent;      self.strict = strict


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
        """Exact formula from orbit_wars.py: logarithmic scale 1→MAX_SPEED."""
        if ships <= 1:
            return 1.0
        ratio = math.log(ships) / math.log(1000)
        return min(MAX_SPEED, 1.0 + (MAX_SPEED - 1.0) * ratio ** 1.5)

    @staticmethod
    def ttime(x1: float, y1: float, x2: float, y2: float, ships: int) -> float:
        d = GameState.dist(x1, y1, x2, y2)
        s = GameState.speed(max(1, ships))
        return d / s if s > 0 else 1e9

    def is_inner(self, p: Planet) -> bool:
        """Exact condition from source: orbital_r + planet_radius < ROTATION_LIMIT."""
        return self.dist(p.x, p.y, SUN_X, SUN_Y) + p.radius < ROTATION_LIMIT

    def pos_at(self, p: Planet, t: float) -> Tuple[float, float]:
        if not self.is_inner(p) or self.angular_velocity == 0:
            return p.x, p.y
        r = self.dist(p.x, p.y, SUN_X, SUN_Y)
        a = math.atan2(p.y - SUN_Y, p.x - SUN_X) + self.angular_velocity * t
        return SUN_X + r * math.cos(a), SUN_Y + r * math.sin(a)

    def aim(self, sx: float, sy: float, target: Planet, ships: int
            ) -> Tuple[float, float, float, float]:
        """Iterative intercept. Returns (angle, intercept_x, intercept_y, travel_time)."""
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
        """Point-to-segment distance < SUN_RADIUS."""
        dx, dy = x2 - x1, y2 - y1
        len2 = dx * dx + dy * dy
        if len2 < 1e-9:
            return self.dist(x1, y1, SUN_X, SUN_Y) < SUN_RADIUS
        t = max(0.0, min(1.0, ((SUN_X - x1) * dx + (SUN_Y - y1) * dy) / len2))
        return self.dist(x1 + t * dx, y1 + t * dy, SUN_X, SUN_Y) < SUN_RADIUS

    # ── Ship budget (Coordinator-exclusive) ───────────────────────────────────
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

    # ── Economy / phase ───────────────────────────────────────────────────────
    @property
    def my_production(self) -> float:
        return sum(p.production for p in self.mine)

    @property
    def enemy_production(self) -> float:
        return sum(p.production for p in self.enemies)

    @property
    def my_total_ships(self) -> float:
        return (sum(p.ships for p in self.mine) +
                sum(f.ships for f in self.fleets if f.owner == self.player))

    @property
    def enemy_total_ships(self) -> float:
        return (sum(p.ships for p in self.enemies) +
                sum(f.ships for f in self.fleets if f.owner != self.player))

    @property
    def neutral_fraction(self) -> float:
        total = len(self.planets)
        return len(self.neutrals) / total if total > 0 else 0.0

    def attack_ratio(self) -> float:
        """Adaptive attack ratio: aggressive when ahead, cautious when behind."""
        my_p  = max(1, self.my_production)
        en_p  = max(1, self.enemy_production)
        adv = my_p / en_p
        if adv > 2.0:
            return 1.1    # dominant — slim margin, convert ships to territory fast
        elif adv > 1.3:
            return 1.2    # winning — confident
        elif adv > 1.0:
            return 1.35   # slight lead — still push
        else:
            return 1.5    # behind — need decisive hits

    def planet_value(self, p: Planet) -> float:
        """Score a planet by expected long-term value: production² / ships_needed."""
        return p.production ** 2 / (p.ships + 1)


# ══════════════════════════════════════════════════════════════════════════════
# AGENTS
# ══════════════════════════════════════════════════════════════════════════════

class DefenseAgent:
    """Reinforce planets with incoming enemy fleets."""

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
                if not gs.hits_sun(src.x, src.y, tx, ty):
                    props.append(Proposal(src.id, angle, send,
                                          priority=10.0, agent='defense', strict=False))
                    shortfall -= send
        return props


class ExpansionAgent:
    """
    Capture neutral planets.
    - Travel-time-aware: garrison grows during flight, so we account for it.
    - 5× bonus for static outer-ring planets (mirrors starter's strategy).
    - Partial sends OK (strict=False): multiple planets coordinate on same target.
    """

    def propose(self, gs: GameState) -> List[Proposal]:
        if not gs.neutrals:
            return []

        en_route: Dict[int, float] = {}
        for f in gs.fleets:
            if f.owner == gs.player:
                for p in gs.neutrals:
                    if gs.fleet_toward(f, p, tol=0.12):
                        en_route[p.id] = en_route.get(p.id, 0) + f.ships

        committed: Dict[int, float] = {}
        src_used:  Dict[int, float] = {}
        props = []

        for src in sorted(gs.mine, key=lambda p: -p.ships):
            for _ in range(MAX_FLEETS_PER_SRC):
                budget = max(0, gs.avail(src.id) - src_used.get(src.id, 0))
                if budget < MIN_FLEET:
                    break

                best_score, best_prop, best_tid = -1.0, None, -1
                for target in gs.neutrals:
                    # Estimate travel time and future garrison
                    angle, tx, ty, t = gs.aim(src.x, src.y, target, max(MIN_FLEET, budget))
                    if gs.hits_sun(src.x, src.y, tx, ty):
                        continue
                    future = target.ships + target.production * t
                    needed = max(MIN_FLEET, int(future) + 1)

                    covered = en_route.get(target.id, 0) + committed.get(target.id, 0)
                    remaining = max(0, needed - covered)
                    if remaining == 0:
                        continue  # already covered

                    send = min(budget, remaining)
                    if send < MIN_FLEET:
                        continue

                    dist = gs.dist(src.x, src.y, tx, ty)
                    prod = target.production
                    score = (prod * prod) / ((dist + 1) * (send + 1))
                    # Static outer-ring planets: 5× bonus (high priority, safe paths)
                    if not gs.is_inner(target):
                        score *= 5.0

                    if score > best_score:
                        best_score = score
                        best_prop = Proposal(src.id, angle, send,
                                             priority=5.0 + score,
                                             agent='expansion', strict=False)
                        best_tid = target.id

                if best_prop is None:
                    break

                props.append(best_prop)
                committed[best_tid] = committed.get(best_tid, 0) + best_prop.ships
                src_used[src.id] = src_used.get(src.id, 0) + best_prop.ships

        return props


class AttackAgent:
    """
    Attack enemy planets.
    - Multi-planet coordination: partial sends accumulate toward same target.
    - Travel-time-aware garrison estimate.
    - More aggressive ratio (1.1–1.5).
    """

    def propose(self, gs: GameState) -> List[Proposal]:
        if not gs.enemies:
            return []

        ratio = gs.attack_ratio()

        en_route: Dict[int, float] = {}
        for f in gs.fleets:
            if f.owner == gs.player:
                for e in gs.enemies:
                    if gs.fleet_toward(f, e, tol=0.12):
                        en_route[e.id] = en_route.get(e.id, 0) + f.ships

        enemies_sorted = sorted(
            gs.enemies,
            key=lambda p: p.production ** 2 / (p.ships + 1),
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
                    # Probe travel time with best-guess fleet size
                    probe = max(MIN_FLEET, min(budget, int(target.ships * ratio) + 1))
                    angle, tx, ty, t = gs.aim(src.x, src.y, target, probe)
                    if gs.hits_sun(src.x, src.y, tx, ty):
                        continue

                    future = target.ships + target.production * t
                    needed = max(MIN_FLEET, int(future * ratio) + 1)
                    already = en_route.get(target.id, 0) + committed.get(target.id, 0)
                    remaining = max(0, needed - already)
                    if remaining == 0:
                        continue  # fully covered

                    # Partial send is allowed — coordinates across source planets
                    send = min(budget, remaining)
                    if send < MIN_FLEET:
                        continue

                    angle, tx, ty, _ = gs.aim(src.x, src.y, target, send)
                    if gs.hits_sun(src.x, src.y, tx, ty):
                        continue

                    dist = gs.dist(src.x, src.y, tx, ty)
                    score = (target.production ** 2) / ((dist + 1) * (send + 1))
                    if score > best_score:
                        best_score = score
                        best_prop = Proposal(src.id, angle, send,
                                             priority=3.0 + score,
                                             agent='attack', strict=False)
                        best_tid = target.id

                if best_prop is None:
                    break

                props.append(best_prop)
                committed[best_tid] = committed.get(best_tid, 0) + best_prop.ships
                src_used[src.id] = src_used.get(src.id, 0) + best_prop.ships

        return props


class BlitzAgent:
    """
    When we have a dominant ship/production advantage, send overwhelming force
    at the highest-value enemy planet to end the game faster.
    Activates when we have 3× enemy ships and 1.5× enemy production.
    """
    SHIP_RATIO    = 3.0
    PROD_RATIO    = 1.5

    def propose(self, gs: GameState) -> List[Proposal]:
        if not gs.enemies:
            return []

        my_s  = gs.my_total_ships
        en_s  = gs.enemy_total_ships
        my_p  = gs.my_production
        en_p  = gs.enemy_production

        if my_s < en_s * self.SHIP_RATIO:
            return []
        if my_p < en_p * self.PROD_RATIO:
            return []

        # Pick the most valuable enemy planet
        target = max(gs.enemies, key=lambda p: p.production ** 2 / (p.ships + 1))

        # Gather all available ships from all our planets
        props = []
        for src in sorted(gs.mine, key=lambda p: -p.ships):
            av = gs.avail(src.id)
            if av < MIN_FLEET:
                continue
            # Send 70% of available ships at target
            send = max(MIN_FLEET, int(av * 0.7))
            angle, tx, ty, _ = gs.aim(src.x, src.y, target, send)
            if not gs.hits_sun(src.x, src.y, tx, ty):
                props.append(Proposal(src.id, angle, send,
                                      priority=6.0, agent='blitz', strict=True))

        return props


class ConsolidationAgent:
    """Move ships from idle low-production planets to high-production ones."""

    def propose(self, gs: GameState) -> List[Proposal]:
        if len(gs.mine) < 2:
            return []

        avg_prod = gs.my_production / max(1, len(gs.mine))
        props = []

        for src in gs.mine:
            av = gs.avail(src.id)
            if av < 8 or src.production >= avg_prod:
                continue
            dest = max(
                (p for p in gs.mine if p.id != src.id),
                key=lambda p: p.production / (gs.dist(src.x, src.y, p.x, p.y) + 1),
                default=None
            )
            if dest is None:
                continue
            send = int(av * 0.65)
            if send < MIN_FLEET:
                continue
            angle, tx, ty, _ = gs.aim(src.x, src.y, dest, send)
            if not gs.hits_sun(src.x, src.y, tx, ty):
                props.append(Proposal(src.id, angle, send,
                                      priority=1.0, agent='consolidation', strict=False))

        return props


# ══════════════════════════════════════════════════════════════════════════════
# COORDINATOR
# ══════════════════════════════════════════════════════════════════════════════

class Coordinator:
    """
    Priority-sorted, budget-enforced allocation:
      strict=True  → skip if insufficient ships (captures)
      strict=False → send min(requested, available) (defense/consolidation)
    """

    def __init__(self):
        self._agents = [
            DefenseAgent(),
            BlitzAgent(),
            ExpansionAgent(),
            AttackAgent(),
            ConsolidationAgent(),
        ]

    def decide(self, gs: GameState) -> List:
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
