"""
Local test harness for Orbit Wars multi-agent system.
Run: python test_local.py [num_games]
"""
import sys
from kaggle_environments import make
from main import agent

def run_match(a1, a2, label="", steps=500):
    env = make("orbit_wars", configuration={"episodeSteps": steps}, debug=False)
    env.run([a1, a2])
    final = env.steps[-1]
    r0, r1 = final[0].reward, final[1].reward
    won = r0 > r1
    print(f"  {label}: {'WIN ' if won else 'LOSS'} (us={r0:.1f}, them={r1:.1f})")
    return won

def run_4p(agents, label="", steps=500):
    env = make("orbit_wars", configuration={"episodeSteps": steps}, debug=False)
    env.run(agents)
    final = env.steps[-1]
    rewards = [s.reward for s in final]
    won = rewards[0] == max(rewards)
    print(f"  {label}: {'WIN ' if won else 'LOSS'} rewards={[f'{r:.0f}' for r in rewards]}")
    return won

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10

    print("=" * 55)
    print("ORBIT WARS — Agent Benchmark")
    print("=" * 55)

    # ── 1v1 vs random ─────────────────────────────────────────
    print(f"\n1v1 vs random ({n} games)")
    wins = sum(run_match(agent, "random", f"game {i+1}") for i in range(n))
    print(f"  → Win rate: {wins}/{n} ({100*wins/n:.0f}%)\n")

    # ── 4-player ──────────────────────────────────────────────
    print(f"4-player vs all-random ({n} games)")
    wins4 = sum(run_4p([agent, "random", "random", "random"], f"game {i+1}") for i in range(n))
    print(f"  → Win rate: {wins4}/{n} ({100*wins4/n:.0f}%)\n")

    # ── vs built-in starter agent ─────────────────────────────
    print(f"1v1 vs starter agent ({n} games)")
    wins_s = sum(run_match(agent, "starter", f"game {i+1}") for i in range(n))
    print(f"  → Win rate: {wins_s}/{n} ({100*wins_s/n:.0f}%)\n")

    # ── Self-play sanity check ────────────────────────────────
    print("Self-play (symmetry check, 4 games)")
    p0_wins = 0
    for i in range(4):
        env = make("orbit_wars", configuration={"episodeSteps": 500}, debug=False)
        env.run([agent, agent])
        r = [s.reward for s in env.steps[-1]]
        print(f"  game {i+1}: P0={r[0]:.0f} P1={r[1]:.0f}")
        if r[0] > r[1]:
            p0_wins += 1
    print(f"  → P0 wins {p0_wins}/4 (should be ~50%)\n")
