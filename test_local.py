"""
Local test harness for Orbit Wars multi-agent system.
Run: python test_local.py
"""
from kaggle_environments import make
from main import agent

def run_match(a1, a2, label="", steps=200, verbose=True):
    env = make("orbit_wars", configuration={"episodeSteps": steps}, debug=False)
    env.run([a1, a2])
    final = env.steps[-1]
    rewards = [s.reward for s in final]
    statuses = [s.status for s in final]
    if verbose:
        print(f"{label}")
        for i, (r, s) in enumerate(zip(rewards, statuses)):
            tag = " <-- OUR AGENT" if i == 0 else ""
            print(f"  Player {i}: reward={r:.1f}  status={s}{tag}")
        print()
    return rewards[0] > rewards[1]

def run_4p(a1, a2, a3, a4, label="", steps=200):
    env = make("orbit_wars", configuration={"episodeSteps": steps}, debug=False)
    env.run([a1, a2, a3, a4])
    final = env.steps[-1]
    rewards = [s.reward for s in final]
    print(f"{label}")
    for i, r in enumerate(rewards):
        tag = " <-- OUR AGENT" if i == 0 else ""
        print(f"  Player {i}: reward={r:.1f}{tag}")
    print()
    return rewards[0] == max(rewards)

if __name__ == "__main__":
    print("=" * 60)
    print("ORBIT WARS — Agent Test Suite")
    print("=" * 60)
    print()

    wins = 0
    trials = 5

    print("── 1v1 vs random (5 games) ──────────────────────────────────")
    for i in range(trials):
        w = run_match(agent, "random", label=f"  Game {i+1}")
        if w:
            wins += 1
    print(f"Win rate vs random: {wins}/{trials}\n")

    print("── 4-player vs all random ───────────────────────────────────")
    run_4p(agent, "random", "random", "random", label="  4P Game 1")
    run_4p(agent, "random", "random", "random", label="  4P Game 2")

    print("── 1v1 vs self ──────────────────────────────────────────────")
    run_match(agent, agent, label="  Self-play (should be close)")
