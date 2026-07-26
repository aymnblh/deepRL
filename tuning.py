import numpy as np
import time
import itertools

from envs import (
    LineWorldMDP, LineWorldEnv,
    GridWorldEnv,
    TwoRoundRPSEnv,
    MontyHallLvl1Env,
    MontyHallLvl2Env
)
from algos import (
    value_iteration,
    policy_iteration,
    on_policy_first_visit_monte_carlo_control,
    sarsa,
    q_learning,
    dyna_q
)

# =====================================================================
# ÉVALUATION GREEDY
# =====================================================================
def evaluate_agent(env_factory, Q_or_pi, num_episodes=300, max_steps=100):
    total_rewards = []
    wins = 0
    for _ in range(num_episodes):
        env = env_factory()
        steps = 0
        while not env.is_game_over() and steps < max_steps:
            s = env.current_state()
            avail = env.available_actions()
            best_a = max(avail, key=lambda a: Q_or_pi[s, a])
            env.step(best_a)
            steps += 1
        sc = env.score()
        total_rewards.append(sc)
        if sc > 0:
            wins += 1
    return round(np.mean(total_rewards), 4), round((wins / num_episodes) * 100, 1)


# =====================================================================
# AFFICHAGE TABLEAUX
# =====================================================================
def print_header(title):
    print("\n" + "=" * 100)
    print(f"  {title}")
    print("=" * 100)

def print_subheader(title):
    print("\n" + "-" * 80)
    print(f"  >> {title}")
    print("-" * 80)

def print_combo_result(params_str, score, win_pct, elapsed):
    print(f"  {params_str:<60} | Score: {score:>6} | Victoire: {win_pct:>6}% | Temps: {elapsed:.3f}s")

def print_top5(results, param_keys):
    sorted_results = sorted(results, key=lambda x: (x['score'], x['win_pct']), reverse=True)[:5]
    print(f"\n  {'':5} {'Rang':<6}", end="")
    for k in param_keys:
        print(f"  {k:<16}", end="")
    print(f"  {'Score':<8}  {'Victoire':<10}  {'Temps'}")
    print("  " + "-" * (6 + 18 * len(param_keys) + 30))
    for i, r in enumerate(sorted_results):
        print(f"  {'':5} {'#'+str(i+1):<6}", end="")
        for k in param_keys:
            print(f"  {str(r['params'][k]):<16}", end="")
        print(f"  {r['score']:<8}  {str(r['win_pct'])+'%':<10}  {r['elapsed']:.3f}s")

# =====================================================================
# GRILLES DE PARAMÈTRES
# =====================================================================
GAMMAS    = [0.90, 0.95, 0.99]
THETAS    = [1e-3, 1e-5, 1e-7]
EPSILONS  = [0.05, 0.1, 0.2]
ALPHAS    = [0.01, 0.1, 0.3]
STEPS     = [5000, 10000, 20000]
EPISODES  = [3000, 7000, 15000]
PLANNINGS = [5, 10, 20]

# =====================================================================
# BEST PARAMS GLOBAL (collecte finale)
# =====================================================================
best_global = {}  # { (jeu, algo): {params, score, win_pct} }


# =====================================================================
# FONCTIONS DE TUNING PAR ALGO
# =====================================================================

def tune_value_iteration(env_factory_mdp, env_factory_mf, game_name):
    algo = "Value Iteration (DP)"
    print_subheader(f"{algo} sur {game_name}")
    results = []
    param_keys = ["gamma", "theta"]
    combos = list(itertools.product(GAMMAS, THETAS))
    print(f"  {len(combos)} combinaisons à tester...\n")

    for gamma, theta in combos:
        env_mdp = env_factory_mdp()
        t0 = time.time()
        pi, V, iters = value_iteration(env_mdp, gamma=gamma, theta=theta)
        elapsed = time.time() - t0
        score, win_pct = evaluate_agent(env_factory_mf, pi)
        params_str = f"gamma={gamma}  theta={theta:.0e}  ({iters} iters)"
        print_combo_result(params_str, score, win_pct, elapsed)
        results.append({'params': {'gamma': gamma, 'theta': theta}, 'score': score, 'win_pct': win_pct, 'elapsed': elapsed})

    print(f"\n  [TOP 5] Meilleures configs pour {algo} sur {game_name} :")
    print_top5(results, param_keys)
    best = sorted(results, key=lambda x: (x['score'], x['win_pct']), reverse=True)[0]
    best_global[(game_name, algo)] = best
    return results


def tune_policy_iteration(env_factory_mdp, env_factory_mf, game_name):
    algo = "Policy Iteration (DP)"
    print_subheader(f"{algo} sur {game_name}")
    results = []
    param_keys = ["gamma", "theta"]
    combos = list(itertools.product(GAMMAS, THETAS))
    print(f"  {len(combos)} combinaisons à tester...\n")

    for gamma, theta in combos:
        env_mdp = env_factory_mdp()
        t0 = time.time()
        pi, V, evals, imps = policy_iteration(env_mdp, gamma=gamma, theta=theta)
        elapsed = time.time() - t0
        score, win_pct = evaluate_agent(env_factory_mf, pi)
        params_str = f"gamma={gamma}  theta={theta:.0e}  ({imps} amél, {evals} évals)"
        print_combo_result(params_str, score, win_pct, elapsed)
        results.append({'params': {'gamma': gamma, 'theta': theta}, 'score': score, 'win_pct': win_pct, 'elapsed': elapsed})

    print(f"\n  [TOP 5] Meilleures configs pour {algo} sur {game_name} :")
    print_top5(results, param_keys)
    best = sorted(results, key=lambda x: (x['score'], x['win_pct']), reverse=True)[0]
    best_global[(game_name, algo)] = best
    return results


def tune_monte_carlo(env_factory, game_name):
    algo = "Monte Carlo (On-Policy)"
    print_subheader(f"{algo} sur {game_name}")
    results = []
    param_keys = ["episodes", "gamma", "epsilon"]
    combos = list(itertools.product(EPISODES, GAMMAS, EPSILONS))
    print(f"  {len(combos)} combinaisons à tester...\n")

    for episodes, gamma, epsilon in combos:
        env = env_factory()
        t0 = time.time()
        pi, Q = on_policy_first_visit_monte_carlo_control(env, episodes_count=episodes, gamma=gamma, epsilon=epsilon)
        elapsed = time.time() - t0
        score, win_pct = evaluate_agent(env_factory, Q)
        params_str = f"episodes={episodes:<6}  gamma={gamma}  epsilon={epsilon}"
        print_combo_result(params_str, score, win_pct, elapsed)
        results.append({'params': {'episodes': episodes, 'gamma': gamma, 'epsilon': epsilon}, 'score': score, 'win_pct': win_pct, 'elapsed': elapsed})

    print(f"\n  [TOP 5] Meilleures configs pour {algo} sur {game_name} :")
    print_top5(results, param_keys)
    best = sorted(results, key=lambda x: (x['score'], x['win_pct']), reverse=True)[0]
    best_global[(game_name, algo)] = best
    return results


def tune_sarsa(env_factory, game_name):
    algo = "SARSA (On-Policy TD)"
    print_subheader(f"{algo} sur {game_name}")
    results = []
    param_keys = ["steps", "gamma", "epsilon", "alpha"]
    combos = list(itertools.product(STEPS, GAMMAS, EPSILONS, ALPHAS))
    print(f"  {len(combos)} combinaisons à tester...\n")

    for steps, gamma, epsilon, alpha in combos:
        env = env_factory()
        t0 = time.time()
        pi, Q = sarsa(env, steps_count=steps, gamma=gamma, epsilon=epsilon, alpha=alpha)
        elapsed = time.time() - t0
        score, win_pct = evaluate_agent(env_factory, Q)
        params_str = f"steps={steps:<6}  gamma={gamma}  eps={epsilon}  alpha={alpha}"
        print_combo_result(params_str, score, win_pct, elapsed)
        results.append({'params': {'steps': steps, 'gamma': gamma, 'epsilon': epsilon, 'alpha': alpha}, 'score': score, 'win_pct': win_pct, 'elapsed': elapsed})

    print(f"\n  [TOP 5] Meilleures configs pour {algo} sur {game_name} :")
    print_top5(results, param_keys)
    best = sorted(results, key=lambda x: (x['score'], x['win_pct']), reverse=True)[0]
    best_global[(game_name, algo)] = best
    return results


def tune_q_learning(env_factory, game_name):
    algo = "Q-Learning (Off-Policy TD)"
    print_subheader(f"{algo} sur {game_name}")
    results = []
    param_keys = ["steps", "gamma", "epsilon", "alpha"]
    combos = list(itertools.product(STEPS, GAMMAS, EPSILONS, ALPHAS))
    print(f"  {len(combos)} combinaisons à tester...\n")

    for steps, gamma, epsilon, alpha in combos:
        env = env_factory()
        t0 = time.time()
        pi, Q = q_learning(env, steps_count=steps, gamma=gamma, epsilon=epsilon, alpha=alpha)
        elapsed = time.time() - t0
        score, win_pct = evaluate_agent(env_factory, Q)
        params_str = f"steps={steps:<6}  gamma={gamma}  eps={epsilon}  alpha={alpha}"
        print_combo_result(params_str, score, win_pct, elapsed)
        results.append({'params': {'steps': steps, 'gamma': gamma, 'epsilon': epsilon, 'alpha': alpha}, 'score': score, 'win_pct': win_pct, 'elapsed': elapsed})

    print(f"\n  [TOP 5] Meilleures configs pour {algo} sur {game_name} :")
    print_top5(results, param_keys)
    best = sorted(results, key=lambda x: (x['score'], x['win_pct']), reverse=True)[0]
    best_global[(game_name, algo)] = best
    return results


def tune_dyna_q(env_factory, game_name):
    algo = "Dyna-Q (Planning + TD)"
    print_subheader(f"{algo} sur {game_name}")
    results = []
    param_keys = ["gamma", "epsilon", "alpha", "planning"]
    combos = list(itertools.product(GAMMAS, EPSILONS, ALPHAS, PLANNINGS))
    print(f"  {len(combos)} combinaisons à tester...\n")

    for gamma, epsilon, alpha, planning in combos:
        env = env_factory()
        t0 = time.time()
        pi, Q = dyna_q(env, steps_count=10000, gamma=gamma, epsilon=epsilon, alpha=alpha, planning_steps=planning)
        elapsed = time.time() - t0
        score, win_pct = evaluate_agent(env_factory, Q)
        params_str = f"gamma={gamma}  eps={epsilon}  alpha={alpha}  planning={planning}"
        print_combo_result(params_str, score, win_pct, elapsed)
        results.append({'params': {'gamma': gamma, 'epsilon': epsilon, 'alpha': alpha, 'planning': planning}, 'score': score, 'win_pct': win_pct, 'elapsed': elapsed})

    print(f"\n  [TOP 5] Meilleures configs pour {algo} sur {game_name} :")
    print_top5(results, param_keys)
    best = sorted(results, key=lambda x: (x['score'], x['win_pct']), reverse=True)[0]
    best_global[(game_name, algo)] = best
    return results


# =====================================================================
# MAIN
# =====================================================================
def run_tuning():
    total_start = time.time()

    # ----------------------------------------------------------------
    print_header("JEU 1/5 : LINE WORLD (Longueur = 5)")
    lw_mdp   = lambda: LineWorldMDP(length=5)
    lw_mf    = lambda: LineWorldEnv(length=5)
    tune_value_iteration(lw_mdp, lw_mf, "LineWorld")
    tune_policy_iteration(lw_mdp, lw_mf, "LineWorld")
    tune_monte_carlo(lw_mf, "LineWorld")
    tune_sarsa(lw_mf, "LineWorld")
    tune_q_learning(lw_mf, "LineWorld")
    tune_dyna_q(lw_mf, "LineWorld")

    # ----------------------------------------------------------------
    print_header("JEU 2/5 : GRID WORLD (Grille 4x4)")
    gw = lambda: GridWorldEnv(width=4, height=4)
    tune_monte_carlo(gw, "GridWorld")
    tune_sarsa(gw, "GridWorld")
    tune_q_learning(gw, "GridWorld")
    tune_dyna_q(gw, "GridWorld")

    # ----------------------------------------------------------------
    print_header("JEU 3/5 : TWO ROUND ROCK PAPER SCISSORS")
    rps = lambda: TwoRoundRPSEnv()
    tune_monte_carlo(rps, "TwoRoundRPS")
    tune_sarsa(rps, "TwoRoundRPS")
    tune_q_learning(rps, "TwoRoundRPS")
    tune_dyna_q(rps, "TwoRoundRPS")

    # ----------------------------------------------------------------
    print_header("JEU 4/5 : MONTY HALL (Niveau 1 - 3 Portes)")
    mh1 = lambda: MontyHallLvl1Env()
    tune_monte_carlo(mh1, "MontyHallLvl1")
    tune_sarsa(mh1, "MontyHallLvl1")
    tune_q_learning(mh1, "MontyHallLvl1")
    tune_dyna_q(mh1, "MontyHallLvl1")

    # ----------------------------------------------------------------
    print_header("JEU 5/5 : MONTY HALL (Niveau 2 - 5 Portes)")
    mh2 = lambda: MontyHallLvl2Env()
    tune_monte_carlo(mh2, "MontyHallLvl2")
    tune_sarsa(mh2, "MontyHallLvl2")
    tune_q_learning(mh2, "MontyHallLvl2")
    tune_dyna_q(mh2, "MontyHallLvl2")

    # ----------------------------------------------------------------
    # RÉCAPITULATIF GLOBAL DES MEILLEURS PARAMÈTRES
    # ----------------------------------------------------------------
    total_elapsed = time.time() - total_start
    print("\n\n" + "#" * 100)
    print("  RÉCAPITULATIF GLOBAL — MEILLEURS PARAMÈTRES PAR JEU ET PAR ALGORITHME")
    print("#" * 100)
    print(f"\n  {'Jeu':<18} {'Algorithme':<28} {'Meilleurs Paramètres':<45} {'Score':<8} {'Victoire'}")
    print("  " + "-" * 115)
    for (game, algo), data in best_global.items():
        params_str = "  ".join(f"{k}={v}" for k, v in data['params'].items())
        print(f"  {game:<18} {algo:<28} {params_str:<45} {data['score']:<8} {data['win_pct']}%")

    print(f"\n\n  Durée totale du tuning : {total_elapsed:.1f} secondes")
    print("#" * 100)


if __name__ == "__main__":
    run_tuning()
