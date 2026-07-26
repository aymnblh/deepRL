import time
import numpy as np

# Importation des environnements et des algorithmes
from envs import (
    LineWorldMDP, LineWorldEnv,
    GridWorldMDP, GridWorldEnv,
    TwoRoundRPSMDP, TwoRoundRPSEnv,
    MontyHallLvl1MDP, MontyHallLvl1Env,
    MontyHallLvl2MDP, MontyHallLvl2Env
)
from algos import (
    value_iteration,
    policy_iteration,
    on_policy_first_visit_monte_carlo_control,
    sarsa,
    q_learning,
    dyna_q
)

def evaluate_agent(env_factory, Q_or_pi, is_pi=False, num_episodes=500, max_steps=100):
    """
    Évalue la politique apprise sur un nombre d'épisodes de test de manière déterministe (greedy).
    """
    total_rewards = []
    wins = 0
    total_steps = []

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
        total_steps.append(steps)
        if sc > 0:
            wins += 1

    return np.mean(total_rewards), (wins / num_episodes) * 100, np.mean(total_steps)

def run_benchmarks():
    print("=" * 85)
    print("      BENCHMARK OPTIMISÉ : EXPÉRIMENTATION AVEC TOUS LES ALGORITHMES SUR TOUS LES JEUX")
    print("=" * 85)

    # -------------------------------------------------------------------------
    # 1. LINE WORLD (MDP & Model-Free)
    # -------------------------------------------------------------------------
    print("\n" + "#" * 85)
    print(" [JEU 1/5] LINE WORLD (Longueur = 5)")
    print("#" * 85)
    
    line_mdp = lambda: LineWorldMDP(length=5)
    line_mf = lambda: LineWorldEnv(length=5)
    line_results = []

    # Value Iteration
    t0 = time.time()
    pi_vi, V_vi, iters_vi = value_iteration(line_mdp(), gamma=0.9, theta=1e-3)
    t_vi = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(line_mf, pi_vi, is_pi=True)
    line_results.append(("Value Iteration (DP)", f"{t_vi:.4f}s", "gamma=0.9, theta=1e-3", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Policy Iteration
    t0 = time.time()
    pi_pi, V_pi, evals_pi, imps_pi = policy_iteration(line_mdp(), gamma=0.9, theta=1e-3)
    t_pi = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(line_mf, pi_pi, is_pi=True)
    line_results.append(("Policy Iteration (DP)", f"{t_pi:.4f}s", "gamma=0.9, theta=1e-3", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Monte Carlo Control
    t0 = time.time()
    pi_mc, Q_mc = on_policy_first_visit_monte_carlo_control(line_mf(), episodes_count=3000, gamma=0.9, epsilon=0.05)
    t_mc = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(line_mf, Q_mc)
    line_results.append(("Monte Carlo (On-Policy)", f"{t_mc:.4f}s", "ep=3000, g=0.9, eps=0.05", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # SARSA
    t0 = time.time()
    pi_sarsa, Q_sarsa = sarsa(line_mf(), steps_count=5000, gamma=0.9, epsilon=0.05, alpha=0.01)
    t_sarsa = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(line_mf, Q_sarsa)
    line_results.append(("SARSA (On-Policy TD)", f"{t_sarsa:.4f}s", "st=5000, g=0.9, a=0.01", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Q-Learning
    t0 = time.time()
    pi_ql, Q_ql = q_learning(line_mf(), steps_count=5000, gamma=0.9, epsilon=0.05, alpha=0.01)
    t_ql = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(line_mf, Q_ql)
    line_results.append(("Q-Learning (Off-Policy TD)", f"{t_ql:.4f}s", "st=5000, g=0.9, a=0.01", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Dyna-Q
    t0 = time.time()
    pi_dq, Q_dq = dyna_q(line_mf(), steps_count=5000, gamma=0.9, epsilon=0.05, alpha=0.01, planning_steps=5)
    t_dq = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(line_mf, Q_dq)
    line_results.append(("Dyna-Q (Planning + TD)", f"{t_dq:.4f}s", "g=0.9, a=0.01, plan=5", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Affichage du tableau pour Line World
    print(f"{'Algorithme':<30} | {'Temps':<10} | {'Hyperparamètres Optimaux':<25} | {'Score Moyen':<12} | {'Taux Victoire':<12}")
    print("-" * 100)
    for row in line_results:
        print(f"{row[0]:<30} | {row[1]:<10} | {row[2]:<25} | {row[3]:<12} | {row[4]:<12}")


    # -------------------------------------------------------------------------
    # 2. GRID WORLD 4x4
    # -------------------------------------------------------------------------
    print("\n" + "#" * 85)
    print(" [JEU 2/5] GRID WORLD (Grille 4x4)")
    print("#" * 85)
    
    grid_mdp = lambda: GridWorldMDP(width=4, height=4)
    grid_mf = lambda: GridWorldEnv(width=4, height=4)
    grid_results = []

    # Value Iteration
    t0 = time.time()
    pi_vi, V_vi, iters_vi = value_iteration(grid_mdp(), gamma=0.9, theta=1e-3)
    t_vi = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(grid_mf, pi_vi, is_pi=True)
    grid_results.append(("Value Iteration (DP)", f"{t_vi:.4f}s", "gamma=0.9, theta=1e-3", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Policy Iteration
    t0 = time.time()
    pi_pi, V_pi, evals_pi, imps_pi = policy_iteration(grid_mdp(), gamma=0.9, theta=1e-3)
    t_pi = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(grid_mf, pi_pi, is_pi=True)
    grid_results.append(("Policy Iteration (DP)", f"{t_pi:.4f}s", "gamma=0.9, theta=1e-3", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Monte Carlo Control
    t0 = time.time()
    pi_mc, Q_mc = on_policy_first_visit_monte_carlo_control(grid_mf(), episodes_count=3000, gamma=0.9, epsilon=0.05)
    t_mc = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(grid_mf, Q_mc)
    grid_results.append(("Monte Carlo (On-Policy)", f"{t_mc:.4f}s", "ep=3000, g=0.9, eps=0.05", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # SARSA
    t0 = time.time()
    pi_sarsa, Q_sarsa = sarsa(grid_mf(), steps_count=5000, gamma=0.9, epsilon=0.05, alpha=0.1)
    t_sarsa = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(grid_mf, Q_sarsa)
    grid_results.append(("SARSA (On-Policy TD)", f"{t_sarsa:.4f}s", "st=5000, g=0.9, a=0.1", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Q-Learning
    t0 = time.time()
    pi_ql, Q_ql = q_learning(grid_mf(), steps_count=5000, gamma=0.9, epsilon=0.05, alpha=0.1)
    t_ql = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(grid_mf, Q_ql)
    grid_results.append(("Q-Learning (Off-Policy TD)", f"{t_ql:.4f}s", "st=5000, g=0.9, a=0.1", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Dyna-Q
    t0 = time.time()
    pi_dq, Q_dq = dyna_q(grid_mf(), steps_count=5000, gamma=0.9, epsilon=0.05, alpha=0.01, planning_steps=5)
    t_dq = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(grid_mf, Q_dq)
    grid_results.append(("Dyna-Q (Planning + TD)", f"{t_dq:.4f}s", "g=0.9, a=0.01, plan=5", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Affichage du tableau pour Grid World
    print(f"{'Algorithme':<30} | {'Temps':<10} | {'Hyperparamètres Optimaux':<25} | {'Score Moyen':<12} | {'Taux Victoire':<12}")
    print("-" * 100)
    for row in grid_results:
        print(f"{row[0]:<30} | {row[1]:<10} | {row[2]:<25} | {row[3]:<12} | {row[4]:<12}")


    # -------------------------------------------------------------------------
    # 3. TWO ROUND ROCK PAPER SCISSORS
    # -------------------------------------------------------------------------
    print("\n" + "#" * 85)
    print(" [JEU 3/5] TWO ROUND ROCK PAPER SCISSORS")
    print("#" * 85)
    
    rps_mdp = lambda: TwoRoundRPSMDP()
    rps_mf = lambda: TwoRoundRPSEnv()
    rps_results = []

    # Value Iteration
    t0 = time.time()
    pi_vi, V_vi, iters_vi = value_iteration(rps_mdp(), gamma=0.99, theta=1e-3)
    t_vi = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(rps_mf, pi_vi, is_pi=True)
    rps_results.append(("Value Iteration (DP)", f"{t_vi:.4f}s", "gamma=0.99, theta=1e-3", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Policy Iteration
    t0 = time.time()
    pi_pi, V_pi, evals_pi, imps_pi = policy_iteration(rps_mdp(), gamma=0.99, theta=1e-3)
    t_pi = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(rps_mf, pi_pi, is_pi=True)
    rps_results.append(("Policy Iteration (DP)", f"{t_pi:.4f}s", "gamma=0.99, theta=1e-3", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Monte Carlo Control
    t0 = time.time()
    pi_mc, Q_mc = on_policy_first_visit_monte_carlo_control(rps_mf(), episodes_count=3000, gamma=0.95, epsilon=0.05)
    t_mc = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(rps_mf, Q_mc)
    rps_results.append(("Monte Carlo (On-Policy)", f"{t_mc:.4f}s", "ep=3000, g=0.95, eps=0.05", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # SARSA
    t0 = time.time()
    pi_sarsa, Q_sarsa = sarsa(rps_mf(), steps_count=5000, gamma=0.99, epsilon=0.2, alpha=0.1)
    t_sarsa = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(rps_mf, Q_sarsa)
    rps_results.append(("SARSA (On-Policy TD)", f"{t_sarsa:.4f}s", "st=5000, g=0.99, a=0.1", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Q-Learning
    t0 = time.time()
    pi_ql, Q_ql = q_learning(rps_mf(), steps_count=10000, gamma=0.9, epsilon=0.05, alpha=0.01)
    t_ql = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(rps_mf, Q_ql)
    rps_results.append(("Q-Learning (Off-Policy TD)", f"{t_ql:.4f}s", "st=10000, g=0.9, a=0.01", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Dyna-Q
    t0 = time.time()
    pi_dq, Q_dq = dyna_q(rps_mf(), steps_count=10000, gamma=0.99, epsilon=0.2, alpha=0.1, planning_steps=10)
    t_dq = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(rps_mf, Q_dq)
    rps_results.append(("Dyna-Q (Planning + TD)", f"{t_dq:.4f}s", "g=0.99, a=0.1, plan=10", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Affichage du tableau pour RPS
    print(f"{'Algorithme':<30} | {'Temps':<10} | {'Hyperparamètres Optimaux':<25} | {'Score Moyen':<12} | {'Taux Victoire':<12}")
    print("-" * 100)
    for row in rps_results:
        print(f"{row[0]:<30} | {row[1]:<10} | {row[2]:<25} | {row[3]:<12} | {row[4]:<12}")


    # -------------------------------------------------------------------------
    # 4. MONTY HALL PARADOX (LEVEL 1 - 3 PORTES)
    # -------------------------------------------------------------------------
    print("\n" + "#" * 85)
    print(" [JEU 4/5] MONTY HALL (Niveau 1 - 3 Portes)")
    print("#" * 85)
    
    mh1_mdp = lambda: MontyHallLvl1MDP()
    mh1_mf = lambda: MontyHallLvl1Env()
    mh1_results = []

    # Value Iteration
    t0 = time.time()
    pi_vi, V_vi, iters_vi = value_iteration(mh1_mdp(), gamma=0.99, theta=1e-3)
    t_vi = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh1_mf, pi_vi, is_pi=True)
    mh1_results.append(("Value Iteration (DP)", f"{t_vi:.4f}s", "gamma=0.99, theta=1e-3", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Policy Iteration
    t0 = time.time()
    pi_pi, V_pi, evals_pi, imps_pi = policy_iteration(mh1_mdp(), gamma=0.99, theta=1e-3)
    t_pi = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh1_mf, pi_pi, is_pi=True)
    mh1_results.append(("Policy Iteration (DP)", f"{t_pi:.4f}s", "gamma=0.99, theta=1e-3", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Monte Carlo Control
    t0 = time.time()
    pi_mc, Q_mc = on_policy_first_visit_monte_carlo_control(mh1_mf(), episodes_count=7000, gamma=0.9, epsilon=0.05)
    t_mc = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh1_mf, Q_mc)
    mh1_results.append(("Monte Carlo (On-Policy)", f"{t_mc:.4f}s", "ep=7000, g=0.9, eps=0.05", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # SARSA
    t0 = time.time()
    pi_sarsa, Q_sarsa = sarsa(mh1_mf(), steps_count=5000, gamma=0.99, epsilon=0.05, alpha=0.01)
    t_sarsa = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh1_mf, Q_sarsa)
    mh1_results.append(("SARSA (On-Policy TD)", f"{t_sarsa:.4f}s", "st=5000, g=0.99, a=0.01", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Q-Learning
    t0 = time.time()
    pi_ql, Q_ql = q_learning(mh1_mf(), steps_count=20000, gamma=0.99, epsilon=0.2, alpha=0.01)
    t_ql = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh1_mf, Q_ql)
    mh1_results.append(("Q-Learning (Off-Policy TD)", f"{t_ql:.4f}s", "st=20000, g=0.99, a=0.01", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Dyna-Q
    t0 = time.time()
    pi_dq, Q_dq = dyna_q(mh1_mf(), steps_count=10000, gamma=0.99, epsilon=0.2, alpha=0.3, planning_steps=10)
    t_dq = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh1_mf, Q_dq)
    mh1_results.append(("Dyna-Q (Planning + TD)", f"{t_dq:.4f}s", "g=0.99, a=0.3, plan=10", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Affichage du tableau pour Monty Hall Lvl 1
    print(f"{'Algorithme':<30} | {'Temps':<10} | {'Hyperparamètres Optimaux':<25} | {'Score Moyen':<12} | {'Taux Victoire':<12}")
    print("-" * 100)
    for row in mh1_results:
        print(f"{row[0]:<30} | {row[1]:<10} | {row[2]:<25} | {row[3]:<12} | {row[4]:<12}")


    # -------------------------------------------------------------------------
    # 5. MONTY HALL PARADOX (LEVEL 2 - 5 PORTES)
    # -------------------------------------------------------------------------
    print("\n" + "#" * 85)
    print(" [JEU 5/5] MONTY HALL (Niveau 2 - 5 Portes)")
    print("#" * 85)
    
    mh2_mdp = lambda: MontyHallLvl2MDP()
    mh2_mf = lambda: MontyHallLvl2Env()
    mh2_results = []

    # Value Iteration
    t0 = time.time()
    pi_vi, V_vi, iters_vi = value_iteration(mh2_mdp(), gamma=0.99, theta=1e-3)
    t_vi = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh2_mf, pi_vi, is_pi=True)
    mh2_results.append(("Value Iteration (DP)", f"{t_vi:.4f}s", "gamma=0.99, theta=1e-3", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Policy Iteration
    t0 = time.time()
    pi_pi, V_pi, evals_pi, imps_pi = policy_iteration(mh2_mdp(), gamma=0.99, theta=1e-3)
    t_pi = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh2_mf, pi_pi, is_pi=True)
    mh2_results.append(("Policy Iteration (DP)", f"{t_pi:.4f}s", "gamma=0.99, theta=1e-3", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Monte Carlo Control
    t0 = time.time()
    pi_mc, Q_mc = on_policy_first_visit_monte_carlo_control(mh2_mf(), episodes_count=3000, gamma=0.99, epsilon=0.05)
    t_mc = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh2_mf, Q_mc)
    mh2_results.append(("Monte Carlo (On-Policy)", f"{t_mc:.4f}s", "ep=3000, g=0.99, eps=0.05", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # SARSA
    t0 = time.time()
    pi_sarsa, Q_sarsa = sarsa(mh2_mf(), steps_count=5000, gamma=0.95, epsilon=0.1, alpha=0.01)
    t_sarsa = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh2_mf, Q_sarsa)
    mh2_results.append(("SARSA (On-Policy TD)", f"{t_sarsa:.4f}s", "st=5000, g=0.95, a=0.01", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Q-Learning
    t0 = time.time()
    pi_ql, Q_ql = q_learning(mh2_mf(), steps_count=20000, gamma=0.9, epsilon=0.2, alpha=0.3)
    t_ql = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh2_mf, Q_ql)
    mh2_results.append(("Q-Learning (Off-Policy TD)", f"{t_ql:.4f}s", "st=20000, g=0.9, a=0.3", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Dyna-Q
    t0 = time.time()
    pi_dq, Q_dq = dyna_q(mh2_mf(), steps_count=15000, gamma=0.99, epsilon=0.1, alpha=0.3, planning_steps=10)
    t_dq = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh2_mf, Q_dq)
    mh2_results.append(("Dyna-Q (Planning + TD)", f"{t_dq:.4f}s", "g=0.99, a=0.3, plan=10", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Affichage du tableau pour Monty Hall Lvl 2
    print(f"{'Algorithme':<30} | {'Temps':<10} | {'Hyperparamètres Optimaux':<25} | {'Score Moyen':<12} | {'Taux Victoire':<12}")
    print("-" * 100)
    for row in mh2_results:
        print(f"{row[0]:<30} | {row[1]:<10} | {row[2]:<25} | {row[3]:<12} | {row[4]:<12}")

    print("\n" + "=" * 85)
    print(" TOUTES LES EXPÉRIMENTATIONS OPTIMISÉES SONT TERMINÉES AVEC SUCCÈS !")
    print("=" * 85)

if __name__ == "__main__":
    run_benchmarks()
