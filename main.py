import time
import numpy as np

# Importation des environnements et des algorithmes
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

def evaluate_agent(env, Q_or_pi, is_pi=False, num_episodes=500, max_steps=100):
    """
    Évalue la politique apprise sur un nombre d'épisodes de test de manière déterministe (greedy).
    """
    total_rewards = []
    wins = 0
    total_steps = []

    for _ in range(num_episodes):
        env.reset()
        steps = 0
        while not env.is_game_over() and steps < max_steps:
            s = env.current_state()
            avail = env.available_actions()
            # Sélection greedy de l'action optimale disponible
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
    print("      BENCHMARK COMPLET : EXPÉRIMENTATION SÉQUENTIELLE ALGO PAR ALGO ET JEU PAR JEU")
    print("=" * 85)

    # -------------------------------------------------------------------------
    # 1. LINE WORLD (MDP & Model-Free)
    # -------------------------------------------------------------------------
    print("\n" + "#" * 85)
    print(" [JEU 1/5] LINE WORLD (Longueur = 5)")
    print("#" * 85)
    
    line_mdp = LineWorldMDP(length=5)
    line_mf = LineWorldEnv(length=5)
    line_results = []

    # Value Iteration
    t0 = time.time()
    pi_vi, V_vi, iters_vi = value_iteration(line_mdp, gamma=0.99, theta=1e-6)
    t_vi = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(line_mf, pi_vi, is_pi=True)
    line_results.append(("Value Iteration (DP)", f"{t_vi:.4f}s", f"{iters_vi} itérations", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Policy Iteration
    t0 = time.time()
    pi_pi, V_pi, evals_pi, imps_pi = policy_iteration(line_mdp, gamma=0.99, theta=1e-6)
    t_pi = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(line_mf, pi_pi, is_pi=True)
    line_results.append(("Policy Iteration (DP)", f"{t_pi:.4f}s", f"{imps_pi} amél. ({evals_pi} évals)", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Monte Carlo Control
    t0 = time.time()
    pi_mc, Q_mc = on_policy_first_visit_monte_carlo_control(line_mf, episodes_count=5000, gamma=0.99, epsilon=0.1)
    t_mc = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(line_mf, Q_mc)
    line_results.append(("Monte Carlo (On-Policy)", f"{t_mc:.4f}s", "5000 épisodes", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # SARSA
    t0 = time.time()
    pi_sarsa, Q_sarsa = sarsa(line_mf, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1)
    t_sarsa = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(line_mf, Q_sarsa)
    line_results.append(("SARSA (On-Policy TD)", f"{t_sarsa:.4f}s", "10000 pas", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Q-Learning
    t0 = time.time()
    pi_ql, Q_ql = q_learning(line_mf, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1)
    t_ql = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(line_mf, Q_ql)
    line_results.append(("Q-Learning (Off-Policy TD)", f"{t_ql:.4f}s", "10000 pas", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Dyna-Q
    t0 = time.time()
    pi_dq, Q_dq = dyna_q(line_mf, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1, planning_steps=5)
    t_dq = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(line_mf, Q_dq)
    line_results.append(("Dyna-Q (Planning + TD)", f"{t_dq:.4f}s", "10000 pas (p=5)", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Affichage du tableau pour Line World
    print(f"{'Algorithme':<30} | {'Temps':<10} | {'Détails Entraînement':<25} | {'Score Moyen':<12} | {'Taux Victoire':<12}")
    print("-" * 100)
    for row in line_results:
        print(f"{row[0]:<30} | {row[1]:<10} | {row[2]:<25} | {row[3]:<12} | {row[4]:<12}")


    # -------------------------------------------------------------------------
    # 2. GRID WORLD 4x4
    # -------------------------------------------------------------------------
    print("\n" + "#" * 85)
    print(" [JEU 2/5] GRID WORLD (Grille 4x4)")
    print("#" * 85)
    
    grid_env = GridWorldEnv(width=4, height=4)
    grid_results = []

    # Monte Carlo Control
    t0 = time.time()
    pi_mc, Q_mc = on_policy_first_visit_monte_carlo_control(grid_env, episodes_count=5000, gamma=0.99, epsilon=0.1)
    t_mc = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(grid_env, Q_mc)
    grid_results.append(("Monte Carlo (On-Policy)", f"{t_mc:.4f}s", "5000 épisodes", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # SARSA
    t0 = time.time()
    pi_sarsa, Q_sarsa = sarsa(grid_env, steps_count=15000, gamma=0.99, epsilon=0.1, alpha=0.1)
    t_sarsa = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(grid_env, Q_sarsa)
    grid_results.append(("SARSA (On-Policy TD)", f"{t_sarsa:.4f}s", "15000 pas", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Q-Learning
    t0 = time.time()
    pi_ql, Q_ql = q_learning(grid_env, steps_count=15000, gamma=0.99, epsilon=0.1, alpha=0.1)
    t_ql = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(grid_env, Q_ql)
    grid_results.append(("Q-Learning (Off-Policy TD)", f"{t_ql:.4f}s", "15000 pas", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Dyna-Q
    t0 = time.time()
    pi_dq, Q_dq = dyna_q(grid_env, steps_count=15000, gamma=0.99, epsilon=0.1, alpha=0.1, planning_steps=5)
    t_dq = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(grid_env, Q_dq)
    grid_results.append(("Dyna-Q (Planning + TD)", f"{t_dq:.4f}s", "15000 pas (p=5)", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Affichage du tableau pour Grid World
    print(f"{'Algorithme':<30} | {'Temps':<10} | {'Détails Entraînement':<25} | {'Score Moyen':<12} | {'Taux Victoire':<12}")
    print("-" * 100)
    for row in grid_results:
        print(f"{row[0]:<30} | {row[1]:<10} | {row[2]:<25} | {row[3]:<12} | {row[4]:<12}")


    # -------------------------------------------------------------------------
    # 3. TWO ROUND ROCK PAPER SCISSORS
    # -------------------------------------------------------------------------
    print("\n" + "#" * 85)
    print(" [JEU 3/5] TWO ROUND ROCK PAPER SCISSORS")
    print("#" * 85)
    
    rps_env = TwoRoundRPSEnv()
    rps_results = []

    # Monte Carlo Control
    t0 = time.time()
    pi_mc, Q_mc = on_policy_first_visit_monte_carlo_control(rps_env, episodes_count=5000, gamma=0.95, epsilon=0.1)
    t_mc = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(rps_env, Q_mc)
    rps_results.append(("Monte Carlo (On-Policy)", f"{t_mc:.4f}s", "5000 épisodes", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # SARSA
    t0 = time.time()
    pi_sarsa, Q_sarsa = sarsa(rps_env, steps_count=10000, gamma=0.95, epsilon=0.1, alpha=0.1)
    t_sarsa = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(rps_env, Q_sarsa)
    rps_results.append(("SARSA (On-Policy TD)", f"{t_sarsa:.4f}s", "10000 pas", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Q-Learning
    t0 = time.time()
    pi_ql, Q_ql = q_learning(rps_env, steps_count=10000, gamma=0.95, epsilon=0.1, alpha=0.1)
    t_ql = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(rps_env, Q_ql)
    rps_results.append(("Q-Learning (Off-Policy TD)", f"{t_ql:.4f}s", "10000 pas", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Dyna-Q
    t0 = time.time()
    pi_dq, Q_dq = dyna_q(rps_env, steps_count=10000, gamma=0.95, epsilon=0.1, alpha=0.1, planning_steps=5)
    t_dq = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(rps_env, Q_dq)
    rps_results.append(("Dyna-Q (Planning + TD)", f"{t_dq:.4f}s", "10000 pas (p=5)", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Affichage du tableau pour RPS
    print(f"{'Algorithme':<30} | {'Temps':<10} | {'Détails Entraînement':<25} | {'Score Moyen':<12} | {'Taux Victoire':<12}")
    print("-" * 100)
    for row in rps_results:
        print(f"{row[0]:<30} | {row[1]:<10} | {row[2]:<25} | {row[3]:<12} | {row[4]:<12}")


    # -------------------------------------------------------------------------
    # 4. MONTY HALL PARADOX (LEVEL 1 - 3 PORTES)
    # -------------------------------------------------------------------------
    print("\n" + "#" * 85)
    print(" [JEU 4/5] MONTY HALL (Niveau 1 - 3 Portes)")
    print("#" * 85)
    
    mh1_env = MontyHallLvl1Env()
    mh1_results = []

    # Monte Carlo Control
    t0 = time.time()
    pi_mc, Q_mc = on_policy_first_visit_monte_carlo_control(mh1_env, episodes_count=5000, gamma=0.99, epsilon=0.1)
    t_mc = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh1_env, Q_mc)
    mh1_results.append(("Monte Carlo (On-Policy)", f"{t_mc:.4f}s", "5000 épisodes", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # SARSA
    t0 = time.time()
    pi_sarsa, Q_sarsa = sarsa(mh1_env, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1)
    t_sarsa = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh1_env, Q_sarsa)
    mh1_results.append(("SARSA (On-Policy TD)", f"{t_sarsa:.4f}s", "10000 pas", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Q-Learning
    t0 = time.time()
    pi_ql, Q_ql = q_learning(mh1_env, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1)
    t_ql = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh1_env, Q_ql)
    mh1_results.append(("Q-Learning (Off-Policy TD)", f"{t_ql:.4f}s", "10000 pas", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Dyna-Q
    t0 = time.time()
    pi_dq, Q_dq = dyna_q(mh1_env, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1, planning_steps=5)
    t_dq = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh1_env, Q_dq)
    mh1_results.append(("Dyna-Q (Planning + TD)", f"{t_dq:.4f}s", "10000 pas (p=5)", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Affichage du tableau pour Monty Hall Lvl 1
    print(f"{'Algorithme':<30} | {'Temps':<10} | {'Détails Entraînement':<25} | {'Score Moyen':<12} | {'Taux Victoire':<12}")
    print("-" * 100)
    for row in mh1_results:
        print(f"{row[0]:<30} | {row[1]:<10} | {row[2]:<25} | {row[3]:<12} | {row[4]:<12}")


    # -------------------------------------------------------------------------
    # 5. MONTY HALL PARADOX (LEVEL 2 - 5 PORTES)
    # -------------------------------------------------------------------------
    print("\n" + "#" * 85)
    print(" [JEU 5/5] MONTY HALL (Niveau 2 - 5 Portes)")
    print("#" * 85)
    
    mh2_env = MontyHallLvl2Env()
    mh2_results = []

    # Monte Carlo Control
    t0 = time.time()
    pi_mc, Q_mc = on_policy_first_visit_monte_carlo_control(mh2_env, episodes_count=5000, gamma=0.99, epsilon=0.1)
    t_mc = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh2_env, Q_mc)
    mh2_results.append(("Monte Carlo (On-Policy)", f"{t_mc:.4f}s", "5000 épisodes", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # SARSA
    t0 = time.time()
    pi_sarsa, Q_sarsa = sarsa(mh2_env, steps_count=15000, gamma=0.99, epsilon=0.1, alpha=0.1)
    t_sarsa = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh2_env, Q_sarsa)
    mh2_results.append(("SARSA (On-Policy TD)", f"{t_sarsa:.4f}s", "15000 pas", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Q-Learning
    t0 = time.time()
    pi_ql, Q_ql = q_learning(mh2_env, steps_count=15000, gamma=0.99, epsilon=0.1, alpha=0.1)
    t_ql = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh2_env, Q_ql)
    mh2_results.append(("Q-Learning (Off-Policy TD)", f"{t_ql:.4f}s", "15000 pas", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Dyna-Q
    t0 = time.time()
    pi_dq, Q_dq = dyna_q(mh2_env, steps_count=15000, gamma=0.99, epsilon=0.1, alpha=0.1, planning_steps=5)
    t_dq = time.time() - t0
    mean_r, win_pct, avg_st = evaluate_agent(mh2_env, Q_dq)
    mh2_results.append(("Dyna-Q (Planning + TD)", f"{t_dq:.4f}s", "15000 pas (p=5)", f"{mean_r:.2f}", f"{win_pct:.1f}%"))

    # Affichage du tableau pour Monty Hall Lvl 2
    print(f"{'Algorithme':<30} | {'Temps':<10} | {'Détails Entraînement':<25} | {'Score Moyen':<12} | {'Taux Victoire':<12}")
    print("-" * 100)
    for row in mh2_results:
        print(f"{row[0]:<30} | {row[1]:<10} | {row[2]:<25} | {row[3]:<12} | {row[4]:<12}")

    print("\n" + "=" * 85)
    print(" TOUTES LES EXPÉRIMENTATIONS ET ÉVALUATIONS SONT TERMINÉES AVEC SUCCÈS !")
    print("=" * 85)

if __name__ == "__main__":
    run_benchmarks()
