import numpy as np
import matplotlib.pyplot as plt
import time

# Importation de tes bibliothèques de projet
from envs import LineWorldMDP, GridWorldEnv, TwoRoundRPSEnv, MontyHallLvl1Env, MontyHallLvl2Env
from algos import (
    value_iteration, policy_iteration,
    on_policy_first_visit_monte_carlo_control,
    q_learning, sarsa, dyna_q
)

def run_global_experiments():
    print("========================================================")
    print(" LANCEMENT DES EXPÉRIMENTATIONS - DEEP RL PROJECT")
    print("========================================================")

    # -----------------------------------------------------------------
    # 1. Test sur le Line World (Programmation Dynamique)
    # -----------------------------------------------------------------
    print("\n--- [1] Test Programmation Dynamique sur LineWorld ---")
    line_env = LineWorldMDP(length=5)
    
    # Value Iteration
    start_time = time.time()
    pi_vi, V_vi, iters_vi = value_iteration(line_env, gamma=0.99, theta=1e-6)
    elapsed_vi = time.time() - start_time
    print(f"Value Iteration -> Itérations: {iters_vi} | Temps: {elapsed_vi:.4f}s")
    print(f"V(s) optimal : {np.round(V_vi, 4)}")

    # Policy Iteration
    start_time = time.time()
    pi_pi, V_pi, evals_pi, imps_pi = policy_iteration(line_env, gamma=0.99, theta=1e-6)
    elapsed_pi = time.time() - start_time
    print(f"Policy Iteration -> Améliorations: {imps_pi} | Évaluations: {evals_pi} | Temps: {elapsed_pi:.4f}s")

    # -----------------------------------------------------------------
    # 2. Test sur le Grid World (Q-Learning / TD Learning / Monte Carlo)
    # -----------------------------------------------------------------
    print("\n--- [2] Test Q-Learning & Monte Carlo sur GridWorld (4x4) ---")
    grid_env = GridWorldEnv(width=4, height=4)
    
    start_time = time.time()
    pi_q, Q_q = q_learning(grid_env, steps_count=15000, gamma=0.99, epsilon=0.1, alpha=0.1)
    elapsed_q = time.time() - start_time
    print(f"Q-Learning entraîné en {elapsed_q:.4f}s sur 15000 pas.")

    start_time = time.time()
    pi_mc, Q_mc = on_policy_first_visit_monte_carlo_control(grid_env, episodes_count=5000, gamma=0.99, epsilon=0.1)
    elapsed_mc = time.time() - start_time
    print(f"Monte Carlo (First Visit) entraîné en {elapsed_mc:.4f}s sur 5000 épisodes.")

    # -----------------------------------------------------------------
    # 3. Test sur le Two Round Rock Paper Scissors
    # -----------------------------------------------------------------
    print("\n--- [3] Test SARSA sur Two Round Rock Paper Scissors ---")
    rps_env = TwoRoundRPSEnv()
    
    start_time = time.time()
    pi_rps, Q_rps = sarsa(rps_env, steps_count=10000, gamma=0.95, epsilon=0.1, alpha=0.1)
    elapsed_rps = time.time() - start_time
    print(f"SARSA entraîné sur le jeu RPS en {elapsed_rps:.4f}s.")

    # -----------------------------------------------------------------
    # 4. Test sur Monty Hall (Niveau 1)
    # -----------------------------------------------------------------
    print("\n--- [4] Test Q-Learning sur Monty Hall (Niveau 1 - 3 portes) ---")
    mh1_env = MontyHallLvl1Env()
    
    start_time = time.time()
    pi_mh1, Q_mh1 = q_learning(mh1_env, steps_count=10000, gamma=0.99, epsilon=0.1, alpha=0.1)
    elapsed_mh1 = time.time() - start_time
    print(f"Q-Learning entraîné sur Monty Hall Lvl 1 en {elapsed_mh1:.4f}s.")

    # -----------------------------------------------------------------
    # 5. Test sur Monty Hall (Niveau 2) avec Dyna-Q (Planning)
    # -----------------------------------------------------------------
    print("\n--- [5] Test Dyna-Q sur Monty Hall (Niveau 2 - 5 portes) ---")
    mh2_env = MontyHallLvl2Env()
    
    start_time = time.time()
    pi_mh2, Q_mh2 = dyna_q(mh2_env, steps_count=15000, gamma=0.99, epsilon=0.1, alpha=0.1, planning_steps=5)
    elapsed_mh2 = time.time() - start_time
    print(f"Dyna-Q entraîné sur Monty Hall Lvl 2 en {elapsed_mh2:.4f}s.")

    print("\n========================================================")
    print(" TOUTES LES EXPÉRIMENTATIONS SONT TERMINÉES AVEC SUCCÈS !")
    print("========================================================")

if __name__ == "__main__":
    run_global_experiments()
