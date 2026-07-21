import numpy as np
import random


# =====================================================================
# UTILITAIRE PARTAGÉ
# =====================================================================
def choose_action_epsilon_greedy(Q: np.ndarray, s: int, epsilon: float, available_actions: list) -> int:
    """Fonction utilitaire pour choisir une action selon la politique epsilon-greedy."""
    if np.random.random() < epsilon:
        return np.random.choice(available_actions)
    # Greedy : choisir la meilleure action parmi celles disponibles uniquement
    q_values = [(Q[s, a], a) for a in available_actions]
    return max(q_values, key=lambda x: x[0])[1]


# =====================================================================
# PROGRAMMATION DYNAMIQUE
# =====================================================================

def value_iteration(env, gamma: float = 0.99, theta: float = 1e-6):
    """
    Algorithme Value Iteration applicable à n'importe quel env respectant MDPEnv.
    """
    S, A, R, p, T = env.S, env.A, env.R, env.p, env.T
    V = np.zeros(len(S))

    iterations = 0
    while True:
        delta = 0.0
        iterations += 1
        for s in range(len(S)):
            if s in T:
                continue
            v_old = V[s]

            action_values = []
            for a in range(len(A)):
                q_sa = 0.0
                for s_prime in range(len(S)):
                    for r_idx in range(len(R)):
                        q_sa += p[s, a, s_prime, r_idx] * (R[r_idx] + gamma * V[s_prime])
                action_values.append(q_sa)

            V[s] = max(action_values)
            delta = max(delta, abs(V[s] - v_old))

        if delta < theta:
            break

    # Extraction de la politique
    pi = np.zeros((len(S), len(A)))
    for s in range(len(S)):
        if s in T:
            continue
        best_a = -1
        best_val = -float('inf')
        for a in range(len(A)):
            q_sa = 0.0
            for s_prime in range(len(S)):
                for r_idx in range(len(R)):
                    q_sa += p[s, a, s_prime, r_idx] * (R[r_idx] + gamma * V[s_prime])
            if q_sa > best_val:
                best_val = q_sa
                best_a = a
        pi[s, best_a] = 1.0

    return pi, V, iterations


def policy_iteration(env, gamma: float = 0.99, theta: float = 1e-6):
    """
    Algorithme Policy Iteration applicable à n'importe quel env respectant MDPEnv.
    """
    S, A, R, p, T = env.S, env.A, env.R, env.p, env.T
    V = np.zeros(len(S))
    pi = np.ones((len(S), len(A))) / len(A)

    num_eval_steps = 0
    num_improvements = 0

    while True:
        # Policy Evaluation
        while True:
            delta = 0.0
            num_eval_steps += 1
            for s in range(len(S)):
                if s in T:
                    continue
                v_old = V[s]
                v_new = 0.0
                for a in range(len(A)):
                    for s_prime in range(len(S)):
                        for r_idx in range(len(R)):
                            v_new += pi[s, a] * p[s, a, s_prime, r_idx] * (R[r_idx] + gamma * V[s_prime])
                V[s] = v_new
                delta = max(delta, abs(V[s] - v_old))
            if delta < theta:
                break

        # Policy Improvement
        policy_stable = True
        num_improvements += 1
        for s in range(len(S)):
            if s in T:
                continue
            old_action = np.argmax(pi[s])

            best_a = -1
            best_val = -float('inf')
            for a in range(len(A)):
                q_sa = 0.0
                for s_prime in range(len(S)):
                    for r_idx in range(len(R)):
                        q_sa += p[s, a, s_prime, r_idx] * (R[r_idx] + gamma * V[s_prime])
                if q_sa > best_val:
                    best_val = q_sa
                    best_a = a

            pi[s, :] = 0.0
            pi[s, best_a] = 1.0

            if old_action != best_a:
                policy_stable = False

        if policy_stable:
            break

    return pi, V, num_eval_steps, num_improvements


# =====================================================================
# MONTE CARLO
# =====================================================================

def on_policy_first_visit_monte_carlo_control(
    env,
    episodes_count: int = 10000,
    gamma: float = 0.99,
    epsilon: float = 0.1
):
    """
    Algorithme de contrôle Monte Carlo "First Visit" (On-Policy).
    Apprend la politique optimale en jouant des épisodes complets.
    """
    # 1. Initialisation de la table Q(s, a) et des compteurs de visites
    Q = np.random.random((env.maximum_states_count(), env.maximum_actions_count()))
    Q_counts = np.zeros((env.maximum_states_count(), env.maximum_actions_count()))

    # 2. Initialisation de la politique pi (équiprobable au début)
    pi = np.ones((env.maximum_states_count(), env.maximum_actions_count())) / env.maximum_actions_count()

    trajectory_states = []
    trajectory_actions = []
    trajectory_rewards = []

    for it in range(episodes_count):
        env.reset()
        trajectory_states.clear()
        trajectory_actions.clear()
        trajectory_rewards.clear()

        # 3. Génération d'un épisode complet
        while not env.is_game_over():
            s = env.current_state()
            a_probs = pi[s]

            # Choix de l'action selon la politique epsilon-greedy
            a = np.random.choice(env.available_actions(), p=a_probs)

            prev_score = env.score()
            env.step(a)
            r = env.score() - prev_score

            trajectory_states.append(s)
            trajectory_actions.append(a)
            trajectory_rewards.append(r)

        # Gestion de la valeur de l'état terminal
        if env.is_game_over():
            Q[env.current_state(), :] = 0.0

        G = 0.0
        t = len(trajectory_states) - 1

        # 4. Parcours de l'épisode à l'envers (backward) pour calculer le gain G
        for s, a, r in zip(reversed(trajectory_states), reversed(trajectory_actions), reversed(trajectory_rewards)):
            G = gamma * G + r

            # 5. Condition "First-Visit"
            if (s, a) not in zip(trajectory_states[:t], trajectory_actions[:t]):

                # Mise à jour incrémentale de la moyenne de Q(s, a)
                Q[s, a] = (Q[s, a] * Q_counts[s, a] + G) / (Q_counts[s, a] + 1)
                Q_counts[s, a] += 1

                # 6. Amélioration de la politique (Epsilon-Greedy)
                best_a = np.argmax(Q[s])
                pi[s, :] = epsilon / env.maximum_actions_count()
                pi[s, best_a] = 1.0 - epsilon + (epsilon / env.maximum_actions_count())

            t -= 1

    return pi, Q


# =====================================================================
# TD LEARNING
# =====================================================================

def sarsa(
    env,
    steps_count: int = 10000,
    gamma: float = 0.99,
    epsilon: float = 0.05,
    alpha: float = 0.1
):
    """
    Algorithme SARSA (State-Action-Reward-State-Action).
    Mise à jour des valeurs Q(s,a) à chaque étape (Temporal Difference).
    """
    # 1. Initialisation de la table Q(s, a)
    Q = np.random.random((env.maximum_states_count(), env.maximum_actions_count()))

    total_steps = 0

    # 2. Boucle principale basée sur un nombre total d'étapes (et non d'épisodes)
    while total_steps < steps_count:
        env.reset()

        s = env.current_state()
        # Choix de la première action A
        a = choose_action_epsilon_greedy(Q, s, epsilon, env.available_actions())

        # 3. Boucle de l'épisode
        while not env.is_game_over() and total_steps < steps_count:
            prev_score = env.score()

            # L'agent effectue l'action A et observe R et S'
            env.step(a)
            total_steps += 1
            r = env.score() - prev_score

            s_p = env.current_state()

            # Choix de la prochaine action A' depuis S'
            if env.is_game_over():
                Q[s_p, :] = 0.0
                a_p = 0  # Action factice car le jeu est terminé
                q_s_p_a_p = 0.0
            else:
                a_p = choose_action_epsilon_greedy(Q, s_p, epsilon, env.available_actions())
                q_s_p_a_p = Q[s_p, a_p]

            # 4. Mise à jour SARSA (Temporal Difference)
            Q[s, a] = (1.0 - alpha) * Q[s, a] + alpha * (r + gamma * q_s_p_a_p)

            # 5. On avance d'un pas
            s = s_p
            a = a_p

    # 6. Construction de la politique finale pour l'export
    pi = np.zeros_like(Q)
    for s_idx in range(len(Q)):
        best_a = np.argmax(Q[s_idx])
        pi[s_idx, :] = epsilon / Q.shape[1]
        pi[s_idx, best_a] += 1.0 - epsilon

    return pi, Q


def q_learning(
    env,
    steps_count: int = 10000,
    gamma: float = 0.99,
    epsilon: float = 0.05,
    alpha: float = 0.1
):
    """
    Algorithme Q-Learning (Off-Policy TD Control).
    HYPERPARAMÈTRES :
    - gamma : Escompte des récompenses futures (0 à 1).
    - epsilon : Taux d'exploration pour la politique de comportement.
    - alpha : Taux d'apprentissage (Learning Rate).
    - steps_count : Nombre total de pas d'interaction avec l'environnement.
    """
    # 1. Initialisation de la table Q(s, a)
    Q = np.random.random((env.maximum_states_count(), env.maximum_actions_count()))
    total_steps = 0

    while total_steps < steps_count:
        env.reset()
        s = env.current_state()

        # 2. Boucle d'interaction
        while not env.is_game_over() and total_steps < steps_count:
            # L'agent CHOISIT son action (exploration epsilon-greedy)
            a = choose_action_epsilon_greedy(Q, s, epsilon, env.available_actions())

            prev_score = env.score()
            env.step(a)
            total_steps += 1
            r = env.score() - prev_score

            s_p = env.current_state()

            # 3. La mise à jour Q-Learning (Off-Policy)
            if env.is_game_over():
                Q[s_p, :] = 0.0
                max_q_s_p = 0.0
            else:
                # L'agent ÉVALUE en supposant qu'il prendra la MEILLEURE action
                max_q_s_p = np.max(Q[s_p])

            # Mise à jour avec Temporal Difference
            Q[s, a] = (1.0 - alpha) * Q[s, a] + alpha * (r + gamma * max_q_s_p)

            # 4. On avance d'un pas
            s = s_p

    # 5. Construction de la politique finale
    pi = np.zeros_like(Q)
    for s_idx in range(len(Q)):
        best_a = np.argmax(Q[s_idx])
        pi[s_idx, :] = epsilon / Q.shape[1]
        pi[s_idx, best_a] += 1.0 - epsilon

    return pi, Q


def dyna_q(
    env,
    steps_count: int = 10000,
    gamma: float = 0.99,
    epsilon: float = 0.05,
    alpha: float = 0.1,
    planning_steps: int = 10
):
    """
    Algorithme Dyna-Q (Intégration d'apprentissage Q-Learning et de planification).
    HYPERPARAMÈTRES :
    - gamma, epsilon, alpha, steps_count : Comme pour Q-Learning.
    - planning_steps (n) : Nombre d'étapes de planification par pas réel.
    """
    Q = np.random.random((env.maximum_states_count(), env.maximum_actions_count()))

    # 1. Le Modèle (La "mémoire" de l'agent)
    # Dictionnaire qui stocke la conséquence d'une action : model[(s, a)] = (s_prime, reward)
    model = {}

    total_steps = 0

    while total_steps < steps_count:
        env.reset()
        s = env.current_state()

        while not env.is_game_over() and total_steps < steps_count:
            # --- EXPÉRIENCE RÉELLE ---
            a = choose_action_epsilon_greedy(Q, s, epsilon, env.available_actions())

            prev_score = env.score()
            env.step(a)
            total_steps += 1
            r = env.score() - prev_score
            s_p = env.current_state()

            # --- APPRENTISSAGE DIRECT (Q-Learning classique) ---
            if env.is_game_over():
                Q[s_p, :] = 0.0
                max_q_s_p = 0.0
            else:
                max_q_s_p = np.max(Q[s_p])

            Q[s, a] = (1.0 - alpha) * Q[s, a] + alpha * (r + gamma * max_q_s_p)

            # --- MISE À JOUR DU MODÈLE ---
            # L'agent mémorise ce qu'il vient de se passer
            model[(s, a)] = (s_p, r)

            # --- PLANIFICATION (Apprentissage simulé dans la tête de l'agent) ---
            # L'agent se remémore des situations passées et s'entraîne 'planning_steps' fois
            for _ in range(planning_steps):
                # On pioche un état et une action aléatoires parmi ceux déjà explorés
                sim_s, sim_a = random.choice(list(model.keys()))
                sim_s_p, sim_r = model[(sim_s, sim_a)]

                # Mise à jour simulée (comme si l'agent l'avait vraiment vécu)
                sim_max_q_s_p = np.max(Q[sim_s_p])
                Q[sim_s, sim_a] = (1.0 - alpha) * Q[sim_s, sim_a] + alpha * (sim_r + gamma * sim_max_q_s_p)

            s = s_p

    # Construction de la politique finale
    pi = np.zeros_like(Q)
    for s_idx in range(len(Q)):
        best_a = np.argmax(Q[s_idx])
        pi[s_idx, :] = epsilon / Q.shape[1]
        pi[s_idx, best_a] += 1.0 - epsilon

    return pi, Q
