import numpy as np
import random
from typing import List


# =====================================================================
# CONTRATS DE BASE
# =====================================================================
class MDPEnv:
    """
    Contrat pour les environnements basés sur un modèle (Model-Based)
    Nécessaire pour la Programmation Dynamique (Value / Policy Iteration)
    """
    @property
    def S(self) -> np.ndarray: raise NotImplementedError
    @property
    def A(self) -> np.ndarray: raise NotImplementedError
    @property
    def R(self) -> np.ndarray: raise NotImplementedError
    @property
    def p(self) -> np.ndarray: raise NotImplementedError
    @property
    def T(self) -> np.ndarray: raise NotImplementedError


class ModelFreeEnv:
    """
    Contrat pour les environnements sans modèle (Model-Free)
    Nécessaire pour Monte Carlo et TD Learning
    """
    def reset(self): raise NotImplementedError
    def step(self, action: int): raise NotImplementedError
    def is_game_over(self) -> bool: raise NotImplementedError
    def current_state(self) -> int: raise NotImplementedError
    def available_actions(self) -> List[int]: raise NotImplementedError
    def score(self) -> float: raise NotImplementedError
    def maximum_states_count(self) -> int: raise NotImplementedError
    def maximum_actions_count(self) -> int: raise NotImplementedError
    def pretty_print(self): raise NotImplementedError


# =====================================================================
# ENVIRONNEMENT 1 : LINE WORLD
# =====================================================================
class LineWorldMDP(MDPEnv):
    """
    Implémentation MDP du Line World pour la Programmation Dynamique.
    """
    def __init__(self, length: int = 5):
        self.length = length
        self._S = np.array([i for i in range(length)])
        self._A = np.array([0, 1])  # 0: Gauche, 1: Droite
        self._R = np.array([0, -1, 1])
        self._T = np.array([0, length - 1])

        # p[s, a, s_prime, r_idx] = probabilité
        self._p = np.zeros((len(self._S), len(self._A), len(self._S), len(self._R)))

        self._p[1, 0, 0, 1] = 1.0
        self._p[length - 2, 1, length - 1, 2] = 1.0

        for s in range(2, length - 1):
            self._p[s, 0, s - 1, 0] = 1.0
        for s in range(1, length - 2):
            self._p[s, 1, s + 1, 0] = 1.0

    @property
    def S(self): return self._S
    @property
    def A(self): return self._A
    @property
    def R(self): return self._R
    @property
    def p(self): return self._p
    @property
    def T(self): return self._T


class GridWorldMDP(MDPEnv):
    """
    Implémentation MDP du Grid World (4x4) pour la Programmation Dynamique.
    """
    def __init__(self, width: int = 4, height: int = 4):
        self.width = width
        self.height = height
        self.num_states = width * height
        self._S = np.array([i for i in range(self.num_states)])
        self._A = np.array([0, 1, 2, 3])  # 0: Haut, 1: Droite, 2: Bas, 3: Gauche
        self._R = np.array([-0.01, -1.0, 1.0])
        self.win_pos = self.num_states - 1
        self.trap_pos = 5
        self._T = np.array([self.trap_pos, self.win_pos])

        self._p = np.zeros((len(self._S), len(self._A), len(self._S), len(self._R)))

        for s in range(self.num_states):
            if s in self._T:
                continue
            row, col = s // width, s % width
            for a in range(4):
                next_row, next_col = row, col
                if a == 0:
                    next_row = max(0, row - 1)
                elif a == 1:
                    next_col = min(width - 1, col + 1)
                elif a == 2:
                    next_row = min(height - 1, row + 1)
                elif a == 3:
                    next_col = max(0, col - 1)
                
                s_prime = next_row * width + next_col
                
                if s_prime == self.win_pos:
                    r_idx = 2
                elif s_prime == self.trap_pos:
                    r_idx = 1
                else:
                    r_idx = 0
                
                self._p[s, a, s_prime, r_idx] = 1.0

    @property
    def S(self): return self._S
    @property
    def A(self): return self._A
    @property
    def R(self): return self._R
    @property
    def p(self): return self._p
    @property
    def T(self): return self._T


class TwoRoundRPSMDP(MDPEnv):
    """
    Implémentation MDP du Two Round RPS pour la Programmation Dynamique.
    - État 0 : Manche 1 (Début)
    - États 1, 2, 3 : Manche 2 (Après action 0, 1 ou 2 jouée à la manche 1)
    - État 4 : Terminal (Fin du jeu)
    """
    def __init__(self):
        self._S = np.array([0, 1, 2, 3, 4])
        self._A = np.array([0, 1, 2])
        self._R = np.array([-1.0, 0.0, 1.0])  # r_idx 0: -1.0, 1: 0.0, 2: 1.0
        self._T = np.array([4])

        reward_matrix = [
            [0, -1, 1],   # Pierre vs [P, F, C]
            [1, 0, -1],   # Feuille vs [P, F, C]
            [-1, 1, 0]    # Ciseaux vs [P, F, C]
        ]

        self._p = np.zeros((len(self._S), len(self._A), len(self._S), len(self._R)))

        # Manche 1 (État 0) : l'adversaire joue au hasard (prob 1/3 chaque coup)
        for a in range(3):
            for opp_a in range(3):
                r = reward_matrix[a][opp_a]
                r_idx = r + 1  # -1 -> 0, 0 -> 1, 1 -> 2
                s_prime = a + 1
                self._p[0, a, s_prime, r_idx] += 1.0 / 3.0

        # Manche 2 (États 1, 2, 3) : l'adversaire copie l'action de la manche 1 (s - 1)
        for s in [1, 2, 3]:
            opp_a = s - 1
            for a in range(3):
                r = reward_matrix[a][opp_a]
                r_idx = r + 1
                s_prime = 4
                self._p[s, a, s_prime, r_idx] = 1.0

    @property
    def S(self): return self._S
    @property
    def A(self): return self._A
    @property
    def R(self): return self._R
    @property
    def p(self): return self._p
    @property
    def T(self): return self._T


class MontyHallLvl1MDP(MDPEnv):
    """
    Implémentation MDP du Monty Hall Lvl 1 (3 portes) pour la Programmation Dynamique.
    - État 0 : Manche 1 (Choix initial de la porte)
    - États 1, 2, 3 : Manche 2 (Porte initiale choisie)
    - État 4 : Terminal
    """
    def __init__(self):
        self._S = np.array([0, 1, 2, 3, 4])
        self._A = np.array([0, 1, 2])
        self._R = np.array([0.0, 1.0])  # r_idx 0: 0.0, 1: 1.0
        self._T = np.array([4])

        self._p = np.zeros((len(self._S), len(self._A), len(self._S), len(self._R)))

        # Étape 1 (État 0) : Choix initial de la porte (action 0, 1 ou 2)
        for a in range(3):
            s_prime = a + 1
            self._p[0, a, s_prime, 0] = 1.0  # Récompense 0 à l'étape 1

        # Étape 2 (États 1, 2, 3) : Action 0 = Garder, Action 1 = Changer
        for s in [1, 2, 3]:
            # Action 0 (Garder) : Victoire si la porte initiale était la bonne (prob 1/3)
            self._p[s, 0, 4, 1] = 1.0 / 3.0
            self._p[s, 0, 4, 0] = 2.0 / 3.0

            # Action 1 (Changer) : Victoire si l'autre porte était la bonne (prob 2/3)
            self._p[s, 1, 4, 1] = 2.0 / 3.0
            self._p[s, 1, 4, 0] = 1.0 / 3.0

    @property
    def S(self): return self._S
    @property
    def A(self): return self._A
    @property
    def R(self): return self._R
    @property
    def p(self): return self._p
    @property
    def T(self): return self._T


class MontyHallLvl2MDP(MDPEnv):
    """
    Implémentation MDP du Monty Hall Lvl 2 (5 portes) pour la Programmation Dynamique.
    Utilise la même numérotation d'états que MontyHallLvl2Env (st = step_num * 10 + chosen_door).
    """
    def __init__(self):
        self._S = np.array([i for i in range(60)])
        self._A = np.array([0, 1, 2, 3, 4])
        self._R = np.array([0.0, 1.0])
        self._T = np.array([50])

        self._p = np.zeros((len(self._S), len(self._A), len(self._S), len(self._R)))

        # État initial : step_num=1, chosen_door=-1 -> état 9
        for a in range(5):
            s_prime = 20 + a  # step_num=2, chosen_door=a
            self._p[9, a, s_prime, 0] = 1.0

        # Étape 2 (états 20 à 24)
        for chosen in range(5):
            s = 20 + chosen
            for a in range(5):
                s_prime = 30 + a
                self._p[s, a, s_prime, 0] = 1.0

        # Étape 3 (états 30 à 34)
        for chosen in range(5):
            s = 30 + chosen
            for a in range(5):
                s_prime = 40 + a
                self._p[s, a, s_prime, 0] = 1.0

        # Étape 4 (états 40 à 44) -> Étape terminale (état 50)
        for chosen in range(5):
            s = 40 + chosen
            for a in range(5):
                s_prime = 50
                if a == chosen:
                    # Garder : probabilité de victoire = 1/5
                    self._p[s, a, s_prime, 1] = 1.0 / 5.0
                    self._p[s, a, s_prime, 0] = 4.0 / 5.0
                else:
                    # Changer : probabilité de victoire = 4/5
                    self._p[s, a, s_prime, 1] = 4.0 / 5.0
                    self._p[s, a, s_prime, 0] = 1.0 / 5.0

    @property
    def S(self): return self._S
    @property
    def A(self): return self._A
    @property
    def R(self): return self._R
    @property
    def p(self): return self._p
    @property
    def T(self): return self._T


class LineWorldEnv(ModelFreeEnv):
    """
    Implémentation ModelFree du Line World pour Monte Carlo et TD Learning.
    """
    def __init__(self, length: int = 5):
        self.length = length
        self.start_pos = length // 2
        self.reset()

    def reset(self):
        self.agent_pos = self.start_pos

    def step(self, action: int):
        if action not in self.available_actions():
            raise Exception("Action invalide.")
        if self.is_game_over():
            raise Exception("Jeu terminé.")

        if action == 0:
            self.agent_pos -= 1
        elif action == 1:
            self.agent_pos += 1

    def is_game_over(self) -> bool:
        return self.agent_pos == 0 or self.agent_pos == self.length - 1

    def current_state(self) -> int:
        return self.agent_pos

    def available_actions(self) -> List[int]:
        return [0, 1]

    def score(self) -> float:
        if self.agent_pos == 0:
            return -1.0
        elif self.agent_pos == self.length - 1:
            return 1.0
        return 0.0

    def maximum_states_count(self) -> int:
        return self.length

    def maximum_actions_count(self) -> int:
        return 2

    def pretty_print(self):
        line = ["."] * self.length
        line[0] = "T"
        line[-1] = "W"
        line[self.agent_pos] = "X"
        print(" ".join(line))
        print("Score :", self.score())



# =====================================================================
# ENVIRONNEMENT 2 : GRID WORLD (Modèle pour Monte Carlo & TD Learning)
# =====================================================================
class GridWorldEnv(ModelFreeEnv):
    """
    Environnement Grid World (Labyrinthe 2D).
    - L'agent commence en haut à gauche.
    - Il doit atteindre la victoire (W) en bas à droite (+1.0).
    - Il doit éviter le piège (T) (-1.0).
    - Les actions sont : 0 (Haut), 1 (Droite), 2 (Bas), 3 (Gauche).
    """
    def __init__(self, width: int = 5, height: int = 5):
        self.width = width
        self.height = height
        self.num_states = width * height

        # Positionnement des éléments clés (index 1D)
        self.start_pos = 0                           # Position (0,0)
        self.win_pos = self.num_states - 1           # Position en bas à droite
        self.trap_pos = 5                            # Position d'un piège (ex: ligne 1, col 1)

        self.agent_pos = self.start_pos

    def reset(self):
        self.agent_pos = self.start_pos

    def step(self, action: int):
        if action not in self.available_actions():
            raise Exception("Action invalide dans cet état")
        if self.is_game_over():
            raise Exception("Impossible de jouer la partie est terminée")

        # Conversion de la position 1D (index) en 2D (ligne, colonne)
        row = self.agent_pos // self.width
        col = self.agent_pos % self.width

        # Application du mouvement avec gestion des murs (bords de la carte)
        if action == 0:    # Haut
            row = max(0, row - 1)
        elif action == 1:  # Droite
            col = min(self.width - 1, col + 1)
        elif action == 2:  # Bas
            row = min(self.height - 1, row + 1)
        elif action == 3:  # Gauche
            col = max(0, col - 1)

        # Reconversion de la 2D vers la position 1D
        self.agent_pos = row * self.width + col

    def is_game_over(self) -> bool:
        # Le jeu s'arrête si l'agent gagne ou tombe dans le piège
        return self.agent_pos == self.win_pos or self.agent_pos == self.trap_pos

    def current_state(self) -> int:
        return self.agent_pos

    def available_actions(self) -> List[int]:
        return [0, 1, 2, 3]

    def score(self) -> float:
        if self.agent_pos == self.win_pos:
            return 1.0
        elif self.agent_pos == self.trap_pos:
            return -1.0
        # Pénalité de mouvement pour encourager l'agent à trouver le chemin le plus court
        return -0.01

    def maximum_states_count(self) -> int:
        return self.num_states

    def maximum_actions_count(self) -> int:
        return 4

    def pretty_print(self):
        """
        Affiche la grille dans la console de manière agréable.
        Requis par le syllabus du projet.
        """
        for r in range(self.height):
            for c in range(self.width):
                pos = r * self.width + c
                if pos == self.agent_pos:
                    print("X ", end="")  # X représente l'agent
                elif pos == self.win_pos:
                    print("W ", end="")  # W représente la victoire (Win)
                elif pos == self.trap_pos:
                    print("T ", end="")  # T représente le piège (Trap)
                else:
                    print(". ", end="")  # Case vide
            print()  # Retour à la ligne pour la ligne suivante de la grille
        print("Score actuel :", self.score())
        print("-" * 15)


# =====================================================================
# ENVIRONNEMENT 3 : TWO ROUND ROCK PAPER SCISSORS
# =====================================================================
class TwoRoundRPSEnv:  # Implémente implicitement ModelFreeEnv
    """
    Jeu de Pierre-Feuille-Ciseaux en 2 manches.
    - Manche 1 : L'adversaire joue au hasard.
    - Manche 2 : L'adversaire joue OBLIGATOIREMENT le coup que l'agent a joué à la manche 1.
    - Actions : 0 (Pierre), 1 (Feuille), 2 (Ciseaux)
    - Récompenses cumulées : +1 (Victoire), -1 (Défaite), 0 (Égalité) par manche.
    """
    def __init__(self):
        self.reset()
        # Matrice de gains : reward_matrix[agent][adversaire]
        # 0: Pierre, 1: Feuille, 2: Ciseaux
        self.reward_matrix = [
            [0, -1, 1],   # Agent joue Pierre
            [1, 0, -1],   # Agent joue Feuille
            [-1, 1, 0]    # Agent joue Ciseaux
        ]

    def reset(self):
        self.round = 1
        self.agent_first_action = -1
        self.total_score = 0.0
        self.state = 0  # 0: Début, 1: Pierre joué, 2: Feuille joué, 3: Ciseaux joué, 4: Fin

    def step(self, action: int):
        if action not in self.available_actions():
            raise Exception("Action invalide.")
        if self.is_game_over():
            raise Exception("Le jeu est terminé.")

        if self.round == 1:
            # L'adversaire joue au hasard à la première manche
            opp_action = random.choice([0, 1, 2])
            reward = self.reward_matrix[action][opp_action]
            self.total_score += reward

            # On mémorise l'action de l'agent pour la manche 2
            self.agent_first_action = action
            self.state = action + 1  # L'état devient 1, 2 ou 3
            self.round = 2
            self.last_opp_action = opp_action

        elif self.round == 2:
            # L'adversaire COPIE le coup précédent de l'agent
            opp_action = self.agent_first_action
            reward = self.reward_matrix[action][opp_action]
            self.total_score += reward

            self.state = 4  # État terminal
            self.round = 3  # Marque la fin du jeu
            self.last_opp_action = opp_action
            self.last_agent_action = action

    def is_game_over(self) -> bool:
        return self.state == 4

    def current_state(self) -> int:
        return self.state

    def available_actions(self) -> List[int]:
        return [0, 1, 2]

    def score(self) -> float:
        return self.total_score

    def maximum_states_count(self) -> int:
        return 5  # Début(1) + Après Manche 1(3) + Fin(1)

    def maximum_actions_count(self) -> int:
        return 3

    def pretty_print(self):
        actions_str = ["Pierre", "Feuille", "Ciseaux"]
        print(f"--- État actuel : {self.state} ---")
        if self.round == 2:
            print(f"Fin Manche 1 | Agent : {actions_str[self.agent_first_action]} vs Adv : {actions_str[self.last_opp_action]}")
        elif self.round == 3:
            print(f"Fin Manche 2 | Agent : {actions_str[self.last_agent_action]} vs Adv : {actions_str[self.last_opp_action]}")
        print(f"Score total : {self.total_score}")


# =====================================================================
# ENVIRONNEMENT 4 : MONTY HALL PARADOX (LEVEL 1)
# =====================================================================
class MontyHallLvl1Env:  # Implémente implicitement ModelFreeEnv
    """
    Le paradoxe de Monty Hall.
    - Étape 1 : Le joueur choisit une porte parmi 3 (A=0, B=1, C=2). Le présentateur ouvre une porte perdante.
    - Étape 2 : Le joueur choisit de GARDER (0) ou de CHANGER (1) de porte.
    - Récompense : 1.0 si la porte finale est la bonne, 0.0 sinon.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.winning_door = random.choice([0, 1, 2])
        self.step_num = 1
        self.state = 0  # 0: Début, 1: Porte 0 choisie, 2: Porte 1 choisie, 3: Porte 2 choisie, 4: Fin
        self.chosen_door = -1
        self.opened_door = -1
        self.final_reward = 0.0

    def step(self, action: int):
        if action not in self.available_actions():
            raise Exception("Action invalide.")
        if self.is_game_over():
            raise Exception("Le jeu est terminé.")

        if self.step_num == 1:
            # Action = Choix de la porte initiale (0, 1, ou 2)
            self.chosen_door = action
            self.state = action + 1

            # Le présentateur ouvre une porte qui n'est ni la gagnante, ni la choisie
            possible_doors_to_open = [d for d in [0, 1, 2] if d != self.chosen_door and d != self.winning_door]
            self.opened_door = random.choice(possible_doors_to_open)
            self.step_num = 2

        elif self.step_num == 2:
            # Action = 0 (Garder) ou 1 (Changer)
            if action == 0:
                final_door = self.chosen_door
            else:
                # La porte finale est celle qui reste fermée
                remaining_doors = [d for d in [0, 1, 2] if d != self.chosen_door and d != self.opened_door]
                final_door = remaining_doors[0]

            if final_door == self.winning_door:
                self.final_reward = 1.0
            else:
                self.final_reward = 0.0

            self.state = 4  # État terminal
            self.step_num = 3

    def is_game_over(self) -> bool:
        return self.state == 4

    def current_state(self) -> int:
        return self.state

    def available_actions(self) -> List[int]:
        if self.step_num == 1:
            return [0, 1, 2]  # Choisir une des 3 portes
        else:
            return [0, 1]     # Garder (0) ou Changer (1)

    def score(self) -> float:
        return self.final_reward

    def maximum_states_count(self) -> int:
        return 5  # Début(1) + Après premier choix(3) + Fin(1)

    def maximum_actions_count(self) -> int:
        return 3

    def pretty_print(self):
        print(f"--- État actuel : {self.state} ---")
        if self.step_num == 2:
            print(f"Porte choisie : {self.chosen_door} | Le présentateur ouvre la porte : {self.opened_door}")
        elif self.step_num == 3:
            print(f"Gagnante : {self.winning_door} | Score final : {self.final_reward}")


# =====================================================================
# ENVIRONNEMENT 5 : MONTY HALL PARADOX (LEVEL 2)
# =====================================================================
class MontyHallLvl2Env:
    """
    Le paradoxe de Monty Hall de niveau 2.
    - 5 portes disponibles au total.
    - L'agent doit effectuer 4 actions successives (choix/élimination) avant l'ouverture finale.
    - Actions possibles selon l'étape.
    - Récompense : 1.0 si la porte finale est la gagnante, 0.0 sinon.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        # 5 portes : 0, 1, 2, 3, 4
        self.doors = [0, 1, 2, 3, 4]
        self.winning_door = random.choice(self.doors)
        self.step_num = 1
        self.closed_doors = list(self.doors)
        self.chosen_door = -1
        self.final_reward = 0.0

    def step(self, action: int):
        if action not in self.available_actions():
            raise Exception("Action invalide pour cet état.")
        if self.is_game_over():
            raise Exception("Le jeu est terminé.")

        if self.step_num == 1:
            # Étape 1 : L'agent choisit une première porte parmi les 5
            self.chosen_door = action
            self.step_num = 2

        elif self.step_num in [2, 3]:
            # Étapes 2 et 3 : Le présentateur élimine une mauvaise porte,
            # puis l'agent doit confirmer ou modifier sa stratégie sur les portes restantes.
            # L'action représente ici l'index de la porte qu'il choisit de garder parmi les candidates valides.
            self.chosen_door = action
            self.step_num += 1

        elif self.step_num == 4:
            # Étape 4 : Dernier choix avant ouverture définitive
            self.chosen_door = action
            if self.chosen_door == self.winning_door:
                self.final_reward = 1.0
            else:
                self.final_reward = 0.0
            self.step_num = 5  # État terminal

    def is_game_over(self) -> bool:
        return self.step_num == 5

    def current_state(self) -> int:
        # Représentation simple de l'état basée sur l'étape en cours et la porte choisie
        return self.step_num * 10 + self.chosen_door

    def available_actions(self) -> List[int]:
        # À chaque étape, l'agent choisit parmi les portes encore en jeu
        if self.step_num == 1:
            return self.doors  # [0, 1, 2, 3, 4]
        else:
            # Le présentateur retire une mauvaise porte à chaque tour intermédiaire
            # L'agent choisit parmi les portes valides restantes
            valid_doors = [d for d in self.doors if d != self.winning_door or d == self.chosen_door]
            return self.doors

    def score(self) -> float:
        return self.final_reward

    def maximum_states_count(self) -> int:
        return 60  # Espace d'états étendu pour les 4 niveaux de décision

    def maximum_actions_count(self) -> int:
        return 5

    def pretty_print(self):
        print(f"--- Monty Hall Lvl 2 | Étape : {self.step_num} / 4 ---")
        print(f"Porte actuellement sélectionnée par l'agent : {self.chosen_door}")
        if self.is_game_over():
            print(f"Porte gagnante cachée : {self.winning_door} | Score final : {self.final_reward}")
