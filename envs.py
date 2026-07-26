import numpy as np
import random
from typing import List, Tuple, Dict

class MDPEnv:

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
class LineWorldMDP(MDPEnv, ModelFreeEnv):
    """
    Implémentation MDP et Model-Free du Line World.
    """
    def __init__(self, length: int = 5):
        self.length = length
        self._S = np.arange(length)
        self._A = np.array([0, 1])  # 0: Gauche, 1: Droite
        self._R = np.array([0.0, -1.0, 1.0])
        self._T = np.array([0, length - 1])

        # p[s, a, s_prime, r_idx] = probabilité
        self._p = np.zeros((len(self._S), len(self._A), len(self._S), len(self._R)))

        self._p[1, 0, 0, 2] = 1.0  # Atteindre gauche -> reward 1
        self._p[length - 2, 1, length - 1, 2] = 1.0  # Atteindre droite -> reward 1

        for s in range(2, length - 1):
            self._p[s, 0, s - 1, 0] = 1.0
        for s in range(1, length - 2):
            self._p[s, 1, s + 1, 0] = 1.0
            
        self.reset()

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

    def reset(self):
        self.agent_pos = self.length // 2
        
    def step(self, action: int):
        if action == 0 and self.agent_pos > 0:
            self.agent_pos -= 1
        elif action == 1 and self.agent_pos < self.length - 1:
            self.agent_pos += 1
            
    def is_game_over(self) -> bool: return self.agent_pos in self._T
    def current_state(self) -> int: return self.agent_pos
    def available_actions(self) -> List[int]: return [0, 1]
    def score(self) -> float: return 1.0 if self.is_game_over() else 0.0
    def maximum_states_count(self) -> int: return self.length
    def maximum_actions_count(self) -> int: return 2
    def pretty_print(self): print(f"Position : {self.agent_pos}")


# =====================================================================
# ENVIRONNEMENT 2 : GRID WORLD
# =====================================================================
class GridWorldEnv(MDPEnv, ModelFreeEnv):
    def __init__(self, width: int = 4, height: int = 4):
        self.width = width
        self.height = height
        self.num_states = width * height

        self.start_pos = 0
        self.win_pos = self.num_states - 1
        self.trap_pos = 5

        # Construction du MDP
        self._S = np.arange(self.num_states)
        self._A = np.arange(4)
        self._R = np.array([-1.0, -0.01, 1.0])
        self._T = np.array([self.trap_pos, self.win_pos])
        self._p = np.zeros((len(self._S), len(self._A), len(self._S), len(self._R)))

        for s in self._S:
            if s in self._T:
                continue
            row, col = s // self.width, s % self.width
            for a in self._A:
                next_row, next_col = row, col
                if a == 0: next_row = max(0, row - 1)
                elif a == 1: next_col = min(self.width - 1, col + 1)
                elif a == 2: next_row = min(self.height - 1, row + 1)
                elif a == 3: next_col = max(0, col - 1)

                next_s = next_row * self.width + next_col
                
                if next_s == self.win_pos: r_idx = 2
                elif next_s == self.trap_pos: r_idx = 0
                else: r_idx = 1
                
                self._p[s, a, next_s, r_idx] = 1.0

        self.reset()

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

    def reset(self):
        self.agent_pos = self.start_pos

    def step(self, action: int):
        row, col = self.agent_pos // self.width, self.agent_pos % self.width
        if action == 0: row = max(0, row - 1)
        elif action == 1: col = min(self.width - 1, col + 1)
        elif action == 2: row = min(self.height - 1, row + 1)
        elif action == 3: col = max(0, col - 1)
        self.agent_pos = row * self.width + col

    def is_game_over(self) -> bool:
        return self.agent_pos == self.win_pos or self.agent_pos == self.trap_pos

    def current_state(self) -> int: return self.agent_pos
    def available_actions(self) -> List[int]: return [0, 1, 2, 3]
    
    def score(self) -> float:
        if self.agent_pos == self.win_pos: return 1.0
        elif self.agent_pos == self.trap_pos: return -1.0
        return -0.01

    def maximum_states_count(self) -> int: return self.num_states
    def maximum_actions_count(self) -> int: return 4

    def pretty_print(self):
        for r in range(self.height):
            for c in range(self.width):
                pos = r * self.width + c
                if pos == self.agent_pos: print("X ", end="")
                elif pos == self.win_pos: print("W ", end="")
                elif pos == self.trap_pos: print("T ", end="")
                else: print(". ", end="")
            print()
        print("-" * 15)


# =====================================================================
# ENVIRONNEMENT 3 : TWO ROUND ROCK PAPER SCISSORS
# =====================================================================
class TwoRoundRPSEnv(MDPEnv, ModelFreeEnv):
    def __init__(self):
        self.reward_matrix = [
            [0, -1, 1],
            [1, 0, -1],
            [-1, 1, 0]
        ]
        
        self._S = np.arange(5) # 0: Start, 1: Rock, 2: Paper, 3: Scissors, 4: Terminal
        self._A = np.arange(3)
        self._R = np.array([-1.0, 0.0, 1.0])
        self._T = np.array([4])
        self._p = np.zeros((len(self._S), len(self._A), len(self._S), len(self._R)))

        def get_r_idx(r): return 0 if r == -1 else (1 if r == 0 else 2)

        # Round 1
        for a in self._A:
            for opp in [0, 1, 2]:
                r = self.reward_matrix[a][opp]
                self._p[0, a, a + 1, get_r_idx(r)] += 1.0 / 3.0

        # Round 2
        for s in [1, 2, 3]:
            opp = s - 1
            for a in self._A:
                r = self.reward_matrix[a][opp]
                self._p[s, a, 4, get_r_idx(r)] = 1.0

        self.reset()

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

    def reset(self):
        self.round = 1
        self.agent_first_action = -1
        self.total_score = 0.0
        self.state = 0

    def step(self, action: int):
        if self.round == 1:
            opp_action = random.choice([0, 1, 2])
            self.total_score += self.reward_matrix[action][opp_action]
            self.agent_first_action = action
            self.state = action + 1
            self.round = 2
        elif self.round == 2:
            opp_action = self.agent_first_action
            self.total_score += self.reward_matrix[action][opp_action]
            self.state = 4
            self.round = 3

    def is_game_over(self) -> bool: return self.state == 4
    def current_state(self) -> int: return self.state
    def available_actions(self) -> List[int]: return [0, 1, 2]
    def score(self) -> float: return self.total_score
    def maximum_states_count(self) -> int: return 5
    def maximum_actions_count(self) -> int: return 3
    def pretty_print(self): print(f"État: {self.state} | Score: {self.total_score}")


# =====================================================================
# ENVIRONNEMENT 4 : MONTY HALL PARADOX (LEVEL 1)
# =====================================================================
class MontyHallLvl1Env(MDPEnv, ModelFreeEnv):
    def __init__(self):
        self._S = np.arange(8) # 0: Start, 1-6: Intermediate, 7: Terminal
        self._A = np.arange(3) # 0, 1, 2 (Round 1) | 0=Keep, 1=Switch (Round 2)
        self._R = np.array([0.0, 1.0])
        self._T = np.array([7])
        self._p = np.zeros((len(self._S), len(self._A), len(self._S), len(self._R)))

        self.state_map = {(0,1): 1, (0,2): 2, (1,0): 3, (1,2): 4, (2,0): 5, (2,1): 6}
        self.reverse_map = {v: k for k, v in self.state_map.items()}

        # Round 1
        for a in [0, 1, 2]:
            for o in [0, 1, 2]:
                if o != a:
                    next_s = self.state_map[(a, o)]
                    self._p[0, a, next_s, 0] = 0.5

        # Round 2
        for s in range(1, 7):
            choice, opened = self.reverse_map[s]
            # Action 0 (Keep)
            self._p[s, 0, 7, 0] = 2.0 / 3.0 # Defeat
            self._p[s, 0, 7, 1] = 1.0 / 3.0 # Win
            # Action 1 (Switch)
            self._p[s, 1, 7, 0] = 1.0 / 3.0 # Defeat
            self._p[s, 1, 7, 1] = 2.0 / 3.0 # Win
            # Action 2 (Invalid)
            self._p[s, 2, 7, 0] = 1.0

        self.reset()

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

    def reset(self):
        self.winning_door = random.choice([0, 1, 2])
        self.step_num = 1
        self.state = 0
        self.final_reward = 0.0
        self.chosen_door = -1
        self.opened_door = -1

    def step(self, action: int):
        if self.step_num == 1:
            self.chosen_door = action
            possible = [d for d in [0, 1, 2] if d != self.chosen_door and d != self.winning_door]
            self.opened_door = random.choice(possible)
            self.state = self.state_map[(self.chosen_door, self.opened_door)]
            self.step_num = 2
        elif self.step_num == 2:
            if action == 0:
                final_door = self.chosen_door
            else:
                final_door = [d for d in [0, 1, 2] if d != self.chosen_door and d != self.opened_door][0]
            self.final_reward = 1.0 if final_door == self.winning_door else 0.0
            self.state = 7
            self.step_num = 3

    def is_game_over(self) -> bool: return self.state == 7
    def current_state(self) -> int: return self.state
    def available_actions(self) -> List[int]: return [0, 1, 2] if self.step_num == 1 else [0, 1]
    def score(self) -> float: return self.final_reward
    def maximum_states_count(self) -> int: return 8
    def maximum_actions_count(self) -> int: return 3
    def pretty_print(self): print(f"État: {self.state} | Score: {self.final_reward}")


# =====================================================================
# ENVIRONNEMENT 5 : MONTY HALL PARADOX (LEVEL 2)
# =====================================================================
class MontyHallLvl2Env(MDPEnv, ModelFreeEnv):
    def __init__(self):
        self.doors = [0, 1, 2, 3, 4]
        self._build_mdp()
        self.reset()

    def _build_mdp(self):

        self._A = np.arange(5)
        self._R = np.array([0.0, 1.0])
        
        # Mapping des états observables: (step_num, chosen_door, tuple(opened_doors))
        self.state_to_id = {}
        
        def get_id(state_tuple):
            if state_tuple not in self.state_to_id:
                self.state_to_id[state_tuple] = len(self.state_to_id)
            return self.state_to_id[state_tuple]
            
        get_id((1, -1, ())) # State 0
        .
        num_states = 150 # Estimation de l'espace observable
        self._S = np.arange(num_states)
        self._T = np.array([num_states - 1])
        self._p = np.zeros((len(self._S), len(self._A), len(self._S), len(self._R)))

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

    def reset(self):
        self.winning_door = random.choice(self.doors)
        self.step_num = 1
        self.opened_doors = []
        self.chosen_door = -1
        self.final_reward = 0.0

    def step(self, action: int):
        if self.step_num in [1, 2, 3]:
            self.chosen_door = action
            # Le présentateur ouvre une porte fermée, non choisie et non gagnante
            possible = [d for d in self.doors if d != self.chosen_door and d != self.winning_door and d not in self.opened_doors]
            opened = random.choice(possible)
            self.opened_doors.append(opened)
            self.step_num += 1
        elif self.step_num == 4:
            self.chosen_door = action
            self.final_reward = 1.0 if self.chosen_door == self.winning_door else 0.0
            self.step_num = 5

    def is_game_over(self) -> bool: return self.step_num == 5
    def current_state(self) -> int: return self.step_num * 10 + self.chosen_door
    def available_actions(self) -> List[int]: 
        return [d for d in self.doors if d not in self.opened_doors]
    def score(self) -> float: return self.final_reward
    def maximum_states_count(self) -> int: return len(self._S)
    def maximum_actions_count(self) -> int: return 5
    def pretty_print(self): 
        print(f"Étape: {self.step_num} | Choix: {self.chosen_door} | Ouvertes: {self.opened_doors}")