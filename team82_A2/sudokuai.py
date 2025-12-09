import random
import time
from competitive_sudoku.sudoku import GameState, Move, SudokuBoard, TabooMove
import competitive_sudoku.sudokuai
from copy import deepcopy
import numpy as np


class SudokuAI(competitive_sudoku.sudokuai.SudokuAI):
    """
    TD(0) learning player with linear value function V(s) = θ · φ(s),
    persisting θ across moves/games using self.save / self.load.
    """

    NUM_FEATURES = 3      # change when you add/remove features
    ALPHA = 0.01          # learning rate
    GAMMA = 1.0           # discount factor (episodic game)

    def __init__(self):
        super().__init__()

    # N.B. This is a very naive implementation.
    def compute_best_move(self, game_state: GameState) -> None:
        N = game_state.board.N
        our_player = game_state.current_player

        # --- Load parameters θ or initialize them if first time ---
        try:
            loaded = self.load()
        except Exception:
            loaded = None
        if loaded is None:
            # Nothing saved yet
            params = {}
        else: 
            # New format: dict with theta, last_features, last_score_diff
            params = loaded
        
        theta = np.array(
            params.get("theta", [10,5,5]),
            dtype=float,
        )
        last_features   = params.get("last_features", None)
        last_score_diff = params.get("last_score_diff", None)
        
        def _evaluate_state( state, theta):
            player = our_player
            opponent = 3 - player
            board = state.board
            N = board.N
            # Score difference
            score_diff = state.scores[player - 1] - state.scores[opponent - 1]
            player_chances = chances_to_complete_next(state, player)
            opponent_chances = chances_to_complete_next(state, opponent)
            chance_diff = player_chances - 2*opponent_chances
            weights = _center_weights(board)
            center_control_diff = center_control(state, weights, player)


            features = np.array([score_diff, chance_diff, center_control_diff], dtype=float)
            value    = float(theta @ features)

            return value, features, score_diff
                
                
                # Check whether a cell is empty, a value in that cell is not taboo, and that cell is allowed
        def possible(state, i, j, value):
                return state.board.get((i, j)) == SudokuBoard.empty \
                    and not TabooMove((i, j), value) in state.taboo_moves \
                        and (i, j) in state.player_squares()
            
        
        
        def _center_weights( board):
            """
            Compute a weight for each square based on distance to the center.
            Higher weight = closer to the center.
            """
            N = board.N
            center = (N - 1) / 2
            center_squares = (center, center)
            max_dist = abs(0 - center_squares[0]) + abs(0 - center_squares[1])

            weights = {}
            for row in range(N):
                for col in range(N):
                    dist = abs(row - center_squares[0]) + abs(col - center_squares[1])
                    weights[(row, col)] = max_dist - dist

            return weights
                
        WEIGHTS = _center_weights(game_state.board)

        def center_control(state:GameState, weights, player):
            board = state.board
            N = board.N
            opponent = 3 - player
            player_score = 0
            opponent_score = 0
            player_squares = state.occupied_squares1 if player == 1 else state.occupied_squares2
            opponent_squares = state.occupied_squares2 if opponent == 2 else state.occupied_squares1
            for (row,col), weight in weights.items():
                value = board.get((row, col))
                if value != SudokuBoard.empty:
                    if (row, col) in player_squares:
                        player_score += weight
                    elif (row, col) in opponent_squares:
                        opponent_score += weight
            return player_score - opponent_score

        
        def chances_to_complete_next(state:GameState,curr_player):
            original = state.current_player
            state.current_player = curr_player 
            board = state.board
            #moves = generate_all_moves(state)
            legal_squares = state.player_squares()
            #legal_squares = {move.square for move in moves}
            N = board.N
            m, n = board.region_height(), board.region_width()
            if legal_squares is None:
                legal_squares = [(i,j) for i in range(N) for j in range(N)
                                    if board.get((i,j)) == SudokuBoard.empty]
            legal_squares = set(legal_squares)
            chances = 0
            
            # Check rows
            for i in range(N):
                empties = [(i, j) for j in range(N)
                        if board.get((i, j)) == SudokuBoard.empty]
                if len(empties) == 1 and empties[0] in legal_squares:
                    chances += 1

            # Check columns
            for j in range(N):
                empties = [(i, j) for i in range(N)
                        if board.get((i, j)) == SudokuBoard.empty]
                if len(empties) == 1 and empties[0] in legal_squares:
                    chances += 1
            # Check blocks
            for br in range(0, N, m):
                for bc in range(0, N, n):
                    empties = []
                    for i in range(br, br + m):
                        for j in range(bc, bc + n):
                            if board.get((i, j)) == SudokuBoard.empty:
                                empties.append((i, j))
                    if len(empties) == 1 and empties[0] in legal_squares:
                        chances += 1

            # Restore
            state.current_player = original
            return chances
        
        def sudoku_rules_satisfied(state, i,j,value):
            board = state.board
            # check row
            for col in range(N):
                if board.get((i, col)) == value:
                    return False
            #check column
            for row in range(N):
                if board.get((row, j)) == value:
                    return False
            # check block
            m  = board.region_height()
            n = board.region_width()
            block_row_start = (i // m) * m
            block_col_start = (j // n) * n
            for row in range(block_row_start, block_row_start + m):
                for col in range(block_col_start, block_col_start + n):
                    if board.get((row, col)) == value:
                        return False
            return True

        def generate_all_moves(state:GameState):
            moves = []
            for i in range(N):
                for j in range(N):
                    for value in range(1, N+1):
                        if possible(state, i, j, value) and sudoku_rules_satisfied(state, i,j,value):
                            moves.append(Move((i, j), value))
            moves.sort(key=lambda move: WEIGHTS[move.square], reverse=True)
            return moves

        

        def td_learning(state:GameState,  theta):
            
            moves = generate_all_moves(state)
            best_move = None
            best_value = -float("inf")
            # Apply move
               
            for move in moves:
    
                    child = deepcopy(state)
                    child.board.put(move.square, move.value)
                    child.current_player = 2 if state.current_player == 1 else 1
                    value, feat,_ = _evaluate_state(child, theta)

                    if value > best_value:
                        best_value = value
                        best_move = move
            '''# --- DEBUG PRINT ---
            print(f"\nEvaluating move {move}:")
            print(f"  score_diff           = {feat[0]}")
            print(f"  chance_diff          = {feat[1]}")
            print(f"  center_control_diff  = {feat[2]}")
            print(f"  --> VALUE = {value}")
            print(f"  theta = {theta}")'''
            return best_move

    # 2. Evaluate CURRENT state to get features and score_diff
        value_t, features_t, score_diff_t = _evaluate_state(game_state, theta)

        # 3. TD(0) UPDATE: from last state -> current state
        ALPHA = self.ALPHA
        GAMMA = self.GAMMA

        if last_features is not None and last_score_diff is not None:
            # reward = change in score difference
            r = score_diff_t - last_score_diff

            v_prev = float(theta @ last_features)  # V(s_{t-1})
            v_curr = float(theta @ features_t)     # V(s_t)
            delta  = r + GAMMA * v_curr - v_prev  # TD error

            # update theta
            theta = theta + ALPHA * delta * last_features

        # 4. Use UPDATED theta to choose a move (your td_learning function)
        best_move = td_learning(game_state, theta)
        self.propose_move(best_move)

        # 5. Save θ and current state info for next turn
        params = {
            "theta": theta,
            "last_features": features_t,
            "last_score_diff": score_diff_t,
        }
        self.save(params)
        self.propose_move(best_move)
        