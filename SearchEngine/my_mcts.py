"""
MCTS which is done in 4 steps:
1. Selection: The algorithm travels from the root of the tree to a leaf node,
using heuristics like the Upper Confidence Bound (UCB) to balance exploration and exploitation
2. Expansion: If the selected node isn/'t terminal,
MCTS expands the tree by adding child nodes representing possible future actions.
3. Simulation (Rollout): A random playout is run from the new node to a terminal state,
estimating its potential value.
4. Backpropagation: The results of the simulation are then propagated up the tree…"""
import math
from typing import List
import numpy as np
from SearchEngine.mcts_eval import rollout_arr, evaluate_terminal
from SearchEngine.helper import multiple_nodes, find_best_terminal_node, prune_dominated
from SearchEngine.models import (
    GameState, Node, ActionType, ROOT_C, TREE_C, PUCT_C, PRIOR_EVEN, ACTION_SLOT, ACTION_ORDER, N_SLOTS,
    STATS_COLS, valid_action_mask, _select_step, _expand_step, _puct_step, _policy_step
)
from Models.helper import StatustoName, BattlePhase
from Models.idx_const import Pok, POK_LEN, MOVE_STRIDE, Move, Field
from DataBase.MoveDB import MoveIdToName
from DataBase.PkDB import PokIdToName


def wilson_lower_bound(wins, total, confidence=0.95):
    """
    Calculate Wilson score interval lower bound.
    This gives a conservative estimate that accounts for sample size.
    """
    if total == 0:
        return 0

    z = 1.96 if confidence == 0.95 else 1.645  # z-score for confidence level
    phat = wins / total

    denominator = 1 + z**2 / total
    center = phat + z**2 / (2 * total)
    spread = z * math.sqrt((phat * (1 - phat) + z**2 / (4 * total)) / total)

    return (center - spread) / denominator


def propagate_stable_values(node, min_visits=70):
    """
    Choose it's child best node and propagate as that being the outcome of the parent
    """

    if not node.children:
        return node.win_chance, node.dead_avg

    best_score = -1
    best_win = node.win_chance
    best_dead = node.dead_avg

    for _, node_list in node.children.items():
        total_visits = sum(c.visits for c in node_list if hasattr(c, "visits"))

        if total_visits < min_visits:
            continue

        total_wins = sum(c.wins for c in node_list)
        avg_win = sum(c.win_chance * c.visits for c in node_list) / total_visits

        if total_wins > 0:
            avg_dead = sum(c.dead_avg * c.wins for c in node_list) / total_wins
        else:
            avg_dead = 0

        # Use Wilson score: conservative win estimate accounting for sample size
        # This naturally prefers "9000 visits at 97%" over "40 visits at 100%"
        wilson_score = wilson_lower_bound(total_wins, total_visits)

        # Add small penalty for deaths (but don't let it dominate)
        score = wilson_score - 0.1 * avg_dead

        if score > best_score:
            best_score = score
            best_win = avg_win
            best_dead = avg_dead

    node.win_chance = best_win
    node.dead_avg = best_dead

    return node.win_chance, node.dead_avg


def recursive_backup(node, min_visits=70):
    """
    Recursively backup values from leaves to root.
    """
    # Base case: terminal node (leaf) - just return its values
    if not node.children:
        return node.win_chance, node.dead_avg

    # First, recursively backup all children
    for node_list in node.children.values():
        for child in node_list:
            recursive_backup(child, min_visits=min_visits)

    # Then propagate the best child values to this node
    # Only do this if node has children (non-terminal)
    if node.children:
        propagate_stable_values(node, min_visits=min_visits)

    return node.win_chance, node.dead_avg


def print_best_path(root, battle_array, depth=0, max_depth=50, min_visits=1):
    """
    Print the best path that MCTS found, following the most visits
    """
    if depth > max_depth or not getattr(root, "children", None):
        return

    indent = " " * depth
    print(f"\n{indent}------ Depth {depth} ------")
    print(f"\n{indent}Turn: {root.snapshot.field_block[Field.TURN - Field.MY_POK]}")

    # Print current state of the battle
    print(f"{indent}                   Opponent")
    pok_idd = int(root.snapshot.opp_slice[Pok.ID])
    pok_HP  = int(root.snapshot.opp_slice[Pok.CURRENT_HP])
    pok_max_HP =  int(root.snapshot.opp_slice[Pok.MAX_HP])
    print(
        f"{indent}                {PokIdToName.get(pok_idd, "").capitalize()}"
        f" - {pok_HP}/{pok_max_HP}"
    )
    status =StatustoName.get(root.snapshot.opp_slice[Pok.STATUS],"No Status")
    print(f"{indent}                   {status}")
    stats = root.snapshot.opp_slice[Pok.ATTACK_STAT_STAGE:(Pok.EVASION_STAT_STAGE+1)].tolist()
    print(f"{indent}             {stats}")
    print(f"{indent}                      vs.")
    print(f"{indent}                   Trainer")
    if root.snapshot.phase != BattlePhase.DEATH_END_OF_TURN:
        pok_idd = int(root.snapshot.my_slice[Pok.ID])
        pok_HP  = int(root.snapshot.my_slice[Pok.CURRENT_HP])
        pok_max_HP =  int(root.snapshot.my_slice[Pok.MAX_HP])
        print(
            f"{indent}                {PokIdToName.get(pok_idd, "").capitalize()}"
            f" - {pok_HP}/{pok_max_HP}"
        )
        status =StatustoName.get(root.snapshot.my_slice[Pok.STATUS],"No Status")
        print(f"{indent}                   {status}")
        stats = root.snapshot.my_slice[Pok.ATTACK_STAT_STAGE:(Pok.EVASION_STAT_STAGE+1)].tolist()
        print(f"{indent}             {stats}\n")

    best_action = None
    best_metric = -float("inf")
    best_node = None

    for action, nodes in sorted(root.children.items(), key=lambda x: (x[0][0], x[0][1])):
        total_visits = sum(getattr(n, "visits", 0) for n in nodes)

        # Resolve human-readable label
        if action[0] == ActionType.MOVE:
            if action[1] == 10:
                label = "Struggle"
            else:
                move_id = root.snapshot.my_slice[Pok.MOVE1_ID + action[1] * MOVE_STRIDE + Move.ID]
                label = f"Move: {MoveIdToName.get(move_id, f'Unknown#{move_id}').replace('_', ' ').title()}"
        else:
            pok_id = int(battle_array[action[1] * POK_LEN + Pok.ID])
            label = f"Switch → {PokIdToName.get(pok_id, f'Unknown#{pok_id}').capitalize()}"

        if total_visits < min_visits:
            print(f"{indent}{label} (skipped, visits={total_visits})")
            continue

        avg_win = sum(n.win_chance * getattr(n, "visits", 0) for n in nodes) / total_visits
        if sum(getattr(n, "wins", 0) for n in nodes) > 0:
            avg_dead = (
                sum(n.dead_avg * getattr(n, "wins", 0) for n in nodes)
                / sum(getattr(n, "wins", 0) for n in nodes)
            )
        else:
            avg_dead = 0

        metric = total_visits
        print(f"{indent}{label} | visits: {total_visits}, "
              f"win: {round(avg_win*100, 2)}%, dead: {round(avg_dead, 2)}")

        if metric > best_metric:
            best_metric = metric
            best_action = action
            best_node = max(nodes, key=lambda n: getattr(n, "visits", 0))

    if best_node:
        if best_action[0] == ActionType.MOVE:
            if best_action[1] == 10:
                best_label = "Struggle"
            else:
                move_id = root.snapshot.my_slice[Pok.MOVE1_ID + best_action[1] * MOVE_STRIDE + Move.ID]
                best_label = MoveIdToName.get(move_id, f'Unknown#{move_id}').replace('_', ' ').title()
        else:
            pok_id = int(battle_array[best_action[1] * POK_LEN + Pok.ID])
            best_label = PokIdToName.get(pok_id, f'Unknown#{pok_id}').capitalize()

        print(f"{indent}==> Best at depth {depth}: {best_label}")
        print_best_path(best_node, battle_array, depth + 1, max_depth, min_visits)


_NO_STATS = np.zeros((N_SLOTS, STATS_COLS))  # a node's stats before its first visited action, never written


def _select_expand_puct(state: GameState, node: Node, c, even):
    """_select_expand with PUCT at c below the root, even is the share of the prior spread evenly over the
    valid actions. The root keeps UCB at ROOT_C and tries every action once.
    The iteration stops at the first new node, so a node's own evaluation is there before its actions, and
    so are its priors when the policy has them (a node without counts as even)"""
    path = [node]
    actions = []
    terminal = state.is_terminal()
    mask = 0 if terminal else valid_action_mask(state.battle_array)
    while not terminal:
        if len(path) > 1:
            stats = _NO_STATS if node.stats is None else node.stats
            mean = node.total_value / node.visits
            if node.priors is None:
                slot, did, key, terminal, mask = _puct_step(
                    state.battle_array, stats, mask, node.visits, mean, c
                )
            else:
                slot, did, key, terminal, mask = _policy_step(
                    state.battle_array, stats, mask, node.visits, mean, c, node.priors, even
                )
        elif mask & ~node.expanded:
            slot, did, key, terminal, mask = _expand_step(state.battle_array, mask & ~node.expanded)
        else:
            slot, did, key, terminal, mask = _select_step(state.battle_array, node.stats, node.visits, ROOT_C)
        action = ACTION_ORDER[slot]
        state.after_step(did)
        outcomes = node.children.setdefault(action, [])
        node.expanded |= 1 << slot
        new_node = multiple_nodes(outcomes, key)
        is_new = new_node is None
        if is_new:
            new_node = Node(state, key)
            outcomes.append(new_node)
        new_node.count_opp_move(state.opp_move_last)
        node = new_node
        path.append(node)
        actions.append(action)
        if is_new:
            break

    return state, path, actions


def _select_expand(state: GameState, node: Node):
    """Phases 1 and 2 of MCTS, also returns the action taken at each step of the path"""
    if PUCT_C > 0:
        return _select_expand_puct(state, node, PUCT_C, PRIOR_EVEN)
    path = [node]
    actions = []
    untried = 0
    terminal = state.is_terminal()
    mask = 0 if terminal else valid_action_mask(state.battle_array)
    while not terminal:
        untried = mask & ~node.expanded
        if untried:
            break
        if node.stats is None:
            raise ValueError("MCTS Selection")
        slot, did, key, terminal, mask = _select_step(
            state.battle_array, node.stats, node.visits, ROOT_C if len(path) == 1 else TREE_C
        )
        action_key = ACTION_ORDER[slot]
        child = node.children[action_key]
        state.after_step(did)
        new_node = multiple_nodes(child, key)
        if new_node is None:
            new_node = Node(state, key)
            child.append(new_node)
        new_node.count_opp_move(state.opp_move_last)
        node = new_node
        path.append(node)
        actions.append(action_key)

    # 2) Expansion (if not terminal)
    if untried:
        slot, did, key, _, _ = _expand_step(state.battle_array, untried)
        action = ACTION_ORDER[slot]
        state.after_step(did)
        child = Node(state, key)
        child.count_opp_move(state.opp_move_last)
        node.children[action] = [child]
        node.expanded |= 1 << ACTION_SLOT[action]
        path.append(child)
        actions.append(action)

    return state, path, actions


def _rollout(state: GameState):
    """Phase 3 of MCTS, the whole rollout is a single njit call that plays on the state's array"""
    return rollout_arr(state.battle_array)


def _policy_leaf(state: GameState, net, node):
    """_evaluate_leaf for a search with the policy: node, the leaf, also gets its priors"""
    if state.is_terminal():
        return evaluate_terminal(state.battle_array)
    node.priors = np.empty(N_SLOTS, dtype=np.float32)
    return net.leaf_policy(state.battle_array, valid_action_mask(state.battle_array), node.priors)


def _evaluate_leaf(state: GameState, net=None, node=None):
    """Phase 3 with a value network (NeuralNetwork/inference.Net, None: a rollout): exact on a terminal
    state, the network's (value, win, dead) otherwise, win and dead as fractions. node, the leaf, gets the
    policy's priors when the search uses them (PUCT_C over 0 and PRIOR_EVEN under 1)"""
    if net is None:
        return _rollout(state)
    if node is not None and PUCT_C > 0 and PRIOR_EVEN < 1.0:
        return _policy_leaf(state, net, node)
    if state.is_terminal():
        return evaluate_terminal(state.battle_array)
    return net.leaf_value(state.battle_array)

def _backprop(path: List, actions: List, value: float, win: int, dead: int):
    """Phase 4 of MCTS"""
    for node in reversed(path):
        node.visits += 1
        node.total_value += value
        node.wins += win
        node.dead += dead if win else 0
        node.dead_avg = node.dead / node.wins if node.wins else 0
        node.win_chance = node.wins / node.visits
    for parent, action in zip(path, actions):
        stats = parent.stats
        if stats is None:
            stats = parent.stats = np.zeros((N_SLOTS, STATS_COLS))
        row = stats[ACTION_SLOT[action]]
        row[0] += 1
        row[1] += value


def mcts_loop(
        root: 'Node', root_state: GameState,
        max_iterations: int=50_000, terminal_iterations: int=700, net=None
):
    """MCTS"""

    for iterations in range(max_iterations):
        node = root
        state = root_state.clone()
        state, path, actions = _select_expand(state, node)
        value, win, dead = _evaluate_leaf(state, net, path[-1])
        _backprop(path, actions, value, win, dead)

        # Cutoff when results are good enough
        if iterations % 500 == 0 and iterations > 0:
            terminal_node, terminal_path, actions = find_best_terminal_node(root)
            _ = prune_dominated(root)
            if terminal_node.snapshot.terminal and terminal_node.visits >= terminal_iterations:
                print(f"Converged at {iterations} iterations, \n"
                    f"terminal depth {len(terminal_path)}, \n"
                    f"terminal visits {terminal_node.visits}")
                print(f"Convergence path: {actions}")
                break


def mcts(root_state: GameState, max_iterations: int = 50_000, terminal_iterations: int = 1000):
    """
    Runs the loop uses the tree to give only the best answers back the path the prints the path
    """
    root = Node(root_state)
    mcts_loop(root, root_state, max_iterations, terminal_iterations)
    recursive_backup(root)
    print_best_path(root, root_state.battle_array)
