"""helper functions"""
from collections import deque
from SearchEngine.models import Node

# A root's pick has settled: its value moved by at most SETTLED_DRIFT over the last SETTLED_FLAT iterations, or
# over the last SETTLED_LEAD with SETTLED_SHARE of the visits. Measured with the policy (docs/NN_MEASUREMENTS.md)
SETTLED_DRIFT = 0.01
SETTLED_FLAT = 100_000
SETTLED_LEAD = 50_000
SETTLED_SHARE = 0.7


def multiple_nodes(child: list, key):
    """Return the existing outcome node with the same key, or None"""
    for c in child:
        if c.key == key:
            return c
    return None

def find_best_terminal_node(root: Node):
    """Follow the highest-visit path down to the deepest node"""
    node = root
    path = [node]
    actions = []

    while node.children:
        # Pick the action with most total visits (the "committed" path)
        best_action, best_children = max(
            node.children.items(),
            key=lambda x: sum(n.visits for n in x[1])
        )
        # Pick the most visited outcome for that action
        best_child = max(best_children, key=lambda n: n.visits)
        actions.append(best_action)
        node = best_child
        path.append(node)

    return node, path, actions


def _truncate_subtree(node: Node, keep_depth: int):
    """Clear children below keep_depth levels."""
    if keep_depth <= 0:
        node.children.clear()
        node.stats = None
        node.expanded = 0
        return
    for nodes in node.children.values():
        for child in nodes:
            _truncate_subtree(child, keep_depth - 1)


def prune_dominated(node: Node, threshold=0.88, min_visits=200, keep_depth=1) -> int:
    """
    Follow the best path recursively. At each node, if one action holds
    >= threshold fraction of visits, truncate all other actions' subtrees.
    Returns count of pruned action entries.

    """
    if node.visits < min_visits or not node.children:
        return 0

    action_visits = {
        key: sum(n.visits for n in nodes)
        for key, nodes in node.children.items()
    }
    total = sum(action_visits.values())
    if total == 0:
        return 0

    best_key = max(action_visits, key=action_visits.get)
    pruned = 0

    if action_visits[best_key] / total >= threshold:
        for key in list(node.children.keys()):
            if key != best_key:
                # Truncate, don't delete — keep keep_depth levels visible
                for child in node.children[key]:
                    _truncate_subtree(child, keep_depth - 1)
                pruned += 1

    # Recurse fully only into the best action
    for child in node.children.get(best_key, []):
        pruned += prune_dominated(child, threshold, min_visits, keep_depth)

    return pruned


class SettledPick:
    """Whether a search's pick, the root's most visited action, has settled (SETTLED_*). One per search, read by
    check() every check_every iterations. It can stop being settled: the pick or its value changes later"""

    def __init__(self, check_every: int):
        self._lead = SETTLED_LEAD // check_every + 1
        self._flat = SETTLED_FLAT // check_every + 1
        self._pick = -1
        self._values = deque(maxlen=self._flat)  # the pick's value at each check since it took the lead

    def _still(self, checks: int) -> bool:
        """The value stayed within SETTLED_DRIFT over the last checks"""
        values = list(self._values)[-checks:]
        return len(values) == checks and max(values) - min(values) <= SETTLED_DRIFT

    def check(self, root: Node) -> bool:
        """Reads the root's numbers, then whether its pick has settled"""
        visits = root.stats[:, 0]
        pick = int(visits.argmax())
        if pick != self._pick:
            self._pick = pick
            self._values.clear()
        self._values.append(float(root.stats[pick, 1] / visits[pick]))
        leads = visits[pick] >= SETTLED_SHARE * visits.sum()
        return self._still(self._flat) or bool(leads and self._still(self._lead))
