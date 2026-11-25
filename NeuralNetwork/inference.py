"""
The value network's forward pass in njit: battle_array -> 7 outcome-class probabilities.

pack(model) turns a weights.Model into the run-time form, one flat float32 array w plus an int64
dims array. The first layer of the move and Pokemon encoders is linear, so everything in it that
depends on an id alone is folded at load:

  move table [n_move_ids][move]     W_static . static(id) + W_emb . emb(id) + b, per engine id
  species / ability / item tables [n_ids][pokemon]   W_emb . emb(id), the bias in species'

A leaf then pays only for the move's dynamic part, the Pokemon features and the head, and the
embedding widths cost nothing at run time. The tables are indexed by raw engine id: the name
vocabulary is applied while folding. A data fix to MOVE_TABLE is picked up at the next load.

layout(dims) is the one place the packed offsets are derived; pack and the kernels both use it.

Every layer is kept by column (one input's weights to every unit together) and an input of 0 is skipped:
the encoder's features and everything after a relu are mostly 0, so a leaf multiplies about a fifth of
its weights.

Pooling is over what exists: a Pokemon's moves by mean over its non-empty move slots, the bench by
mean over live bench Pokemon (zero if none). Fainted and empty slots don't enter at all.

Classes (weights.CLASS_NAMES): loss, then win with 0-5 of my Pokemon dead at the end, counted like
evaluate_terminal's dead (party size minus alive). A win with fewer deaths than already happened,
or with all of the party dead, can't happen: those are set to 0 and the rest renormalized.

The who head (WORTH_PLAN.md Step 7) gives each live Pokemon of mine a logit l_i from its encoding,
head2's output and whether it's active. Given that k of the live ones die in a win, the chance that
it's exactly the set S is prod_{i in S} exp(l_i) / e_k, e_k the sum of that product over every set
of k. outcome_value goes over every set of the live ones (at most 64) with the class of its death
count and prices each with evaluate_terminal's cost: the step, each death's worth (the ones already
dead included), the turn penalty and the floor. So the value is exact for any worths and numbers
given the classes and the who weights. The who logits, the worths and the per-slot P(win and dead)
sit in the last VALUE_SCRATCH floats of scratch.

The policy head (NN_PLAN Step 10c), in files that have one, scores the actions of ACTION_ORDER (N_ACTIONS
slots: 4 moves, Struggle, 6 switches) from what the value's forward leaves in scratch: a move's encoding
or that Pokemon's, the foe's active, head2's output, and policy_feats, which the value doesn't use.
leaf_policy does both in one call and turns the valid actions' logits into priors. pack_policy keeps its
weights by column too.

reference(...) is the same network in plain numpy without folding, for tests and the Step 6 parity
check.
"""
import numpy as np
from Utils.jit import njit
from Models.move import MOVE_TABLE
from Models.constants import _FIELD_TURN, _POK_WORTH
from Models.idx_const import POK_LEN, DEFAULT_WORTH
from NeuralNetwork.models import (
    SLOTS, N_MOVES, N_POK_IDS, MOVE_STATIC_LEN, MOVE_DYN_LEN, MOVE_LEN, POK_LEN_NN, POK_NAMES,
    FIELD_FEATS, FEATS_LEN, IDS_LEN, MOVES_OFFSET, POKS_OFFSET, FIELD_OFFSET, MOVE_IDS_OFFSET,
    POLICY_FEATS, encode, policy_feats, write_move_static,
)
from NeuralNetwork.weights import CLASSES, ID_KINDS, engine_rows, load
from SearchEngine.mcts_eval import DEATH_STEP, DEATH_COST, MIN_WIN_VALUE

ALIVE = POK_NAMES.index('alive')
HALF = SLOTS // 2
N_DIMS = 8  # move, pokemon, hidden widths, move, species, ability, item id counts, who width
# The end of scratch: who logits, worths and P(win and dead) per slot of mine, then the e_k sums
VALUE_SCRATCH = 3 * HALF + CLASSES
# ACTION_ORDER's slots: moves, Struggle, switches to party slots 0-5
N_ACTIONS = N_MOVES + 1 + HALF


# ── Layout ────────────────────────────────────────────────────────────────────

@njit
def layout(dims):
    """Offsets into w: move table, dynamic weights, Pokemon weights, species, ability and item
    tables, head1, head2, out, who1, who2, end"""
    m = dims[0]
    p = dims[1]
    h = dims[2]
    k = dims[7]
    o_move = 0
    o_dyn = o_move + dims[3] * m
    o_pok = o_dyn + m * MOVE_DYN_LEN
    o_species = o_pok + p * (POK_LEN_NN + m)
    o_ability = o_species + dims[4] * p
    o_item = o_ability + dims[5] * p
    o_head1 = o_item + dims[6] * p
    o_head2 = o_head1 + h * (4 * p + FIELD_FEATS) + h
    o_out = o_head2 + h * h + h
    o_who1 = o_out + CLASSES * h + CLASSES
    o_who2 = o_who1 + k * (p + h + 1) + k
    end = o_who2 + k + 1
    return o_move, o_dyn, o_pok, o_species, o_ability, o_item, o_head1, o_head2, o_out, o_who1, o_who2, end


@njit
def scratch_len(dims):
    """Floats of scratch the forward needs: move pools, Pokemon embeddings, a move's encoding, the head
    input, two hidden layers, the who layer's shared part and units, and VALUE_SCRATCH"""
    m = dims[0]
    p = dims[1]
    h = dims[2]
    return (SLOTS * m + SLOTS * p + m + (4 * p + FIELD_FEATS) + 2 * h + 2 * dims[7]
            + VALUE_SCRATCH)


@njit
def value_scratch(scratch):
    """(who logits, worths, P(win and dead), e_k sums): views of scratch's end"""
    v = scratch.shape[0] - VALUE_SCRATCH
    return (scratch[v:v + HALF], scratch[v + HALF:v + 2 * HALF], scratch[v + 2 * HALF:v + 3 * HALF],
            scratch[v + 3 * HALF:v + 3 * HALF + CLASSES])


# ── Kernels ───────────────────────────────────────────────────────────────────

@njit(fastmath=True)
def _add_columns(w, at, n, x, acc):
    """acc += W x, acc's n units, W by column from at. Inputs of 0 are skipped"""
    for j in range(x.shape[0]):
        v = x[j]
        if v != 0.0:
            col = w[at + j * n:at + (j + 1) * n]
            for i in range(n):
                acc[i] += col[i] * v


@njit(fastmath=True)
def _dense_relu(layer, x, out):
    """out = relu(W x + b), layer holds W by column and then b"""
    n_out = out.shape[0]
    bias = x.shape[0] * n_out
    out[:] = layer[bias:bias + n_out]
    _add_columns(layer, 0, n_out, x, out)
    for i in range(n_out):
        if not out[i] > 0.0:
            out[i] = 0.0


@njit(fastmath=True)
def _output(layer, x, probs):
    """The last layer, then softmax"""
    bias = x.shape[0] * CLASSES
    probs[:] = layer[bias:bias + CLASSES]
    _add_columns(layer, 0, CLASSES, x, probs)
    top = probs[0]
    for i in range(1, CLASSES):
        if probs[i] > top:
            top = probs[i]
    total = 0.0
    for i in range(CLASSES):
        probs[i] = np.exp(probs[i] - top)
        total += probs[i]
    for i in range(CLASSES):
        probs[i] = probs[i] / total


@njit
def _live(feats, s):
    return feats[POKS_OFFSET + s * POK_LEN_NN + ALIVE] > 0.5


@njit(fastmath=True)
def _move_encoding(move_table, w_dyn, move_id, dyn, enc):
    """The relu encoding of move_id with these dynamic inputs"""
    m = enc.shape[0]
    enc[:] = move_table[move_id * m:(move_id + 1) * m]
    _add_columns(w_dyn, 0, m, dyn, enc)
    for i in range(m):
        if not enc[i] > 0.0:
            enc[i] = 0.0


@njit(fastmath=True)
def _move_pool(move_table, w_dyn, m, feats, ids, s, pool, enc):
    """Mean of the relu move encodings of slot s's non-empty moves. enc is scratch"""
    for i in range(m):
        pool[i] = 0.0
    n = 0
    for k in range(N_MOVES):
        move_id = ids[MOVE_IDS_OFFSET + s * N_MOVES + k]
        if move_id == 0:
            continue
        c = MOVES_OFFSET + (s * N_MOVES + k) * MOVE_LEN + MOVE_STATIC_LEN
        _move_encoding(move_table, w_dyn, move_id, feats[c:c + MOVE_DYN_LEN], enc)
        for i in range(m):
            pool[i] += enc[i]
        n += 1
    if n > 0:
        inv = 1.0 / n
        for i in range(m):
            pool[i] *= inv


@njit(fastmath=True)
def _pokemon(w, offs, p, feats, ids, s, pool, emb):
    """Slot s's Pokemon encoding: its features and move pool through the Pokemon layer, plus its
    folded species, ability and item rows"""
    o_pok, o_species, o_ability, o_item = offs[2], offs[3], offs[4], offs[5]
    features = feats[POKS_OFFSET + s * POK_LEN_NN:POKS_OFFSET + (s + 1) * POK_LEN_NN]
    base = s * N_POK_IDS
    species = w[o_species + ids[base] * p:o_species + (ids[base] + 1) * p]
    ability = w[o_ability + ids[base + 1] * p:o_ability + (ids[base + 1] + 1) * p]
    item = w[o_item + ids[base + 2] * p:o_item + (ids[base + 2] + 1) * p]
    for i in range(p):
        emb[i] = species[i] + ability[i] + item[i]
    _add_columns(w, o_pok, p, features, emb)
    _add_columns(w, o_pok + POK_LEN_NN * p, p, pool, emb)
    for i in range(p):
        if not emb[i] > 0.0:
            emb[i] = 0.0


@njit(fastmath=True)
def _head_input(feats, emb, p, hin):
    """My active, foe active, my bench mean, foe bench mean, field. A fainted active is zeros"""
    for k in range(4 * p):
        hin[k] = 0.0
    for side in range(2):
        first = side * HALF
        if _live(feats, first):
            e = emb[first * p:(first + 1) * p]
            out = hin[side * p:(side + 1) * p]
            for k in range(p):
                out[k] = e[k]
        bench = hin[(2 + side) * p:(3 + side) * p]
        n = 0
        for s in range(first + 1, first + HALF):
            if _live(feats, s):
                e = emb[s * p:(s + 1) * p]
                for k in range(p):
                    bench[k] += e[k]
                n += 1
        if n > 0:
            inv = 1.0 / n
            for k in range(p):
                bench[k] *= inv
    field = feats[FIELD_OFFSET:FIELD_OFFSET + FIELD_FEATS]
    tail = hin[4 * p:]
    for k in range(FIELD_FEATS):
        tail[k] = field[k]


@njit(fastmath=True)
def _who(w_who1, w_who2, feats, emb, p, hidden, shared, unit, logits):
    """The who logit of each live slot of mine (0 for the others): who1 on [its encoding, hidden,
    active], relu, then who2. who1's hidden part is the same for every slot, so it's done once. unit is
    scratch"""
    h = hidden.shape[0]
    k = shared.shape[0]
    active = w_who1[(p + h) * k:(p + h + 1) * k]
    shared[:] = w_who1[(p + h + 1) * k:(p + h + 2) * k]
    _add_columns(w_who1, p * k, k, hidden, shared)
    for s in range(HALF):
        logits[s] = 0.0
        if not _live(feats, s):
            continue
        unit[:] = shared
        if s == 0:
            for i in range(k):
                unit[i] += active[i]
        _add_columns(w_who1, 0, k, emb[s * p:(s + 1) * p], unit)
        out = w_who2[k]
        for i in range(k):
            if unit[i] > 0.0:
                out += w_who2[i] * unit[i]
        logits[s] = out


@njit
def mask_classes(feats, slot_map, probs):
    """Zeroes the wins that can't happen given my deaths so far and party size, renormalizes"""
    team = 0
    alive = 0
    for s in range(HALF):
        if slot_map[s] >= 0:
            team += 1
            if _live(feats, s):
                alive += 1
    dead = team - alive
    total = probs[0]
    for d in range(CLASSES - 1):
        if d < dead or d > team - 1:
            probs[1 + d] = 0.0
        total += probs[1 + d]
    for i in range(CLASSES):
        probs[i] = probs[i] / total


@njit(fastmath=True)
def forward(feats, ids, slot_map, w, dims, scratch, probs):
    """The network on an encoded state, probs gets the masked class probabilities and value_scratch the
    who logits"""
    m = dims[0]
    p = dims[1]
    h = dims[2]
    k = dims[7]
    offs = layout(dims)
    move_table = w[offs[0]:offs[1]]
    w_dyn = w[offs[1]:offs[2]]
    pools = scratch[:SLOTS * m]
    used = SLOTS * m
    emb = scratch[used:used + SLOTS * p]
    used += SLOTS * p
    enc = scratch[used:used + m]
    used += m
    hin = scratch[used:used + 4 * p + FIELD_FEATS]
    used += 4 * p + FIELD_FEATS
    a = scratch[used:used + h]
    b = scratch[used + h:used + 2 * h]
    shared = scratch[used + 2 * h:used + 2 * h + k]
    unit = scratch[used + 2 * h + k:used + 2 * h + 2 * k]
    for s in range(SLOTS):
        if not _live(feats, s):
            continue
        pool = pools[s * m:(s + 1) * m]
        _move_pool(move_table, w_dyn, m, feats, ids, s, pool, enc)
        _pokemon(w, offs, p, feats, ids, s, pool, emb[s * p:(s + 1) * p])
    _head_input(feats, emb, p, hin)
    _dense_relu(w[offs[6]:offs[7]], hin, a)
    _dense_relu(w[offs[7]:offs[8]], a, b)
    _output(w[offs[8]:offs[9]], b, probs)
    mask_classes(feats, slot_map, probs)
    _who(w[offs[9]:offs[10]], w[offs[10]:offs[11]], feats, emb, p, b, shared, unit,
         value_scratch(scratch)[0])


@njit
def evaluate(battle_array, w, dims, feats, ids, slot_map, scratch, probs):
    """encode, then forward. Reads battle_array only, draws no RNG, allocates nothing"""
    encode(battle_array, feats, ids, slot_map)
    forward(feats, ids, slot_map, w, dims, scratch, probs)


@njit
def outcome_value(probs, logits, exists, alive, worth, turn_penalty, marg, e):
    """(value, win, dead) from the class probabilities and the who logits, see the module doc.
    exists and alive are bitmasks over my slots, worth their Pok.WORTH. win is P(win), dead the
    expected deaths summed over the win classes (so dead / win is the deaths per win). marg gets
    P(win and that slot dead) per slot, e is float64 scratch for the e_k sums (in float32 a set of five can
    weigh 0)"""
    top = 0.0
    first = True
    for s in range(HALF):
        if (alive >> s) & 1 and (first or logits[s] > top):
            top = float(logits[s])
            first = False
    n_alive = 0
    dead_now = 0
    cost_now = 0.0
    for s in range(HALF):
        if (alive >> s) & 1:
            n_alive += 1
        elif (exists >> s) & 1:
            dead_now += 1
            cost_now += DEATH_COST * worth[s] / DEFAULT_WORTH
    for c in range(CLASSES):
        e[c] = 0.0
    for subset in range(1 << HALF):
        if subset & ~alive:
            continue
        n = 0
        log_w = 0.0
        for s in range(HALF):
            if (subset >> s) & 1:
                n += 1
                log_w += float(logits[s]) - top
        e[n] += np.exp(log_w)
    win = 0.0
    dead = 0.0
    for d in range(CLASSES - 1):
        win += probs[1 + d]
        dead += probs[1 + d] * d
    for s in range(HALF):
        marg[s] = win if (exists >> s) & 1 and not (alive >> s) & 1 else 0.0
    value = 0.0
    for subset in range(1 << HALF):
        if subset & ~alive:
            continue
        n = 0
        log_w = 0.0
        cost = cost_now
        for s in range(HALF):
            if (subset >> s) & 1:
                n += 1
                log_w += float(logits[s]) - top
                cost += DEATH_COST * worth[s] / DEFAULT_WORTH
        d = dead_now + n
        if n == n_alive or d > CLASSES - 2 or probs[1 + d] <= 0.0:
            continue
        share = probs[1 + d] * np.exp(log_w) / e[n]
        win_value = 1.0 if d == 0 else 1.0 - DEATH_STEP - cost
        value += share * max(MIN_WIN_VALUE, win_value - turn_penalty)
        for s in range(HALF):
            if (subset >> s) & 1:
                marg[s] += share
    return value, win, dead


@njit
def my_slots(battle_array, feats, slot_map, worth):
    """(exists, alive) bitmasks over my slots, worth gets each one's Pok.WORTH (0 for an empty slot)"""
    exists = 0
    alive = 0
    for s in range(HALF):
        worth[s] = 0.0
        if slot_map[s] < 0:
            continue
        exists |= 1 << s
        worth[s] = battle_array[slot_map[s] * POK_LEN + _POK_WORTH]
        if _live(feats, s):
            alive |= 1 << s
    return exists, alive


@njit
def leaf_value(battle_array, w, dims, feats, ids, slot_map, scratch, probs):
    """(value, win, dead) for the search's backprop, outcome_value at the current turn's penalty (the
    least it can still be): every win set priced like evaluate_terminal"""
    evaluate(battle_array, w, dims, feats, ids, slot_map, scratch, probs)
    logits, worth, marg, _ = value_scratch(scratch)
    e = np.zeros(CLASSES)
    exists, alive = my_slots(battle_array, feats, slot_map, worth)
    turn_penalty = min(0.10, battle_array[_FIELD_TURN] * 0.0005)
    return outcome_value(probs, logits, exists, alive, worth, turn_penalty, marg, e)


# ── Policy head ───────────────────────────────────────────────────────────────

@njit
def policy_layout(dims, n):
    """Offsets into pack_policy's array for n hidden units: the part both heads share ((pokemon + hidden +
    POLICY_FEATS) inputs, 2n units, moves first), its bias, the move encoding, the switch's Pokemon and its
    inputs, the two output layers (n weights and a bias each), end"""
    p = dims[1]
    o_bias = (p + dims[2] + POLICY_FEATS) * 2 * n
    o_move = o_bias + 2 * n
    o_switch = o_move + dims[0] * n
    o_move_out = o_switch + (p + POLICY_FEATS) * n
    o_switch_out = o_move_out + n + 1
    return o_bias, o_move, o_switch, o_move_out, o_switch_out, o_switch_out + n + 1


@njit(fastmath=True)
def _output_unit(pw, at, acc):
    """relu(acc) times the output weights at at, plus its bias"""
    n = acc.shape[0]
    z = pw[at + n]
    row = pw[at:at + n]
    for i in range(n):
        if acc[i] > 0.0:
            z += row[i] * acc[i]
    return z


@njit(fastmath=True)
def policy_logits(mask, w, dims, feats, ids, slot_map, scratch, pw, n, extra, acc, logits):
    """The logits of the valid actions (mask's bits), 0 for the others. After evaluate on the same state
    (feats, ids, slot_map and scratch are its) and policy_feats (extra). acc is 3n + move floats of scratch"""
    m = dims[0]
    p = dims[1]
    h = dims[2]
    offs = layout(dims)
    o_bias, o_move, o_switch, o_move_out, o_switch_out, _ = policy_layout(dims, n)
    emb_at = SLOTS * m
    hidden_at = emb_at + SLOTS * p + m + 4 * p + FIELD_FEATS + h
    emb = scratch[emb_at:emb_at + SLOTS * p]
    both = acc[:2 * n]
    unit = acc[2 * n:3 * n]
    enc = acc[3 * n:3 * n + m]
    both[:] = pw[o_bias:o_bias + 2 * n]
    if _live(feats, HALF):
        _add_columns(pw, 0, 2 * n, emb[HALF * p:(HALF + 1) * p], both)
    _add_columns(pw, p * 2 * n, 2 * n, scratch[hidden_at:hidden_at + h], both)
    _add_columns(pw, (p + h) * 2 * n, 2 * n, extra[0], both)
    for a in range(N_ACTIONS):
        logits[a] = 0.0
    for k in range(N_MOVES + 1):
        if not mask >> k & 1:
            continue
        unit[:] = both[:n]
        if k < N_MOVES:
            c = MOVES_OFFSET + k * MOVE_LEN + MOVE_STATIC_LEN
            _move_encoding(w[offs[0]:offs[1]], w[offs[1]:offs[2]], ids[MOVE_IDS_OFFSET + k],
                           feats[c:c + MOVE_DYN_LEN], enc)
            _add_columns(pw, o_move, n, enc, unit)
        logits[k] = _output_unit(pw, o_move_out, unit)
    for s in range(HALF):
        party = slot_map[s]
        if party < 0 or not mask >> (N_MOVES + 1 + party) & 1:
            continue
        unit[:] = both[n:2 * n]
        if _live(feats, s):
            _add_columns(pw, o_switch, n, emb[s * p:(s + 1) * p], unit)
            _add_columns(pw, o_switch + p * n, n, extra[s], unit)
        logits[N_MOVES + 1 + party] = _output_unit(pw, o_switch_out, unit)


@njit
def policy_priors(logits, mask, priors):
    """Softmax of the valid actions' logits (mask's bits), 0 for the others. All 0 without a valid action (a
    battle that's over)"""
    top = 0.0
    first = True
    for a in range(N_ACTIONS):
        if mask >> a & 1 and (first or logits[a] > top):
            top = logits[a]
            first = False
    total = 0.0
    for a in range(N_ACTIONS):
        priors[a] = np.exp(logits[a] - top) if mask >> a & 1 else 0.0
        total += priors[a]
    if total > 0.0:
        for a in range(N_ACTIONS):
            priors[a] /= total


@njit
def leaf_policy(battle_array, mask, w, dims, feats, ids, slot_map, scratch, probs, pw, n, extra, acc, logits,
                priors):
    """leaf_value, and the policy's priors over mask's actions in priors"""
    out = leaf_value(battle_array, w, dims, feats, ids, slot_map, scratch, probs)
    policy_feats(battle_array, feats, slot_map, extra)
    policy_logits(mask, w, dims, feats, ids, slot_map, scratch, pw, n, extra, acc, logits)
    policy_priors(logits, mask, priors)
    return out


@njit
def _buffers(dims):
    return (np.zeros(FEATS_LEN, dtype=np.float32), np.zeros(IDS_LEN, dtype=np.int32),
            np.zeros(SLOTS, dtype=np.int32), np.zeros(scratch_len(dims), dtype=np.float32),
            np.zeros(CLASSES, dtype=np.float32))


@njit
def network_outputs(states, w, dims):
    """For a block of battle_arrays: the class probabilities, the value without the turn penalty and
    P(win and dead) per Pokemon of mine by battle_array index (Gate 1)"""
    feats, ids, slot_map, scratch, probs = _buffers(dims)
    n = states.shape[0]
    out_probs = np.zeros((n, CLASSES))
    values = np.zeros(n)
    marg_by_index = np.zeros((n, HALF))
    e = np.zeros(CLASSES)
    for r in range(n):
        battle_array = states[r]
        evaluate(battle_array, w, dims, feats, ids, slot_map, scratch, probs)
        logits, worth, marg, _ = value_scratch(scratch)
        exists, alive = my_slots(battle_array, feats, slot_map, worth)
        values[r] = outcome_value(probs, logits, exists, alive, worth, 0.0, marg, e)[0]
        for c in range(CLASSES):
            out_probs[r, c] = probs[c]
        for s in range(HALF):
            if slot_map[s] >= 0:
                marg_by_index[r, slot_map[s]] = marg[s]
    return out_probs, values, marg_by_index


@njit
def batch_values(probs, logits, exists, alive, worth):
    """outcome_value's value without the turn penalty for rows of network outputs (training's
    validation): probs (n, CLASSES), logits and worth (n, HALF) by slot, exists and alive bitmasks"""
    n = probs.shape[0]
    values = np.zeros(n)
    marg = np.zeros(HALF)
    e = np.zeros(CLASSES)
    for r in range(n):
        values[r] = outcome_value(probs[r], logits[r], exists[r], alive[r], worth[r], 0.0, marg, e)[0]
    return values


@njit
def _evaluate_alloc(battle_array, w, dims):
    feats = np.zeros(FEATS_LEN, dtype=np.float32)
    ids = np.zeros(IDS_LEN, dtype=np.int32)
    slot_map = np.zeros(SLOTS, dtype=np.int32)
    scratch = np.zeros(scratch_len(dims), dtype=np.float32)
    probs = np.zeros(CLASSES, dtype=np.float32)
    evaluate(battle_array, w, dims, feats, ids, slot_map, scratch, probs)
    return probs


# ── Python side ───────────────────────────────────────────────────────────────

@njit
def _static_move_rows(n):
    out = np.zeros(n * MOVE_STATIC_LEN, dtype=np.float32)
    for move_id in range(n):
        write_move_static(out, move_id * MOVE_STATIC_LEN, move_id)
    return out.reshape(n, MOVE_STATIC_LEN)


def _layer(W, b):
    """W by column, then b"""
    return np.concatenate((np.asarray(W, dtype=np.float64).T.ravel(), np.asarray(b, dtype=np.float64)))


def _engine_embeddings(model):
    """kind -> embedding row per engine id, through the file's vocabulary"""
    return {kind: model.params[f"emb.{kind}"].astype(np.float64)[engine_rows(model.vocab[kind], kind)[0]]
            for kind in ID_KINDS}


def pack(model):
    """(w, dims) for the kernels: the id-only parts folded per engine id, see the module doc"""
    P = {k: v.astype(np.float64) for k, v in model.params.items()}
    emb = _engine_embeddings(model)
    m = P["move.b"].shape[0]
    p = P["pok.b"].shape[0]
    h = P["head1.b"].shape[0]
    n_move = MOVE_TABLE.shape[0]
    assert emb["move"].shape[0] == n_move, "MoveName and MOVE_TABLE disagree on the move count"
    static = _static_move_rows(n_move).astype(np.float64)
    move_W = P["move.W"]
    move_table = static @ move_W[:, :MOVE_STATIC_LEN].T + emb["move"] @ move_W[:, MOVE_LEN:].T + P["move.b"]
    w_dyn = move_W[:, MOVE_STATIC_LEN:MOVE_LEN]
    pok_W = P["pok.W"]
    c = POK_LEN_NN + m
    tables = []
    for kind in ("species", "ability", "item"):
        e = emb[kind]
        tables.append(e @ pok_W[:, c:c + e.shape[1]].T)
        c += e.shape[1]
    tables[0] = tables[0] + P["pok.b"]
    dims = np.array([m, p, h, n_move] + [t.shape[0] for t in tables] + [P["who1.b"].shape[0]], dtype=np.int64)
    w = np.concatenate([
        move_table.ravel(), w_dyn.T.ravel(), pok_W[:, :POK_LEN_NN + m].T.ravel(),
        *(t.ravel() for t in tables),
        _layer(P["head1.W"], P["head1.b"]), _layer(P["head2.W"], P["head2.b"]),
        _layer(P["out.W"], P["out.b"]), _layer(P["who1.W"], P["who1.b"]), _layer(P["who2.W"], P["who2.b"]),
    ]).astype(np.float32)
    assert w.shape[0] == layout(dims)[-1], "pack and layout disagree"
    return w, dims


def pack_policy(model):
    """(policy array, hidden units) for policy_logits, None for a model without a policy head"""
    if "pmove1.W" not in model.params:
        return None
    P = {k: v.astype(np.float64) for k, v in model.params.items()}
    m = P["move.b"].shape[0]
    p = P["pok.b"].shape[0]
    h = P["head1.b"].shape[0]
    move_W, switch_W = P["pmove1.W"], P["pswitch1.W"]
    # The units' inputs in the weights file are [move encoding, foe, hidden, active's] and
    # [that Pokemon, foe, hidden, its, active's]
    shared = np.concatenate((move_W[:, m:], switch_W[:, np.r_[p:2 * p + h, 2 * p + h + POLICY_FEATS:
                                                              2 * p + h + 2 * POLICY_FEATS]]))
    own = switch_W[:, np.r_[0:p, 2 * p + h:2 * p + h + POLICY_FEATS]]
    n = P["pmove1.b"].shape[0]
    w = np.concatenate([
        shared.T.ravel(), P["pmove1.b"], P["pswitch1.b"], move_W[:, :m].T.ravel(),
        own.T.ravel(), P["pmove2.W"].ravel(), P["pmove2.b"], P["pswitch2.W"].ravel(), P["pswitch2.b"],
    ]).astype(np.float32)
    dims = np.array([m, p, h] + [0] * (N_DIMS - 3), dtype=np.int64)
    assert w.shape[0] == policy_layout(dims, n)[-1], "pack_policy and policy_layout disagree"
    return w, n


def load_net(path):
    """(w, dims) from a weights file, checked by weights.load"""
    return pack(load(path))


def new_buffers(dims):
    """(feats, ids, slot_map, scratch, probs) for evaluate"""
    return (
        np.zeros(FEATS_LEN, dtype=np.float32), np.zeros(IDS_LEN, dtype=np.int32),
        np.zeros(SLOTS, dtype=np.int32), np.zeros(scratch_len(dims), dtype=np.float32),
        np.zeros(CLASSES, dtype=np.float32),
    )


class Net:
    """A loaded network and its buffers, for the search's leaves (SearchEngine/my_mcts._evaluate_leaf)"""
    def __init__(self, w, dims, path=None, policy=None):
        self.w = w
        self.dims = dims
        self.path = path
        self.buffers = new_buffers(dims)
        self.policy = policy
        if policy is not None:
            n = policy[1]
            self.policy_buffers = (
                np.zeros((HALF, POLICY_FEATS), dtype=np.float32),
                np.zeros(3 * n + int(dims[0]), dtype=np.float32), np.zeros(N_ACTIONS),
            )

    @classmethod
    def load(cls, path):
        """From a weights file, checked by weights.load"""
        model = load(path)
        return cls(*pack(model), path, pack_policy(model))

    def leaf_value(self, battle_array):
        """(value, win, dead), see leaf_value"""
        return leaf_value(battle_array, self.w, self.dims, *self.buffers)

    def leaf_policy(self, battle_array, mask, priors):
        """leaf_value, and the policy's priors over mask's actions in priors (N_ACTIONS floats). Only for a
        network with a policy head"""
        return leaf_policy(battle_array, mask, self.w, self.dims, *self.buffers, *self.policy,
                           *self.policy_buffers, priors)


def evaluate_array(battle_array, w, dims):
    """evaluate with its own buffers, for tests and tools: the 7 probabilities"""
    return _evaluate_alloc(battle_array, w, dims)


def who_array(battle_array, w, dims):
    """evaluate with its own buffers, for tests and tools: the who logits by slot of mine"""
    buffers = new_buffers(dims)
    evaluate(battle_array, w, dims, *buffers)
    return value_scratch(buffers[3])[0].astype(np.float64)


def _relu(x):
    return np.maximum(x, 0.0)


def reference(model, feats, ids, slot_map):
    """The same network in float64 numpy, unfolded: embeddings looked up by vocabulary and
    concatenated onto each layer's input. (probs, who logits by slot of mine, 0 for one not live)"""
    P = {k: v.astype(np.float64) for k, v in model.params.items()}
    emb = _engine_embeddings(model)
    feats = np.asarray(feats, dtype=np.float64)
    p = P["pok.b"].shape[0]
    live = [feats[POKS_OFFSET + s * POK_LEN_NN + ALIVE] > 0.5 for s in range(SLOTS)]
    pok_emb = np.zeros((SLOTS, p))
    for s in range(SLOTS):
        if not live[s]:
            continue
        encs = []
        for k in range(N_MOVES):
            move_id = ids[MOVE_IDS_OFFSET + s * N_MOVES + k]
            if move_id == 0:
                continue
            c = MOVES_OFFSET + (s * N_MOVES + k) * MOVE_LEN
            x = np.concatenate((feats[c:c + MOVE_LEN], emb["move"][move_id]))
            encs.append(_relu(P["move.W"] @ x + P["move.b"]))
        pool = np.mean(encs, axis=0) if encs else np.zeros(P["move.b"].shape[0])
        base = s * N_POK_IDS
        x = np.concatenate((
            feats[POKS_OFFSET + s * POK_LEN_NN:POKS_OFFSET + (s + 1) * POK_LEN_NN], pool,
            emb["species"][ids[base]], emb["ability"][ids[base + 1]], emb["item"][ids[base + 2]],
        ))
        pok_emb[s] = _relu(P["pok.W"] @ x + P["pok.b"])
    parts = []
    for side in range(2):
        first = side * HALF
        parts.append(pok_emb[first] if live[first] else np.zeros(p))
    for side in range(2):
        first = side * HALF
        bench = [pok_emb[s] for s in range(first + 1, first + HALF) if live[s]]
        parts.append(np.mean(bench, axis=0) if bench else np.zeros(p))
    x = np.concatenate(parts + [feats[FIELD_OFFSET:FIELD_OFFSET + FIELD_FEATS]])
    x = _relu(P["head1.W"] @ x + P["head1.b"])
    x = _relu(P["head2.W"] @ x + P["head2.b"])
    logits = P["out.W"] @ x + P["out.b"]
    probs = np.exp(logits - logits.max())
    probs = (probs / probs.sum()).astype(np.float32)
    mask_classes(feats.astype(np.float32), np.asarray(slot_map), probs)
    who = np.zeros(HALF)
    for s in range(HALF):
        if live[s]:
            z = _relu(P["who1.W"] @ np.concatenate((pok_emb[s], x, [1.0 if s == 0 else 0.0])) + P["who1.b"])
            who[s] = (P["who2.W"] @ z + P["who2.b"])[0]
    return probs.astype(np.float64), who
