"""Training the policy head (NN_PLAN Step 10c) on a value network that stays frozen, torch from
requirements-train.txt. The command line is NeuralNetwork/make_policy.py. The backend never imports this.

PolicyHead is inference.policy_logits in torch: the same layers, with parameters named so that add_policy maps
them one to one onto weights.py's names (pmove1.weight -> pmove1.W). The value network's parameters aren't
touched, so a file with the head has its values bit for bit.

The frozen network's part of the input (body) is computed once per position and kept on the GPU. The target is
the softmax of the actions' values over TEMPERATURE, and the loss is the cross-entropy over the valid actions.
Rows of held-out battles (trainset.is_val) are scored and never trained on: the value their argmax loses, by
the kind of the best action.
"""
import math
import time
import numpy as np
import torch
from torch import nn
from NeuralNetwork.decisions import BIG, KINDS, MATTERS, action_kinds
from NeuralNetwork.inference import ALIVE, HALF
from NeuralNetwork.models import (
    FIELD_OFFSET, MOVE_IDS_OFFSET, N_MOVES, POK_LEN_NN, POKS_OFFSET, POLICY_FEATS, SLOTS, policy_feats,
    policy_hash,
)
from NeuralNetwork.policy_data import action_values
from NeuralNetwork.train import LAYERS, ValueNet
from NeuralNetwork.trainset import encode_all, is_val
from NeuralNetwork.weights import CLASSES, ID_KINDS, Model, engine_names
from Utils.jit import njit

TEMPERATURE = 0.05
MASKED = -1e9
POLICY_LAYERS = ("pmove1", "pmove2", "pswitch1", "pswitch2")
BLOCK = 8192  # positions encoded or scored at a time


class PolicyHead(nn.Module):
    """The policy head, see the module doc. widths: the value network's plus the policy's"""

    def __init__(self, widths):
        super().__init__()
        m, p, h, n = widths["move"], widths["pokemon"], widths["hidden"], widths["policy"]
        self.pmove1 = nn.Linear(m + p + h + POLICY_FEATS, n)
        self.pmove2 = nn.Linear(n, 1)
        self.pswitch1 = nn.Linear(2 * p + h + 2 * POLICY_FEATS, n)
        self.pswitch2 = nn.Linear(n, 1)

    def forward(self, enc, pok, hidden, maps, extra):
        """(B, N_ACTIONS) logits. enc: my active's move encodings (B, N_MOVES, move), pok: mine and the foe's
        active (B, HALF + 1, pokemon), maps: my slots' party indexes (B, HALF), -1 for an empty one"""
        relu = torch.relu
        foe = pok[:, HALF]
        ctx = torch.cat((foe, hidden), -1)
        active = extra[:, :1]
        struggle = torch.zeros_like(enc[:, :1])
        moves = torch.cat((torch.cat((enc, struggle), 1), ctx.unsqueeze(1).expand(-1, N_MOVES + 1, -1),
                           active.expand(-1, N_MOVES + 1, -1)), -1)
        switches = torch.cat((pok[:, :HALF], ctx.unsqueeze(1).expand(-1, HALF, -1), extra,
                              active.expand(-1, HALF, -1)), -1)
        move = self.pmove2(relu(self.pmove1(moves))).squeeze(-1)
        switch = self.pswitch2(relu(self.pswitch1(switches))).squeeze(-1)
        # Encoder slots -> party slots, an empty one into a spare column
        out = torch.zeros(enc.shape[0], HALF + 1, dtype=switch.dtype, device=switch.device)
        out.scatter_(1, torch.where(maps < 0, torch.full_like(maps, HALF), maps), switch)
        return torch.cat((move, out[:, :HALF]), 1)


@njit
def _policy_rows(states, feats, slot_maps, out):
    for i in range(states.shape[0]):
        policy_feats(states[i], feats[i], slot_maps[i], out[i])


def policy_inputs(states, feats, slot_maps):
    """policy_feats for rows, (n, HALF, POLICY_FEATS)"""
    out = np.zeros((states.shape[0], HALF, POLICY_FEATS), dtype=np.float32)
    _policy_rows(np.ascontiguousarray(states), feats, slot_maps, out)
    return out


def value_net(model, device="cpu"):
    """The ValueNet of a weights.Model made by the current engine's vocabulary, in eval mode"""
    for kind in ID_KINDS:
        if model.vocab[kind][1:] != engine_names(kind):
            raise SystemExit(f"The model's {kind} vocabulary isn't the engine's, train it again first")
    net = ValueNet({k: v for k, v in model.meta["widths"].items() if k != "policy"})
    state = {f"emb.{k}.weight": torch.from_numpy(model.params[f"emb.{k}"]) for k in ID_KINDS}
    for name in LAYERS:
        state[f"{name}.weight"] = torch.from_numpy(model.params[f"{name}.W"])
        state[f"{name}.bias"] = torch.from_numpy(model.params[f"{name}.b"])
    net.load_state_dict(state)
    return net.to(device).eval()


def body(net, feats, ids):
    """(my active's move encodings, zero for an empty slot, Pokemon encodings, hidden layer) of a ValueNet,
    read off its layers as it runs"""
    seen = {}

    def keep(name):
        return lambda _module, _inputs, out: seen.__setitem__(name, out)

    hooks = [getattr(net, name).register_forward_hook(keep(name)) for name in ("move", "pok", "head2")]
    try:
        net(feats, ids, torch.ones(feats.shape[0], CLASSES, dtype=torch.bool, device=feats.device))
    finally:
        for hook in hooks:
            hook.remove()
    b = feats.shape[0]
    has = (ids[:, MOVE_IDS_OFFSET:MOVE_IDS_OFFSET + N_MOVES] != 0).unsqueeze(-1)
    live = feats[:, POKS_OFFSET:FIELD_OFFSET].view(b, SLOTS, POK_LEN_NN)[..., ALIVE] > 0.5
    return (torch.relu(seen["move"][:, 0]) * has, torch.relu(seen["pok"]) * live.unsqueeze(-1),
            torch.relu(seen["head2"]))


def features(net, states, device):
    """The head's inputs for a block of states, float16 on the device: enc, pok (mine and the foe's active),
    hidden, maps, extra"""
    parts = {k: [] for k in ("enc", "pok", "hidden", "maps", "extra")}
    with torch.no_grad():
        for a in range(0, states.shape[0], BLOCK):
            block = np.ascontiguousarray(states[a:a + BLOCK])
            feats, ids, slot_maps, _ = encode_all(block)
            enc, pok, hidden = body(net, torch.from_numpy(feats).to(device),
                                    torch.from_numpy(ids.astype(np.int64)).to(device))
            parts["enc"].append(enc.half())
            parts["pok"].append(pok[:, :HALF + 1].half())
            parts["hidden"].append(hidden.half())
            parts["maps"].append(torch.from_numpy(slot_maps[:, :HALF].astype(np.int64)).to(device))
            parts["extra"].append(torch.from_numpy(policy_inputs(block, feats, slot_maps)).to(device))
    return {k: torch.cat(v) for k, v in parts.items()}


def logits_of(head, inputs, rows):
    """The head's logits for these rows of features"""
    return head(inputs["enc"][rows].float(), inputs["pok"][rows].float(), inputs["hidden"][rows].float(),
                inputs["maps"][rows], inputs["extra"][rows])


def target(values, valid):
    """Softmax of the valid actions' values over TEMPERATURE, 0 elsewhere"""
    return torch.softmax(torch.where(valid, values, torch.full_like(values, MASKED)) / TEMPERATURE, -1)


def loss_of(logits, want, valid):
    """Cross-entropy of the valid actions' logits against want, mean over the batch"""
    logp = torch.log_softmax(logits.masked_fill(~valid, MASKED), -1)
    return -(want * logp.masked_fill(~valid, 0.0)).sum(-1).mean()


def score(picks, values, kinds):
    """{"lost", "mistakes", "big", "lost by kind"} of one pick per row: value lost against the best action,
    shares of MATTERS and BIG or more, and the mean lost where the best is each of KINDS"""
    rows = np.arange(len(picks))
    lost = values.max(1) - values[rows, picks]
    best_kind = kinds[rows, values.argmax(1)]
    by_kind = {k: float(lost[best_kind == i].mean()) if (best_kind == i).any() else float("nan")
               for i, k in enumerate(KINDS)}
    return {"lost": float(lost.mean()), "mistakes": float((lost >= MATTERS).mean()),
            "big": float((lost >= BIG).mean()), "by_kind": by_kind}


def baselines(rows, values, kinds, held_out, seed=0):
    """score of the held-out rows' picks that take no training: a random action and the stored
    1,000-iteration q"""
    v = values[held_out]
    rng = np.random.default_rng(seed)
    random_pick = np.array([rng.choice(np.flatnonzero(np.isfinite(row))) for row in v])
    stored = np.where(np.isfinite(v), rows["q1k"][held_out], -np.inf).argmax(1)
    return {"random": score(random_pick, v, kinds[held_out]), "stored q": score(stored, v, kinds[held_out])}


def train(model, rows, policy_width=32, epochs=15, batch=1024, lr=2e-3, weight_decay=1e-4, seed=0, log=print):
    """Trains a PolicyHead on model's frozen body over the data rows (policy_data.load_parts). Returns (the
    head, the history, the held-out baselines)"""
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = value_net(model, device)
    widths = net.widths | {"policy": policy_width}
    head = PolicyHead(widths).to(device)
    values = action_values(rows)
    held_out = np.flatnonzero(is_val(rows["seed"]))
    trained = torch.from_numpy(np.flatnonzero(~is_val(rows["seed"]))).to(device)
    kinds = action_kinds(rows["states"])
    base = baselines(rows, values, kinds, held_out, seed)
    inputs = features(net, rows["states"], device)
    v = torch.from_numpy(np.where(np.isfinite(values), values, 0.0).astype(np.float32)).to(device)
    valid = torch.from_numpy(np.isfinite(values)).to(device)
    want = target(v, valid)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * math.ceil(len(trained) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    history = []
    for epoch in range(epochs):
        t0 = time.perf_counter()
        head.train()
        total = 0.0
        for j in trained[torch.randperm(len(trained), device=device)].split(batch):
            loss = loss_of(logits_of(head, inputs, j), want[j], valid[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(j)
        row = {"epoch": epoch + 1, "train_loss": total / len(trained), "seconds": time.perf_counter() - t0}
        row |= evaluate_head(head, inputs, v, valid, values, kinds, held_out)
        history.append(row)
        log(f"epoch {epoch + 1}: train {row['train_loss']:.4f}, held-out {row['loss']:.4f}, "
            f"lost {row['lost']:.4f} ({', '.join(f'{k} {x:.4f}' for k, x in row['by_kind'].items())}), "
            f"mistakes {100 * row['mistakes']:.1f}%, big {100 * row['big']:.1f}%")
    return head, history, base


def evaluate_head(head, inputs, v, valid, values, kinds, held_out):
    """The held-out loss and score of the head's argmax, plus the prior mass on actions within MATTERS of the
    best"""
    head.eval()
    with torch.no_grad():
        rows = torch.from_numpy(held_out).to(v.device)
        out = torch.cat([logits_of(head, inputs, j).masked_fill(~valid[j], MASKED)
                         for j in rows.split(BLOCK)])
        loss = float(loss_of(out, target(v[rows], valid[rows]), valid[rows]))
        prior = torch.softmax(out, -1).double().cpu().numpy()
    vt = values[held_out]
    good = vt >= vt.max(1)[:, None] - MATTERS
    return {"loss": loss, "mass_on_good": float((prior * good).sum(1).mean())} | \
        score(out.argmax(1).cpu().numpy(), vt, kinds[held_out])


def add_policy(model, head, info):
    """model with the head's parameters added, ready for weights.save. Its values don't change"""
    params = dict(model.params)
    state = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in head.state_dict().items()}
    for name in POLICY_LAYERS:
        params[f"{name}.W"] = state[f"{name}.weight"]
        params[f"{name}.b"] = state[f"{name}.bias"]
    widths = dict(model.meta["widths"]) | {"policy": head.pmove1.out_features}
    meta = dict(model.meta) | {"widths": widths, "policy_hash": policy_hash(),
                               "train": dict(model.meta["train"]) | {"policy": dict(info)}}
    return Model(params, model.vocab, meta)

