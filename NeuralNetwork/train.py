"""Training the value network (NN_PLAN Step 6), torch from requirements-train.txt. The command line is
NeuralNetwork/make_model.py. The backend never imports this.

ValueNet is inference.reference in torch: the same layers, pooling and class mask, with parameters named so
that export() maps them one to one onto weights.py's names (emb.move.weight -> emb.move, move.weight ->
move.W, move.bias -> move.b). Engine id i is vocabulary row i + 1 (current_vocab puts UNK at row 0).

ShardStream feeds it: each DataLoader worker takes its share of the shards in an order drawn per epoch,
loads GROUP of them at a time, shuffles their rows together, encodes them with the njit encoder and yields
whole batches. Raw states stay in the shards, since a night of them doesn't fit in memory.

Loss: cross-entropy against trainset.soft_target. Impossible classes get MASKED logits rather than -inf, so
a zero target times their log-probability stays 0.
"""
import math
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from NeuralNetwork.inference import ALIVE, HALF
from NeuralNetwork.models import (
    SLOTS, N_MOVES, N_POK_IDS, MOVE_LEN, POK_LEN_NN, FIELD_FEATS, MOVES_OFFSET, POKS_OFFSET,
    FIELD_OFFSET, MOVE_IDS_OFFSET,
)
from NeuralNetwork.trainset import CLASS_VALUES, concat_rows, encode_all, load_rows, soft_target
from NeuralNetwork.weights import (
    CLASSES, DEFAULT_WIDTHS, ID_KINDS, Model, current_vocab, make_meta, param_shapes,
)

MASKED = -1e9
GROUP = 16       # shards shuffled together per worker
LAYERS = ("move", "pok", "head1", "head2", "out")


class ValueNet(nn.Module):
    """The value network, see the module doc"""

    def __init__(self, widths=None):
        super().__init__()
        self.widths = dict(widths or DEFAULT_WIDTHS)
        shapes = param_shapes(self.widths, current_vocab())
        self.emb = nn.ModuleDict({k: nn.Embedding(*shapes[f"emb.{k}"]) for k in ID_KINDS})
        for name in LAYERS:
            out_dim, in_dim = shapes[f"{name}.W"]
            setattr(self, name, nn.Linear(in_dim, out_dim))
        for e in self.emb.values():
            nn.init.normal_(e.weight, 0.0, 0.5)

    def forward(self, feats, ids, allowed):
        """Masked logits (B, CLASSES) from encoded rows: feats float32, ids int64, allowed bool"""
        relu = torch.relu
        b = feats.shape[0]
        moves = feats[:, MOVES_OFFSET:POKS_OFFSET].view(b, SLOTS, N_MOVES, MOVE_LEN)
        move_ids = ids[:, MOVE_IDS_OFFSET:].view(b, SLOTS, N_MOVES)
        x = relu(self.move(torch.cat((moves, self.emb["move"](move_ids + 1)), -1)))
        has = (move_ids != 0).unsqueeze(-1).to(x.dtype)
        pool = (x * has).sum(2) / has.sum(2).clamp(min=1.0)
        poks = feats[:, POKS_OFFSET:FIELD_OFFSET].view(b, SLOTS, POK_LEN_NN)
        pok_ids = ids[:, :MOVE_IDS_OFFSET].view(b, SLOTS, N_POK_IDS)
        x = torch.cat((poks, pool, self.emb["species"](pok_ids[..., 0] + 1),
                       self.emb["ability"](pok_ids[..., 1] + 1), self.emb["item"](pok_ids[..., 2] + 1)), -1)
        live = (poks[..., ALIVE] > 0.5).unsqueeze(-1).to(x.dtype)
        e = relu(self.pok(x)) * live

        def bench(first):
            return e[:, first + 1:first + HALF].sum(1) / live[:, first + 1:first + HALF].sum(1).clamp(min=1.0)

        field = feats[:, FIELD_OFFSET:FIELD_OFFSET + FIELD_FEATS]
        x = torch.cat((e[:, 0], e[:, HALF], bench(0), bench(HALF), field), -1)
        logits = self.out(relu(self.head2(relu(self.head1(x)))))
        return logits.masked_fill(~allowed, MASKED)


def export(net, train_info=None) -> Model:
    """The weights.Model of a ValueNet, ready for weights.save"""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    params = {f"emb.{k}": sd[f"emb.{k}.weight"] for k in ID_KINDS}
    for name in LAYERS:
        params[f"{name}.W"] = sd[f"{name}.weight"]
        params[f"{name}.b"] = sd[f"{name}.bias"]
    return Model(params, current_vocab(), make_meta(net.widths, train_info))


# ─── data ───────────────────────────────────────────────────────────────────────

def make_batch(rows, lam):
    """Tensors for one block of rows: feats, ids, allowed, target, outcome"""
    feats, ids, _, allowed = encode_all(rows["states"])
    target = soft_target(rows["counts"], rows["outcome"].astype(np.int64), allowed, lam)
    return (torch.from_numpy(feats), torch.from_numpy(ids.astype(np.int64)), torch.from_numpy(allowed),
            torch.from_numpy(target), torch.from_numpy(rows["outcome"].astype(np.int64)))


class ShardStream(IterableDataset):
    """Batches of training (val False) or validation rows, see the module doc"""

    def __init__(self, paths, val, batch, lam, seed=0):
        super().__init__()
        self.paths, self.val, self.batch, self.lam, self.seed = list(paths), val, batch, lam, seed
        self.epoch = 0

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        order = list(self.paths)
        if not self.val:
            np.random.default_rng((self.seed, self.epoch)).shuffle(order)
        rng = np.random.default_rng((self.seed, self.epoch, wid))
        mine = order[wid::nw]
        for g in range(0, len(mine), GROUP):
            rows = concat_rows([load_rows(p, self.val) for p in mine[g:g + GROUP]])
            n = rows["states"].shape[0]
            if n == 0:
                continue
            if not self.val:
                perm = rng.permutation(n)
                rows = {k: v[perm] for k, v in rows.items()}
            for a in range(0, n, self.batch):
                yield make_batch({k: v[a:a + self.batch] for k, v in rows.items()}, self.lam)


def loader(stream, workers):
    """A DataLoader over a ShardStream, its batches already made"""
    return DataLoader(stream, batch_size=None, num_workers=workers, pin_memory=torch.cuda.is_available(),
                      prefetch_factor=4 if workers else None, persistent_workers=False)


# ─── training ───────────────────────────────────────────────────────────────────

def soft_ce(logits, target):
    """Cross-entropy against a soft target, mean over the batch"""
    return -(target * torch.log_softmax(logits, -1)).sum(-1).mean()


def validate(net, stream, workers, device):
    """Validation numbers: loss against the soft target, cross-entropy against the real outcome, Brier on
    win and value error, all means over states"""
    values = torch.tensor(CLASS_VALUES, dtype=torch.float32, device=device)
    sums = dict.fromkeys(("loss", "ce", "brier", "value"), 0.0)
    n = 0
    net.eval()
    with torch.no_grad():
        for feats, ids, allowed, target, outcome in loader(stream, workers):
            feats, ids, allowed = feats.to(device), ids.to(device), allowed.to(device)
            target, outcome = target.to(device), outcome.to(device)
            logits = net(feats, ids, allowed)
            logp = torch.log_softmax(logits, -1)
            probs = logp.exp()
            k = outcome.shape[0]
            sums["loss"] += float(-(target * logp).sum())
            sums["ce"] += float(-logp.gather(1, outcome[:, None]).sum())
            sums["brier"] += float(((1.0 - probs[:, 0]) - (outcome > 0).float()).pow(2).sum())
            sums["value"] += float((probs @ values - values[outcome]).pow(2).sum())
            n += k
    net.train()
    return {k: v / max(n, 1) for k, v in sums.items()} | {"states": n}


def train(train_paths, val_paths, n_train, widths=None, epochs=6, batch=1024, lr=2e-3, weight_decay=1e-4,
          lam=1.0, workers=6, patience=3, seed=0, log=print, on_best=None):
    """Trains a ValueNet and returns (best net by validation cross-entropy against the real outcome,
    history). on_best(net, history) runs whenever the best improves"""
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = ValueNet(widths).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * math.ceil(n_train / batch) + epochs * len(train_paths) // GROUP + 1
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    train_stream = ShardStream(train_paths, False, batch, lam, seed)
    val_stream = ShardStream(val_paths, True, 4096, lam, seed)
    history, best, best_state, stale, step = [], math.inf, None, 0, 0
    for epoch in range(epochs):
        train_stream.epoch = epoch
        t0 = time.perf_counter()
        total, n = 0.0, 0
        for feats, ids, allowed, target, _ in loader(train_stream, workers):
            feats, ids = feats.to(device, non_blocking=True), ids.to(device, non_blocking=True)
            allowed, target = allowed.to(device, non_blocking=True), target.to(device, non_blocking=True)
            loss = soft_ce(net(feats, ids, allowed), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step < steps - 1:
                sched.step()
                step += 1
            total += loss.detach() * feats.shape[0]
            n += feats.shape[0]
        v = validate(net, val_stream, workers, device)
        row = {"epoch": epoch + 1, "train_loss": float(total) / max(n, 1), **{f"val_{k}": x for k, x in v.items()},
               "seconds": time.perf_counter() - t0, "lr": sched.get_last_lr()[0]}
        history.append(row)
        log(f"epoch {epoch + 1}: train {row['train_loss']:.4f}, val loss {v['loss']:.4f}, ce {v['ce']:.4f}, "
            f"brier {v['brier']:.4f}, value {v['value']:.4f} ({row['seconds']:.0f} s)")
        if v["ce"] < best - 1e-5:
            best, stale = v["ce"], 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
            if on_best:
                on_best(net, history)
        else:
            stale += 1
            if stale >= patience:
                log(f"no improvement in {patience} epochs, stopping")
                break
    net.load_state_dict(best_state)
    return net, history
