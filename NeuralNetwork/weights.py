"""
Weights file: one .npz with the parameters by name, the id vocabularies and a JSON meta block.
numpy only, so the backend and the installer never need torch.

Parameters are kept in training form, W as (out, in) like torch.nn.Linear, b as (out,):

  emb.move (V, emb_move), emb.species, emb.ability, emb.item
      rows follow the file's vocabulary: row 0 UNK (a name this file doesn't know), row 1 NONE
      (engine id 0), then names
  move.W (move, MOVE_LEN + emb_move)        input: static part, dynamic part, id embedding
  pok.W  (pokemon, POK_LEN_NN + move + emb_species + emb_ability + emb_item)
                                            input: features, mean of its moves, the three ids
  head1.W (hidden, 4 * pokemon + FIELD_FEATS)
                                            input: my active, foe active, my bench mean, foe bench
                                            mean, field
  head2.W (hidden, hidden)
  out.W  (CLASSES, hidden)
  who1.W (who, pokemon + hidden + 1)        input: one Pokemon of mine, head2's output, whether it's active
  who2.W (1, who)                           its logit for "among the dead", given how many die

Only in a file whose widths have "policy", so a file without a policy head loads as before:

  pmove1.W (policy, move + pokemon + hidden + POLICY_FEATS)     input: a move's encoding (zeros for
                                            Struggle), the foe's active, head2's output, my active's inputs
  pmove2.W (1, policy)                      the move's logit
  pswitch1.W (policy, 2 * pokemon + hidden + 2 * POLICY_FEATS)  input: a Pokemon of mine, the foe's active,
                                            head2's output, its inputs, my active's inputs
  pswitch2.W (1, policy)                    the switch's logit

Vocabularies are names, so an id shift in the enums doesn't break a model: inference.pack maps
the engine's ids to these rows at load.

Load refuses a file whose battle layout or encoder differs from the current code and only warns
when the engine source changed.
"""
import json
import warnings
from dataclasses import dataclass
import numpy as np
from DataBase.MoveDB import MoveName
from DataBase.PkDB import PokemonName
from DataBase.AbilitiesDB import AbilityNames
from DataBase.ItemDB import ItemNames
from Utils.jit_cache import source_hash
from NeuralNetwork.models import (
    MOVE_LEN, POK_LEN_NN, FIELD_FEATS, POLICY_FEATS, ENCODER_VERSION, layout_hash, encoder_hash, policy_hash,
)

FORMAT = 2  # 2: the who head (WORTH_PLAN.md Step 7)
CLASS_NAMES = ("loss",) + tuple(f"win_{d}_dead" for d in range(6))
CLASSES = len(CLASS_NAMES)
UNK = "<unk>"
NONE = "<none>"
ID_KINDS = ("move", "species", "ability", "item")
_ENUMS = {"move": MoveName, "species": PokemonName, "ability": AbilityNames, "item": ItemNames}
ENGINE_DIRS = ("DataBase", "Engine", "Models")
DEFAULT_WIDTHS = {
    "move": 32, "pokemon": 64, "hidden": 128, "who": 32,
    "emb_move": 16, "emb_species": 16, "emb_ability": 8, "emb_item": 8,
}


class WeightsMismatch(ValueError):
    """The file was made for a different battle layout, encoder or parameter shape"""


@dataclass
class Model:
    """params: name -> float32 array, vocab: kind -> names by row, meta: the JSON block"""
    params: dict
    vocab: dict
    meta: dict


def engine_names(kind) -> tuple:
    """The current engine's names indexed by id, NONE at id 0"""
    pairs = [(v, k) for k, v in vars(_ENUMS[kind]).items() if k.isupper() and isinstance(v, int)]
    names = [NONE] * (max(v for v, _ in pairs) + 1)
    for value, name in pairs:
        names[value] = name
    return tuple(names)


def current_vocab() -> dict:
    """The vocabulary a new model gets: UNK, then the engine's names by id"""
    return {kind: (UNK,) + engine_names(kind) for kind in ID_KINDS}


def engine_rows(vocab_names, kind):
    """(rows, missing): rows[engine id] is that name's row in the file's vocabulary (UNK when the
    file doesn't have it), missing lists those names"""
    index = {name: i for i, name in enumerate(vocab_names)}
    names = engine_names(kind)
    rows = np.array([index.get(n, 0) for n in names], dtype=np.int64)
    missing = [n for n in names if n not in index]
    return rows, missing


def param_shapes(widths, vocab) -> dict:
    """Every parameter's shape for these widths and vocabulary sizes"""
    m, p, h = widths["move"], widths["pokemon"], widths["hidden"]
    pok_in = POK_LEN_NN + m + widths["emb_species"] + widths["emb_ability"] + widths["emb_item"]
    head_in = 4 * p + FIELD_FEATS
    shapes = {
        "emb.move": (len(vocab["move"]), widths["emb_move"]),
        "emb.species": (len(vocab["species"]), widths["emb_species"]),
        "emb.ability": (len(vocab["ability"]), widths["emb_ability"]),
        "emb.item": (len(vocab["item"]), widths["emb_item"]),
        "move.W": (m, MOVE_LEN + widths["emb_move"]), "move.b": (m,),
        "pok.W": (p, pok_in), "pok.b": (p,),
        "head1.W": (h, head_in), "head1.b": (h,),
        "head2.W": (h, h), "head2.b": (h,),
        "out.W": (CLASSES, h), "out.b": (CLASSES,),
        "who1.W": (widths["who"], p + h + 1), "who1.b": (widths["who"],),
        "who2.W": (1, widths["who"]), "who2.b": (1,),
    }
    if "policy" in widths:
        n = widths["policy"]
        shapes |= {
            "pmove1.W": (n, m + p + h + POLICY_FEATS), "pmove1.b": (n,),
            "pmove2.W": (1, n), "pmove2.b": (1,),
            "pswitch1.W": (n, 2 * p + h + 2 * POLICY_FEATS), "pswitch1.b": (n,),
            "pswitch2.W": (1, n), "pswitch2.b": (1,),
        }
    return shapes


def make_meta(widths, train=None) -> dict:
    """The meta block for a model built against the current code"""
    meta = {
        "format": FORMAT,
        "encoder_version": ENCODER_VERSION,
        "encoder_hash": encoder_hash(),
        "layout_hash": layout_hash(),
        "engine_hash": source_hash(ENGINE_DIRS),
        "widths": dict(widths),
        "classes": list(CLASS_NAMES),
        "train": dict(train or {}),
    }
    if "policy" in widths:
        meta["policy_hash"] = policy_hash()
    return meta


def random_model(widths=None, seed=0) -> Model:
    """Untrained weights (He init, small embeddings), for tests and timing"""
    widths = dict(widths or DEFAULT_WIDTHS)
    vocab = current_vocab()
    rng = np.random.default_rng(seed)
    params = {}
    for name, shape in param_shapes(widths, vocab).items():
        if name.startswith("emb."):
            params[name] = rng.normal(0.0, 0.5, shape)
        elif name.endswith(".W"):
            params[name] = rng.normal(0.0, np.sqrt(2.0 / shape[1]), shape)
        else:
            params[name] = rng.normal(0.0, 0.05, shape)
    params = {k: v.astype(np.float32) for k, v in params.items()}
    return Model(params, vocab, make_meta(widths, {"random_seed": seed}))


def save(path, model: Model):
    """Writes the .npz. Arrays and strings only, so loading needs no pickle"""
    arrays = {f"param/{k}": np.asarray(v, dtype=np.float32) for k, v in model.params.items()}
    arrays |= {f"vocab/{k}": np.array(v) for k, v in model.vocab.items()}
    arrays["meta"] = np.array(json.dumps(model.meta))
    np.savez_compressed(path, **arrays)


def check(model: Model):
    """Raises WeightsMismatch when the model doesn't fit the current code, warns when only the
    engine source differs or engine names are missing from its vocabulary"""
    meta = model.meta
    if meta.get("format") != FORMAT:
        raise WeightsMismatch(f"weights format {meta.get('format')}, this code reads {FORMAT}")
    if meta.get("layout_hash") != layout_hash():
        raise WeightsMismatch("weights were made for a different battle_array layout")
    if meta.get("encoder_hash") != encoder_hash():
        raise WeightsMismatch(
            f"weights were made for a different encoder (version {meta.get('encoder_version')}, "
            f"this code is version {ENCODER_VERSION})"
        )
    if "policy" in meta["widths"] and meta.get("policy_hash") != policy_hash():
        raise WeightsMismatch("the policy head was made for other inputs than POLICY_NAMES")
    if set(model.vocab) != set(ID_KINDS):
        raise WeightsMismatch(f"vocabularies {sorted(model.vocab)}, expected {sorted(ID_KINDS)}")
    shapes = param_shapes(meta["widths"], model.vocab)
    if set(model.params) != set(shapes):
        raise WeightsMismatch(f"parameters {sorted(model.params)}, expected {sorted(shapes)}")
    bad = [k for k, s in shapes.items() if tuple(model.params[k].shape) != s]
    if bad:
        raise WeightsMismatch(f"wrong shapes for {bad}")
    if meta.get("engine_hash") != source_hash(ENGINE_DIRS):
        warnings.warn("the engine changed since these weights were trained; consider retraining",
                      stacklevel=3)
    for kind in ID_KINDS:
        _, missing = engine_rows(model.vocab[kind], kind)
        if missing:
            warnings.warn(f"{len(missing)} {kind} names unknown to these weights, they use the "
                          f"unknown row: {missing[:10]}", stacklevel=3)


def load(path) -> Model:
    """Reads and checks a .npz written by save"""
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        params = {k[len("param/"):]: f[k].astype(np.float32) for k in f.files if k.startswith("param/")}
        vocab = {k[len("vocab/"):]: tuple(str(n) for n in f[k]) for k in f.files if k.startswith("vocab/")}
    model = Model(params, vocab, meta)
    check(model)
    return model
