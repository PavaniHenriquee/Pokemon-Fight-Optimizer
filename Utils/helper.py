"""Helper functions"""
import random
import numpy as np
from Utils.jit import njit
from Utils.loader import TYPE_CHART
from Models.idx_const import Pok, POK_LEN, FIELD_LEN, DEFAULT_WORTH



@njit
def stage_to_multiplier(stages, stat) -> int:
    """Check how the stages are affecting the stats"""

    if stages >= 0:
        res = stat * (2 + stages) // 2
    else:
        res = stat * 2 // (2 - stages)

    return res


@njit
def get_type_effectiveness(atk_type, def_type1, def_type2):
    """Get how effective the type is against its target"""
    atk = atk_type
    type1 = def_type1
    type2 = def_type2
    den = 2
    result = TYPE_CHART[(atk * 19) + type1]
    if def_type2:
        result *= TYPE_CHART[(atk * 19) + type2]
        den = 4
    return result, den


@njit
def batch_independent_score_from_rand(rand, idx):
    """
    Rand is an array, where i'm getting the index of the move, so i'm checking the 
    x by 2 array where on the 'col' is how much score and the number out of 255 that is the
    percentage of chance of it adding it or not to the return
    """
    total = 0
    for i in range(6):
        chance = rand[idx, i, 1]
        if chance == 0:
            break
        score = rand[idx, i, 0]
        if random.getrandbits(8) < chance:
            total += score
    return total


def to_battle_array(my_pty, opp_pty, battlefield=None):
    """Transform both parties into a single flat battle array."""

    def get_party_arrays(party, max_size=6):
        arrays = []
        for i in range(max_size):
            try:
                arrays.append(party[i].to_np())
            except IndexError:
                arrays.append(np.zeros(POK_LEN, dtype=np.int32))
        return arrays

    # Process both parties
    my_data = get_party_arrays(my_pty)
    for arr in my_data:
        if arr[Pok.ID]:
            arr[Pok.WORTH] = DEFAULT_WORTH
    opp_data = get_party_arrays(opp_pty)

    # Handle battlefield with a simple fallback
    battlef = battlefield.to_array() if battlefield else np.zeros(FIELD_LEN, dtype=np.int32)


    return np.concatenate([*my_data, *opp_data, battlef], dtype=np.int32)
