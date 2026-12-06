import numpy as np

from .. import contracts as C


def fix_choice(mask_row, a):
    """Any choice the mask removed becomes keep (or go-around if keep is masked too)."""
    if mask_row[a]:
        return a
    if mask_row[C.KEEP]:
        return C.KEEP
    return C.GOAROUND if mask_row[C.GOAROUND] else int(np.nonzero(mask_row)[0][0])


class Controller:
    name = "base"
    rule_masks = True        # False: run this controller in an env without the safety rule masks (see FixedPath)

    def reset(self, seed=None):
        pass

    def act(self, obs, mask):
        raise NotImplementedError
