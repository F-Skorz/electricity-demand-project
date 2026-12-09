###############################
###############################
##                                                          ##
##          src/feature_anal_eng.py          ##
##                                                          ##
###############################
###############################

from __future__ import annotations
import numpy as np
import pandas as pd
import warnings

def add_innerness_and_outerness(df, flag_col, *, before=None, after=None):
    """
    Return a copy of `df` (one row per consecutive day) with four columns
    giving each day's 1-based position inside its block of equal flags:

    - `<flag_col>_backw_innerness`: days since block start (1 = first day), inside 1-blocks, else 0
    - `<flag_col>_forw_innerness`:  days until block end   (1 = last day),  inside 1-blocks, else 0
    - `<flag_col>_backw_outerness`, `<flag_col>_forw_outerness`:  same for 0-blocks

    `before` / `after`: number of days by which the block touching the first /
    last row continues beyond the data (known from outside). `0` accepts the
    boundary as the block's end; `None` does the same but warns, since the
    boundary counts are then only lower bounds.
    """
    if flag_col not in df.columns:
        raise KeyError(f"There does not seem to be a '{flag_col}' in DataFrame '{df}'.")
    assert df[flag_col].isin([0, 1]).all(), f"{flag_col} must contain only 0 and 1, but no NaN values."

    for side, val in (("start", before), ("end", after)):
        if val is None:
            warnings.warn(f"Block at data {side} is cut off; counts there are lower bounds. "
                          f"Pass {'before' if side == 'start' else 'after'}=<days> (or 0) to silence.")
    before, after = before or 0, after or 0

    flags = df[flag_col].to_numpy()
    padded = pd.Series(np.concatenate([np.full(before, flags[0]), flags, np.full(after, flags[-1])]))
    run = (padded != padded.shift()).cumsum()
    backw = padded.groupby(run).cumcount().to_numpy() + 1
    forw = padded.groupby(run).cumcount(ascending=False).to_numpy() + 1
    sl = slice(before, before + len(flags))      # cut the padding off again
    backw, forw = backw[sl], forw[sl]

    out = df.copy()
    for name, target in (("innerness", 1), ("outerness", 0)):
        inside = flags == target
        out[f"{flag_col}_backw_{name}"] = np.where(inside, backw, 0).astype("int16")
        out[f"{flag_col}_forw_{name}"] = np.where(inside, forw, 0).astype("int16")
    return out

