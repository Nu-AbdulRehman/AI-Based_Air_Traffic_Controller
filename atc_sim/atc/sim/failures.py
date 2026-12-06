"""Separation checks (13 section 4.2.4)."""


def wake_min_s(leader_class, follower_class, cfg):
    sep = cfg["separation"]
    if leader_class == "H" and follower_class == "M":
        return float(sep["wake_m_behind_h_s"])
    return float(sep["wake_s"])


def check_wake(prev, fid, wclass, t, cfg):
    """prev = (t, class, fid) of the previous touchdown (any aircraft) or None.
    Returns (gap_s, needed_s) if the gap is too small, else None."""
    if prev is None:
        return None
    gap = t - prev[0]
    need = wake_min_s(prev[1], wclass, cfg)
    if gap < need - 1e-6:
        return gap, need
    return None


def check_final_spacing(on_final, min_nm):
    """on_final: aircraft on final sorted by `rem` ascending (leader first).
    Yields (follower, leader, gap_nm) for each too-close consecutive pair."""
    out = []
    for lead, fol in zip(on_final, on_final[1:]):
        gap = fol.rem - lead.rem
        if gap < min_nm - 1e-9:
            out.append((fol, lead, gap))
    return out
