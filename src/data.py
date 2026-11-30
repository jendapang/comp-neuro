"""Load Area2_Bump, align trials, bin, apply exclusions, and cache to results/data.npz.

Alignment: passive (ctr_hold_bump) trials at bump_time, active trials at move_onset_time.
"""
import json
import warnings

import numpy as np
import pandas as pd

from . import config as C

warnings.filterwarnings("ignore")


def _load_dataset():
    from nlb_tools.nwb_interface import NWBDataset
    return NWBDataset(str(C.DATA_DIR) + "/", C.NWB_PREFIX)


def _ms(td):
    """Timedelta(s) -> integer ms."""
    return np.round(td / np.timedelta64(1, "ms")).astype("int64")


def build(window=C.WINDOW, bin_ms=C.BIN_MS, min_rate=C.MIN_RATE_HZ, verbose=True):
    ds = _load_dataset()
    log = {"window_ms": list(window), "bin_ms": bin_ms, "min_rate_hz": min_rate}
    p = print if verbose else (lambda *a, **k: None)

    ti = ds.trial_info.copy()
    log["n_trials_file"] = int(len(ti))
    ti = ti[ti.split.isin(C.SPLITS_USED)]
    log["n_trials_train_val"] = int(len(ti))
    p(f"Trials in file: {log['n_trials_file']}; in NLB train+val: {len(ti)} "
      f"(results: {ti.result.value_counts().to_dict()})")

    passive = ti.ctr_hold_bump.values.astype(bool)
    align = np.where(passive, ti.bump_time.values, ti.move_onset_time.values)
    direction = np.where(passive, ti.bump_dir.values, ti.target_dir.values).astype(float)

    # ---------- continuous arrays at 1 ms ----------
    t_ms = _ms(ds.data.index.values)
    held_in_ids = ds.data["spikes"].columns.tolist()
    held_out_ids = ds.data["heldout_spikes"].columns.tolist()
    spikes = np.concatenate([ds.data["spikes"].values, ds.data["heldout_spikes"].values], axis=1)
    is_heldout = np.r_[np.zeros(len(held_in_ids), bool), np.ones(len(held_out_ids), bool)]
    unit_ids = np.array(held_in_ids + held_out_ids)
    force = ds.data["force"][C.FORCE_COLS].values
    vel = ds.data["hand_vel"].values
    pos = ds.data["hand_pos"].values

    L = window[1] - window[0]
    nb = L // bin_ms
    keep, reasons = [], {}
    S, F, V, P = [], [], [], []
    for i in range(len(ti)):
        if np.isnat(align[i]) or np.isnan(direction[i]):
            reasons.setdefault("missing alignment/direction", []).append(int(ti.trial_id.iloc[i]))
            continue
        t0 = _ms(align[i]) + window[0]
        j = np.searchsorted(t_ms, t0)
        if j + L > len(t_ms) or t_ms[j] != t0:
            reasons.setdefault("window outside recording", []).append(int(ti.trial_id.iloc[i]))
            continue
        sl = slice(j, j + L)
        s, f, v, x = spikes[sl], force[sl], vel[sl], pos[sl]
        if np.isnan(s).any():
            reasons.setdefault("missing spikes", []).append(int(ti.trial_id.iloc[i])); continue
        if np.isnan(f).any():
            reasons.setdefault("missing force", []).append(int(ti.trial_id.iloc[i])); continue
        if np.isnan(v).any() or np.isnan(x).any():
            reasons.setdefault("missing kinematics", []).append(int(ti.trial_id.iloc[i])); continue
        if C.DROP_GO_CUE_IN_WINDOW and not pd.isna(ti.go_cue_time.iloc[i]):
            gc = _ms(ti.go_cue_time.iloc[i].to_timedelta64()) - _ms(align[i])
            if window[0] <= gc < window[1]:
                reasons.setdefault("go cue inside window", []).append(int(ti.trial_id.iloc[i])); continue
        keep.append(i); S.append(s); F.append(f); V.append(v); P.append(x)

    keep = np.array(keep)
    S, F, V, P = map(np.stack, (S, F, V, P))   # (trials, L, ...) at 1 ms
    log["trials_dropped"] = {k: v for k, v in reasons.items()}
    p(f"Trials dropped: { {k: len(v) for k, v in reasons.items()} or 'none'}")

    # ---------- bin ----------
    counts = S.reshape(len(keep), nb, bin_ms, -1).sum(2)
    force_b = F.reshape(len(keep), nb, bin_ms, -1).mean(2)
    vel_b = V.reshape(len(keep), nb, bin_ms, -1).mean(2)
    pos_b = P.reshape(len(keep), nb, bin_ms, -1).mean(2)

    # ---------- unit exclusion ----------
    rate = counts.sum((0, 1)) / (len(keep) * L / 1000.0)
    ukeep = rate >= min_rate
    log["units_total"] = int(len(unit_ids))
    log["units_dropped"] = [
        {"unit": str(u), "rate_hz": round(float(r), 3), "heldout": bool(h)}
        for u, r, h in zip(unit_ids[~ukeep], rate[~ukeep], is_heldout[~ukeep])]
    p(f"Units: {len(unit_ids)} ({(~is_heldout).sum()} held-in, {is_heldout.sum()} held-out); "
      f"dropped {(~ukeep).sum()} with rate < {min_rate} Hz "
      f"({(~ukeep & ~is_heldout).sum()} held-in, {(~ukeep & is_heldout).sum()} held-out)")

    tk = ti.iloc[keep]
    rel = lambda col: np.where(tk[col].notna(), _ms(tk[col].values - align[keep]), np.nan) \
        if col in tk else None
    out = dict(
        counts=counts[:, :, ukeep].astype(np.int16),
        sqrt_counts=np.sqrt(counts[:, :, ukeep]).astype(np.float32),
        force=force_b.astype(np.float32), hand_vel=vel_b.astype(np.float32),
        hand_pos=pos_b.astype(np.float32),
        force_1ms=F.astype(np.float32), hand_vel_1ms=V.astype(np.float32),
        is_heldout=is_heldout[ukeep], unit_ids=unit_ids[ukeep].astype(str),
        unit_rate_hz=rate[ukeep],
        passive=passive[keep], direction=direction[keep],
        target_dir=tk.target_dir.values.astype(float),
        trial_id=tk.trial_id.values, nlb_split=tk.split.values.astype(str),
        t_bins=(window[0] + bin_ms * (np.arange(nb) + 0.5)),
        t_1ms=np.arange(window[0], window[1]),
        go_cue_rel_ms=rel("go_cue_time").astype(float),
        target_on_rel_ms=rel("target_on_time").astype(float),
        end_rel_ms=rel("end_time").astype(float),
        start_rel_ms=rel("start_time").astype(float),
        bin_ms=bin_ms,
    )
    log["n_trials_kept"] = int(len(keep))
    log["n_passive"] = int(out["passive"].sum())
    log["n_active"] = int((~out["passive"]).sum())
    log["n_units_kept"] = int(ukeep.sum())
    log["n_heldin_kept"] = int((ukeep & ~is_heldout).sum())
    log["n_heldout_kept"] = int((ukeep & is_heldout).sum())
    return out, log


def save(out, log, path=None):
    path = path or C.RESULTS_DIR / "data.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    (path.with_suffix(".json")).write_text(json.dumps(log, indent=2, default=str))
    return path


def load(path=None):
    path = path or C.RESULTS_DIR / "data.npz"
    d = dict(np.load(path, allow_pickle=False))
    for k in ("bin_ms",):
        d[k] = int(d[k])
    return d
