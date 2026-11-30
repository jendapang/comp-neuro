import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from nlb_tools.nwb_interface import NWBDataset
ds = NWBDataset("data/", "sub-Han_desc-train"); ti = ds.trial_info
ti = ti[ti.split.isin(["train","val"])]
print("rewarded train+val:", len(ti))
print(pd.crosstab(ti.ctr_hold_bump, ti.bump_dir.notna(), rownames=["ctr_hold_bump"], colnames=["has bump_dir"]))
ms = lambda a,b: (ti[a]-ti[b]).dt.total_seconds()*1000
pas = ti.ctr_hold_bump
for a,b,m in [("target_on_time","bump_time",pas),("go_cue_time","bump_time",pas),("move_onset_time","bump_time",pas),
              ("move_onset_time","go_cue_time",~pas),("bump_time","move_onset_time",~pas),("end_time","bump_time",pas),("bump_time","start_time",pas),("move_onset_time","start_time",~pas),("end_time","move_onset_time",~pas)]:
    d = ms(a,b)[m]
    print(f"{'pas' if m is pas else 'act'} {a}-{b} (ms): n={d.notna().sum()} min={d.min():.0f} p5={d.quantile(.05):.0f} med={d.median():.0f} p95={d.quantile(.95):.0f} max={d.max():.0f}")
# reach onset after bump in passive trials: detect from hand speed after go cue
print("\npassive per bump_dir:", ti[pas].bump_dir.value_counts().sort_index().to_dict())
print("active per target_dir:", ti[~pas].target_dir.value_counts().sort_index().to_dict())
print("passive target_dir:", ti[pas].target_dir.value_counts().sort_index().to_dict())
print("NaN fraction per field:", {k: float(ds.data[k].isna().any(axis=1).mean()) for k in ["force","hand_vel","hand_pos","spikes"]})
