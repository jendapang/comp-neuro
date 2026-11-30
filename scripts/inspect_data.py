"""Quick inspection of the Area2_Bump NWB file."""
import sys, time
import numpy as np, pandas as pd
from nlb_tools.nwb_interface import NWBDataset
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 50)
t=time.time()
ds = NWBDataset("data/", "sub-Han_desc-train")
print(f"loaded in {time.time()-t:.1f}s; bin_width={ds.bin_width} ms")
print("data columns (top level):", ds.data.columns.get_level_values(0).unique().tolist())
for k in ds.data.columns.get_level_values(0).unique():
    print(f"  {k}: {ds.data[k].shape[1]} cols ->", ds.data[k].columns.tolist()[:8])
ti = ds.trial_info
print("\ntrial_info columns:", ti.columns.tolist())
print(ti.head(8))
print("\nn trials:", len(ti))
for c in ["split","result","ctr_hold_bump","cond_dir","bump_dir"]:
    if c in ti: print(f"\n{c} counts:\n", ti[c].value_counts(dropna=False).sort_index())
print(pd.crosstab([ti.split, ti.result], ti.ctr_hold_bump))
print(ds.descriptions if hasattr(ds,'descriptions') else '')
