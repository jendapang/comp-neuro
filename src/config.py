"""Central configuration for the Area2_Bump SLDS project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"            # contains (a symlink to) the NWB file
NWB_PREFIX = "sub-Han_desc-train"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

# Trial window around alignment event (ms) and bin size (ms)
WINDOW = (-200, 400)          # chosen so the go cue (>=304 ms after bump) mostly falls outside
BIN_MS = 20

# Exclusion
DROP_GO_CUE_IN_WINDOW = True       # drop trials whose go cue falls inside the window
MIN_RATE_HZ = 1.0                   # drop units below this mean rate (computed in analysis windows)
SPLITS_USED = ("train", "val")      # NLB splits with released spikes and successful (rewarded) trials

# Behavioural channels
FORCE_COLS = ["x", "y"]             # interface force, N (z and moments ignored)
