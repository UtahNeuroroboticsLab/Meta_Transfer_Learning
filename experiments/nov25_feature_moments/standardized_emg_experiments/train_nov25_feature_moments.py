"""No-CORAL: CE + four separately weighted per-gesture feature mean/SD losses."""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train_four_group_coral_nov25_v2 import fit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",action="store_true")
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--utah-left-meta",choices=("in","out"),default="in")
    p.add_argument("--weights",type=float,nargs=4,default=[.1,.1,.1,.1],
                   metavar=("MAV","MFL","AR4","HIST"))
    p.add_argument("--out",type=Path,default=Path(__file__).with_name("nov25_feature_moments"))
    a = p.parse_args()
    if not a.train or a.out.exists() or min(a.epochs,a.threads)<1:
        p.error("Use --train, a new output directory and positive epoch/thread counts.")
    if any(not math.isfinite(w) or w<0 for w in a.weights):
        p.error("Weights must be finite and nonnegative.")
    a.amplitude,a.mean_weight,a.cov_weight = "mav",0.,0.
    a.moment_weights = a.weights
    fit(a)


if __name__=="__main__":
    main()
