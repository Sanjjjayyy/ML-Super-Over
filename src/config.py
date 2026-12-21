"""Project configuration: paths, labels, model parameters and seeds."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"            # put train.csv, test.csv, players.csv, venues.csv here
OUT_DIR = ROOT / "outputs"
LOCKBOX_FILE = ROOT / "src" / "lockbox_matches.txt"   # 25% of 2025 matches held out from all tuning

LABELS = ["dot", "single", "double", "four", "six", "wicket", "extra"]
LABEL_TO_ID = {c: i for i, c in enumerate(LABELS)}

FIT_SEASONS = [2022, 2023, 2024]    # validation model is trained on these
VAL_SEASON = 2025                   # and scored on this season (minus the lockbox)

SEEDS = [1, 2, 3]                   # final model = average of these seeds
ITER_MULTIPLIER = 1.1               # final iterations = validated best iteration x 1.1 (more data)

LGB_PARAMS = dict(
    objective="multiclass", num_class=7, learning_rate=0.08, num_leaves=31, min_child_samples=200,
    feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, cat_smooth=30, max_bin=63,
    verbose=-1, num_threads=2, deterministic=True, force_col_wise=True,
)
EARLY_STOPPING = 50
MAX_ROUNDS = 3000

TE_SMOOTHING = 40                   # target-encoding prior strength (in balls)
TE_FOLDS = 5                        # out-of-fold folds, grouped by match
