"""Loading data and building sample weights."""
import numpy as np
import pandas as pd

from .config import DATA_DIR, LABEL_TO_ID, LOCKBOX_FILE


def load(data_dir=DATA_DIR):
    """Return train, test, players, venues. Test rows get a synthetic match_id (each test row is its own match)."""
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    players = pd.read_csv(data_dir / "players.csv").set_index("player_id")
    venues = pd.read_csv(data_dir / "venues.csv").set_index("venue_id")
    train["y"] = train.label.map(LABEL_TO_ID)
    test["match_id"] = "T" + test.id.astype(str)
    return train, test, players, venues


def lockbox_ids():
    return set(LOCKBOX_FILE.read_text().split())


def innings_weights(df):
    """The test set takes a random innings from each match, then a random ball in it.
    Weighting each training ball by 1 / (balls in its match-innings) reproduces that sampling."""
    w = 1.0 / df.groupby(["match_id", "innings"]).id.transform("count")
    return (w * len(df) / w.sum()).values


def class_weights(y):
    """Inverse square root of class frequency, so rare classes (wicket, double, extra) get more weight."""
    freq = np.bincount(y, minlength=7) / len(y)
    return 1.0 / np.sqrt(freq)
