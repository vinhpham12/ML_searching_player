import pandas as pd

from .dataset_paths import MASTER_2026_PATH


POSITION_TARGET = "position_group"
RATING_TARGET = "overall_rating"
POSITIONS = ("GK", "DF", "MF", "FW")
STAT_FEATURES = [
    "age", "matches", "starts", "minutes", "90s", "goals", "assists",
    "goals_minus_pk", "penalties", "penalties_attempted", "yellow_cards", "red_cards",
    "shots", "shots_on_target", "tackles_won", "interceptions", "goals_p90", "assists_p90",
    "g_plus_a", "g_plus_a_p90", "shots_p90", "shots_on_target_p90", "shot_accuracy_pct",
    "tackles_won_p90", "interceptions_p90",
]


def load_development_data():
    players = pd.read_csv(MASTER_2026_PATH)
    matched = players.loc[players["is_matched"].eq(1)]
    ambiguous = matched.duplicated(["national_team", "fbref_name"], keep=False)
    return matched.loc[~ambiguous]
