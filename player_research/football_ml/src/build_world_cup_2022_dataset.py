from pathlib import Path

import pandas as pd

from player_features import add_player_features


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "world_cup_2022"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_PATH = DATA_DIR / "players_master_dataset_2022.csv"
PLAYER_KEY = ["player_name", "national_team"]

STANDARD_COLUMNS = {
    "position": "position",
    "club": "club",
    "age": "age",
    "games": "matches",
    "games_starts": "starts",
    "minutes": "minutes",
    "minutes_90s": "90s",
    "goals": "goals",
    "assists": "assists",
    "goals_pens": "goals_minus_pk",
    "pens_made": "penalties",
    "pens_att": "penalties_attempted",
    "cards_yellow": "yellow_cards",
    "cards_red": "red_cards",
}
SHOOTING_COLUMNS = {"shots": "shots", "shots_on_target": "shots_on_target"}
DEFENSE_COLUMNS = {"tackles_won": "tackles_won", "interceptions": "interceptions"}
KEEPER_COLUMNS = {
    "gk_goals_against": "goals_against",
    "gk_goals_against_per90": "ga90",
    "gk_shots_on_target_against": "shots_on_target_against",
    "gk_saves": "saves",
    "gk_save_pct": "save_pct",
    "gk_clean_sheets": "clean_sheets",
    "gk_clean_sheets_pct": "clean_sheet_pct",
}


def read_player_table(filename, columns):
    column_map = {"player": "player_name", "team": "national_team", **columns}
    table = pd.read_csv(RAW_DIR / filename, usecols=list(column_map))
    table = table.rename(columns=column_map)
    if table[PLAYER_KEY].isna().any().any() or table.duplicated(PLAYER_KEY).any():
        raise ValueError(f"{filename}: khóa cầu thủ và đội tuyển bị thiếu hoặc trùng")
    return table


def player_keys(table):
    return pd.MultiIndex.from_frame(table[PLAYER_KEY])


def build_dataset():
    players = read_player_table("player_stats.csv", STANDARD_COLUMNS)
    shooting = read_player_table("player_shooting.csv", SHOOTING_COLUMNS)
    defense = read_player_table("player_defense.csv", DEFENSE_COLUMNS)
    keepers = read_player_table("player_keepers.csv", KEEPER_COLUMNS)

    expected_players = player_keys(players)
    for table, label in ((shooting, "dứt điểm"), (defense, "phòng ngự")):
        if not player_keys(table).sort_values().equals(expected_players.sort_values()):
            raise ValueError(f"Danh sách cầu thủ trong bảng {label} lệch bảng chính")
        players = players.merge(table, on=PLAYER_KEY, validate="one_to_one", how="left")

    goalkeeper_rows = players["position"].eq("GK")
    expected_keepers = player_keys(players.loc[goalkeeper_rows])
    if not player_keys(keepers).sort_values().equals(expected_keepers.sort_values()):
        raise ValueError("Danh sách thủ môn lệch giữa hai bảng")

    undefined_keeper_rates = ["save_pct", "clean_sheet_pct"]
    keepers[undefined_keeper_rates] = keepers[undefined_keeper_rates].fillna(0)
    players = players.merge(keepers, on=PLAYER_KEY, validate="one_to_one", how="left")
    keeper_stats = list(KEEPER_COLUMNS.values())
    players[keeper_stats] = players[keeper_stats].where(players["position"].eq("GK"), 0)

    years = players["age"].astype("string").str.split("-", n=1).str[0]
    players["age"] = pd.to_numeric(years).astype("int64")
    players["club"] = players["club"].fillna("Unknown")
    players["goals_assists"] = players["goals"] + players["assists"]

    if not players["position"].isin(["GK", "DF", "MF", "FW"]).all():
        raise ValueError("Dữ liệu 2022 có vị trí cầu thủ không hợp lệ")
    if players.isna().any().any():
        raise ValueError("Dữ liệu 2022 còn giá trị thiếu sau khi ghép")

    return add_player_features(players)


if __name__ == "__main__":
    dataset = build_dataset()
    dataset.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Đã lưu {len(dataset)} cầu thủ World Cup 2022 vào {OUTPUT_PATH}")
