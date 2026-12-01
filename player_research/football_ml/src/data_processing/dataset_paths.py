from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
WORLD_CUP_2022 = DATA_DIR / "world_cup_2022"
WORLD_CUP_2026 = DATA_DIR / "world_cup_2026"

RAW_2022_DIR = WORLD_CUP_2022 / "raw"
RAW_2026_DIR = WORLD_CUP_2026 / "raw"
MASTER_2022_PATH = WORLD_CUP_2022 / "processed" / "players_master_dataset_2022.csv"
MASTER_2026_PATH = WORLD_CUP_2026 / "processed" / "players_master_dataset.csv"
UNMATCHED_2026_PATH = MASTER_2026_PATH.with_name("players_unmatched.csv")
