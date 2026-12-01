import re
import unicodedata

import pandas as pd
from rapidfuzz import process, fuzz

from .dataset_paths import MASTER_2026_PATH, RAW_2026_DIR, UNMATCHED_2026_PATH
from .player_features import add_player_features


TEAM_MAP = {
    'ALG':'DZ', 'ARG':'AR', 'AUT':'AT', 'AUS':'AU', 'BIH':'BA',
    'BEL':'BE', 'BRA':'BR', 'CAN':'CA', 'CIV':'CI', 'COL':'CO',
    'CPV':'CV', 'CUW':'CW', 'CZE':'CZ', 'DEU':'DE', 'ECU':'EC',
    'EGY':'EG', 'ENG':'ENG', 'ESP':'ES', 'FRA':'FR', 'GHA':'GH',
    'HRV':'HR', 'HAI':'HT', 'IRQ':'IQ', 'IRN':'IR', 'JPN':'JP',
    'KOR':'KR', 'MAR':'MA', 'MEX':'MX', 'NLD':'NL', 'NOR':'NO',
    'NZL':'NZ', 'PAN':'PA', 'PRT':'PT', 'PRY':'PY', 'QAT':'QA',
    'SAU':'SA', 'SCO':'SCT', 'SWE':'SE', 'SEN':'SN', 'TUN':'TN',
    'TUR':'TR', 'USA':'US', 'URY':'UY', 'UZB':'UZ', 'ZAF':'ZA',
    'COD':'CD', 'CRO':'HR', 'GER':'DE', 'JOR':'JO', 'NED':'NL',
    'PAR':'PY', 'POR':'PT', 'KSA':'SA', 'RSA':'ZA', 'SUI':'CH',
    'URU':'UY'
}

EXCEPTIONS = {
    ("vinicius jose paixao de oliveira junior", "BR"): "Vinícius Júnior",
    ("gabriel fernando de jesus", "BR"): "Gabriel Jesus",
    ("rodrygo silva de goes", "BR"): "Rodrygo",
    ("raphael dias belloli", "BR"): "Raphinha",
    ("neymar da silva santos junior", "BR"): "Neymar",
    ("ederson santana de moraes", "BR"): "Ederson",
    ("alisson ramses becker", "BR"): "Alisson",
    ("marquinhos marcos aoas correa", "BR"): "Marquinhos",
    ("federico santiago valverde dipetta", "UY"): "Federico Valverde",
    ("darwin gabriel nunez ribeiro", "UY"): "Darwin Núñez",
    ("lautaro javier martinez", "AR"): "Lautaro Martínez",
    ("julian alvarez", "AR"): "Julián Álvarez",
    ("enzo jeremias fernandez", "AR"): "Enzo Fernández",
    ("alexis mac allister", "AR"): "Alexis Mac Allister"
}


def norm(s):
    if pd.isna(s):
        return ""
    s = str(s)
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.lower().strip()

def clean_team_code(val):
    if pd.isna(val):
        return ""
    parts = str(val).strip().split()
    if len(parts) >= 2:
        return parts[0].upper()
    return str(val).strip().upper()

def clean_club_name(val):
    if pd.isna(val) or str(val).strip() == "" or str(val).strip().lower() == "nan":
        return "Free Agent"
    s = str(val).strip()
    s = re.sub(r'^\d+\.[a-z]{2,3}\s+', '', s)
    return s


print("🚀 Đang nạp các file dữ liệu CSV...")
df_raw = pd.read_csv(RAW_2026_DIR / "players_raw.csv")
df_std = pd.read_csv(RAW_2026_DIR / "player_standard_clean.csv")
df_shoot = pd.read_csv(RAW_2026_DIR / "player_shooting_clean.csv")
df_def = pd.read_csv(RAW_2026_DIR / "player_defense_clean.csv")
df_keep = pd.read_csv(RAW_2026_DIR / "player_keeper_clean.csv")

df_std["team_code"] = df_std["national_team"].apply(clean_team_code)
df_shoot["team_code"] = df_shoot["national_team"].apply(clean_team_code)
df_def["team_code"] = df_def["national_team"].apply(clean_team_code)
df_keep["team_code"] = df_keep["national_team"].apply(clean_team_code)

fbref_data = {}

for _, row in df_std.iterrows():
    name_norm = norm(row["player_name"])
    team = row["team_code"]
    key = (name_norm, team)
    fbref_data[key] = {
        "fbref_name": row["player_name"],
        "matches": row.get("matches", 0),
        "starts": row.get("starts", 0),
        "minutes": row.get("minutes", 0),
        "90s": row.get("90s", 0.0),
        "goals": row.get("goals", 0),
        "assists": row.get("assists", 0),
        "goals_assists": row.get("goals_assists", 0),
        "goals_minus_pk": row.get("goals_minus_pk", 0),
        "penalties": row.get("penalties", 0),
        "penalties_attempted": row.get("penalties_attempted", 0),
        "yellow_cards": row.get("yellow_cards", 0),
        "red_cards": row.get("red_cards", 0),
    }

for _, row in df_shoot.iterrows():
    key = (norm(row["player_name"]), row["team_code"])
    if key in fbref_data:
        fbref_data[key]["shots"] = row.get("shots", 0)
        fbref_data[key]["shots_on_target"] = row.get("shots_on_target", 0)

for _, row in df_def.iterrows():
    key = (norm(row["player_name"]), row["team_code"])
    if key in fbref_data:
        fbref_data[key]["tackles_won"] = row.get("tackles_won", 0)
        fbref_data[key]["interceptions"] = row.get("interceptions", 0)

for _, row in df_keep.iterrows():
    key = (norm(row["player_name"]), row["team_code"])
    if key in fbref_data:
        fbref_data[key]["goals_against"] = row.get("goals_against", 0.0)
        fbref_data[key]["ga90"] = row.get("ga90", 0.0)
        fbref_data[key]["shots_on_target_against"] = row.get("shots_on_target_against", 0.0)
        fbref_data[key]["saves"] = row.get("saves", 0.0)
        fbref_data[key]["save_pct"] = row.get("save_pct", 0.0)
        fbref_data[key]["clean_sheets"] = row.get("clean_sheets", 0.0)
        fbref_data[key]["clean_sheet_pct"] = row.get("clean_sheet_pct", 0.0)


print("\n🔄 Đang chạy Matching & Tiền xử lý dữ liệu khuyết...")

matched_records = []
for _, row in df_raw.iterrows():
    raw_name = str(row["player_name"])
    raw_norm = norm(raw_name)
    raw_nat = str(row["national_team"]).strip().upper()
    team_code = TEAM_MAP.get(raw_nat, raw_nat)

    match_key = None

    if (raw_norm, team_code) in fbref_data:
        match_key = (raw_norm, team_code)

    if not match_key:
        parts = raw_norm.split()
        if len(parts) >= 2:
            moved_norm = " ".join([parts[-1]] + parts[:-1])
            if (moved_norm, team_code) in fbref_data:
                match_key = (moved_norm, team_code)

    if not match_key and (raw_norm, team_code) in EXCEPTIONS:
        target_fb_name = EXCEPTIONS[(raw_norm, team_code)]
        target_norm = norm(target_fb_name)
        if (target_norm, team_code) in fbref_data:
            match_key = (target_norm, team_code)

    if not match_key:
        candidates = [k[0] for k in fbref_data.keys() if k[1] == team_code]
        if candidates:
            parts = raw_norm.split()
            queries = [raw_norm]
            if len(parts) >= 2:
                queries.append(" ".join([parts[-1]] + parts[:-1]))

            best_cand = None
            best_score = 0.0
            for q in queries:
                res = process.extractOne(q, candidates, scorer=fuzz.WRatio)
                if res and res[1] > best_score:
                    best_cand = res[0]
                    best_score = res[1]

            if best_cand and best_score >= 75.0:
                match_key = (best_cand, team_code)

    rec = {
        "player_id": row.get("player_id"),
        "player_name": raw_name,
        "national_team": raw_nat,
        "nationality": row.get("nationality", "Unknown"),
        "club": clean_club_name(row.get("club")),
        "position": str(row.get("position", "MF")).upper(),
        "age": pd.to_numeric(row.get("age"), errors='coerce'),
        "height_cm": pd.to_numeric(row.get("height_cm"), errors='coerce'),
        "is_matched": 1 if match_key else 0
    }

    if match_key:
        stats = fbref_data[match_key]
        rec.update(stats)
    else:
        rec.update({
            "fbref_name": "Not in FBref", "matches": 0, "starts": 0, "minutes": 0, "90s": 0.0,
            "goals": 0, "assists": 0, "goals_assists": 0, "goals_minus_pk": 0,
            "penalties": 0, "penalties_attempted": 0, "yellow_cards": 0, "red_cards": 0,
            "shots": 0, "shots_on_target": 0, "tackles_won": 0, "interceptions": 0,
            "goals_against": 0.0, "ga90": 0.0, "shots_on_target_against": 0.0,
            "saves": 0.0, "save_pct": 0.0, "clean_sheets": 0.0, "clean_sheet_pct": 0.0
        })

    matched_records.append(rec)

df_master = pd.DataFrame(matched_records)


print("🧹 Đang thực hiện Tiền xử lý dữ liệu khuyết (Imputation = 0)...")

df_master["age"] = df_master["age"].fillna(df_master["age"].median())
df_master["height_cm"] = df_master["height_cm"].fillna(df_master["height_cm"].median())

num_cols = ["matches", "starts", "minutes", "90s", "goals", "assists", "goals_assists",
            "goals_minus_pk", "penalties", "penalties_attempted", "yellow_cards", "red_cards",
            "shots", "shots_on_target", "tackles_won", "interceptions", "goals_against",
            "ga90", "shots_on_target_against", "saves", "save_pct", "clean_sheets", "clean_sheet_pct"]

for col in num_cols:
    df_master[col] = pd.to_numeric(df_master[col], errors='coerce').fillna(0)

df_master = add_player_features(df_master)

MASTER_2026_PATH.parent.mkdir(parents=True, exist_ok=True)
df_master.to_csv(MASTER_2026_PATH, index=False, encoding='utf-8-sig')

df_unmatched = df_master[df_master["is_matched"] == 0]
df_unmatched.to_csv(UNMATCHED_2026_PATH, index=False, encoding='utf-8-sig')

print(f"\n✅ TIỀN XỬ LÝ HOÀN TẤT & ĐÃ XUẤT THÀNH CÔNG:")
print(f"  📍 Tệp Master Dataset: {MASTER_2026_PATH}")
print(f"  📍 Tệp Cầu thủ chưa khớp (Đã điền 0): {UNMATCHED_2026_PATH}")
print(f"  ✨ Tổng số ô Null còn lại trong Master Dataset: {df_master.isnull().sum().sum()}")
