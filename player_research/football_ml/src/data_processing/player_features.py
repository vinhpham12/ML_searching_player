import numpy as np


def get_position_group(pos):
    pos = str(pos).upper()
    if 'GK' in pos:
        return 'GK'
    elif 'DF' in pos or 'CB' in pos or 'LB' in pos or 'RB' in pos:
        return 'DF'
    elif 'MF' in pos or 'CM' in pos or 'DM' in pos or 'AM' in pos:
        return 'MF'
    elif 'FW' in pos or 'ST' in pos or 'RW' in pos or 'LW' in pos:
        return 'FW'
    return 'MF'


def calculate_overall_rating(row):
    pos = row["position_group"]
    mins = row["minutes"]
    n90_raw = row["90s"]
    n90_eff = max(n90_raw, 1.0)

    base_score = 65.0
    time_factor = min(1.0, mins / 360.0) * 6.0
    score = base_score + time_factor

    if pos == 'GK':
        if mins > 0:
            score += min(12.0, (row["clean_sheets"] * 3.0))
            score += min(8.0, (row["save_pct"] * 0.08))
            score -= (row["ga90"] * 1.5)
    elif pos == 'DF':
        score += min(10.0, (row["tackles_won"] / n90_eff) * 2.5)
        score += min(10.0, (row["interceptions"] / n90_eff) * 2.5)
        score += min(10.0, (row["g_plus_a"] * 2.5))
    elif pos == 'MF':
        score += min(12.0, (row["assists"] / n90_eff) * 5.0)
        score += min(10.0, (row["goals"] / n90_eff) * 4.0)
        score += min(6.0, (row["tackles_won"] / n90_eff) * 1.5)
        score += min(6.0, (row["interceptions"] / n90_eff) * 1.5)
    elif pos == 'FW':
        score += min(16.0, (row["goals"] / n90_eff) * 5.0)
        score += min(10.0, (row["assists"] / n90_eff) * 4.0)
        score += min(5.0, (row["shot_accuracy_pct"] * 0.05))

    score -= (row["yellow_cards"] * 1.0 + row["red_cards"] * 3.0)
    return float(np.round(np.clip(score, 55.0, 99.0), 1))


def add_player_features(players):
    players = players.copy()
    players["position_group"] = players["position"].apply(get_position_group)

    n90_actual = np.maximum(players["90s"].values, 0.1)

    players["goals_p90"] = np.round(players["goals"] / n90_actual, 2)
    players["assists_p90"] = np.round(players["assists"] / n90_actual, 2)
    players["g_plus_a"] = players["goals"] + players["assists"]
    players["g_plus_a_p90"] = np.round(players["g_plus_a"] / n90_actual, 2)
    players["shots_p90"] = np.round(players["shots"] / n90_actual, 2)
    players["shots_on_target_p90"] = np.round(players["shots_on_target"] / n90_actual, 2)
    players["shot_accuracy_pct"] = np.where(
        players["shots"] > 0,
        np.round((players["shots_on_target"] / players["shots"]) * 100, 1),
        0.0
    )
    players["tackles_won_p90"] = np.round(players["tackles_won"] / n90_actual, 2)
    players["interceptions_p90"] = np.round(players["interceptions"] / n90_actual, 2)

    players["overall_rating"] = players.apply(calculate_overall_rating, axis=1)
    return players
