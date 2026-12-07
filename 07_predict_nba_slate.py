from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import json
import os
import re
import requests
import pandas as pd
import joblib
from scipy.stats import norm
from dotenv import load_dotenv
from nba_api.stats.endpoints import scoreboardv2

load_dotenv()

NBA_TEAM_NAMES = {
    'ATL': 'Hawks', 'BOS': 'Celtics', 'BKN': 'Nets', 'CHA': 'Hornets',
    'CHI': 'Bulls', 'CLE': 'Cavaliers', 'DAL': 'Mavericks', 'DEN': 'Nuggets',
    'DET': 'Pistons', 'GSW': 'Warriors', 'HOU': 'Rockets', 'IND': 'Pacers',
    'LAC': 'Clippers', 'LAL': 'Lakers', 'MEM': 'Grizzlies', 'MIA': 'Heat',
    'MIL': 'Bucks', 'MIN': 'Timberwolves', 'NOP': 'Pelicans', 'NYK': 'Knicks',
    'OKC': 'Thunder', 'ORL': 'Magic', 'PHI': '76ers', 'PHX': 'Suns',
    'POR': 'Trail Blazers', 'SAC': 'Kings', 'SAS': 'Spurs', 'TOR': 'Raptors',
    'UTA': 'Jazz', 'WAS': 'Wizards',
}

TEAM_ID_TO_ABBR = {
    1610612737: 'ATL', 1610612738: 'BOS', 1610612751: 'BKN', 1610612766: 'CHA',
    1610612741: 'CHI', 1610612739: 'CLE', 1610612742: 'DAL', 1610612743: 'DEN',
    1610612765: 'DET', 1610612744: 'GSW', 1610612745: 'HOU', 1610612754: 'IND',
    1610612746: 'LAC', 1610612747: 'LAL', 1610612763: 'MEM', 1610612748: 'MIA',
    1610612749: 'MIL', 1610612750: 'MIN', 1610612740: 'NOP', 1610612752: 'NYK',
    1610612760: 'OKC', 1610612753: 'ORL', 1610612755: 'PHI', 1610612756: 'PHX',
    1610612757: 'POR', 1610612758: 'SAC', 1610612759: 'SAS', 1610612761: 'TOR',
    1610612762: 'UTA', 1610612764: 'WAS'
}

FULL_NAME_TO_ABBR = {
    'Atlanta Hawks': 'ATL', 'Boston Celtics': 'BOS', 'Brooklyn Nets': 'BKN', 'Charlotte Hornets': 'CHA',
    'Chicago Bulls': 'CHI', 'Cleveland Cavaliers': 'CLE', 'Dallas Mavericks': 'DAL', 'Denver Nuggets': 'DEN',
    'Detroit Pistons': 'DET', 'Golden State Warriors': 'GSW', 'Houston Rockets': 'HOU', 'Indiana Pacers': 'IND',
    'Los Angeles Clippers': 'LAC', 'LA Clippers': 'LAC', 'Los Angeles Lakers': 'LAL', 'Memphis Grizzlies': 'MEM',
    'Miami Heat': 'MIA', 'Milwaukee Bucks': 'MIL', 'Minnesota Timberwolves': 'MIN', 'New Orleans Pelicans': 'NOP',
    'New York Knicks': 'NYK', 'Oklahoma City Thunder': 'OKC', 'Orlando Magic': 'ORL', 'Philadelphia 76ers': 'PHI',
    'Phoenix Suns': 'PHX', 'Portland Trail Blazers': 'POR', 'Sacramento Kings': 'SAC', 'San Antonio Spurs': 'SAS',
    'Toronto Raptors': 'TOR', 'Utah Jazz': 'UTA', 'Washington Wizards': 'WAS'
}


def get_full_name(abbr):
    return NBA_TEAM_NAMES.get(abbr, abbr)


def fetch_live_odds_mapping():
    """Pulls live spreads, totals, and moneylines for basketball_nba from The Odds API."""
    api_key = os.getenv("ODDS_API_KEY")
    if not api_key:
        print("⚠️ Warning: ODDS_API_KEY not found in environment. Skipping live sportsbook lines.")
        return {}

    url = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds/"
    params = {
        "apiKey": api_key,
        "regions": "us",
        "markets": "spreads,totals,h2h",
        "oddsFormat": "american",
    }
    try:
        response = requests.get(url, params=params, timeout=12)
        print(f"📡 Odds API Status Code: {response.status_code}")
        if response.status_code != 200:
            print(f"⚠️ Error response: {response.text}")
            return {}

        fetched_at = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        data = response.json()
        odds_map = {}

        for game in data:
            home_full = game.get('home_team')
            away_full = game.get('away_team')
            home_abbr = FULL_NAME_TO_ABBR.get(home_full)
            away_abbr = FULL_NAME_TO_ABBR.get(away_full)

            if not home_abbr or not away_abbr:
                continue

            bookmakers = game.get('bookmakers', [])
            selected_book = None
            for preferred in ['betmgm', 'draftkings', 'fanduel']:
                selected_book = next((bm for bm in bookmakers if bm['key'] == preferred), None)
                if selected_book:
                    break
            if not selected_book and bookmakers:
                selected_book = bookmakers[0]

            if not selected_book:
                continue

            entry = {
                "odds_fetched_at": fetched_at,
                "sportsbook": selected_book['key'],
            }
            for market in selected_book.get('markets', []):
                outcomes = {o['name']: o for o in market.get('outcomes', [])}
                if market['key'] == 'spreads':
                    h_o = outcomes.get(home_full, {})
                    a_o = outcomes.get(away_full, {})
                    entry['home_spread'] = h_o.get('point')
                    entry['home_spread_odds'] = h_o.get('price')
                    entry['away_spread'] = a_o.get('point')
                    entry['away_spread_odds'] = a_o.get('price')
                elif market['key'] == 'totals':
                    over_o = outcomes.get('Over', {})
                    under_o = outcomes.get('Under', {})
                    entry['total_line'] = over_o.get('point')
                    entry['over_odds'] = over_o.get('price')
                    entry['under_odds'] = under_o.get('price')
                elif market['key'] == 'h2h':
                    entry['home_ml'] = outcomes.get(home_full, {}).get('price')
                    entry['away_ml'] = outcomes.get(away_full, {}).get('price')

            odds_map[(away_abbr, home_abbr)] = entry

        print(f"✅ Successfully mapped live odds (spreads/totals/h2h) for {len(odds_map)} NBA games.")
        return odds_map
    except Exception as e:
        print(f"⚠️ Error connecting to Odds API: {e}")
        return {}


def format_gametime_utc(gameday_val, gametime_str):
    if not gametime_str or gametime_str == 'TBD' or pd.isna(gametime_str) or pd.isna(gameday_val):
        return 'TBD'
    try:
        date_str = pd.to_datetime(gameday_val).strftime('%Y-%m-%d')
        raw_str = str(gametime_str).strip()
        et_match = re.search(r'(\d{1,2}:\d{2})\s*(am|pm)', raw_str, re.IGNORECASE)
        if et_match:
            time_part = f"{et_match.group(1)} {et_match.group(2).upper()}"
            et_zone = ZoneInfo("America/New_York")
            local_dt = datetime.strptime(f"{date_str} {time_part}", "%Y-%m-%d %I:%M %p").replace(tzinfo=et_zone)
            return local_dt.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

        time_str = raw_str[:5]
        et_zone = ZoneInfo("America/New_York")
        local_dt = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M").replace(tzinfo=et_zone)
        return local_dt.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    except Exception:
        return str(gametime_str)


def american_odds_to_raw_prob(ml):
    if pd.isna(ml) or ml is None:
        return 0.50
    ml = float(ml)
    return (-ml) / (-ml + 100) if ml < 0 else 100 / (ml + 100)


def get_team_latest_stats(df, team, target_date_str):
    team_games = df[(df['home_team'] == team) | (df['away_team'] == team)].copy()
    if team_games.empty:
        return None

    last_game = team_games.iloc[-1]
    is_home = last_game['home_team'] == team
    prefix = 'home_' if is_home else 'away_'

    last_game_date = pd.to_datetime(last_game['gameday'])
    target_dt = pd.to_datetime(target_date_str)
    rest_days = max(1, min(5, (target_dt - last_game_date).days))
    is_b2b = 1 if rest_days == 1 else 0

    is_3_in_4 = 0
    if len(team_games) >= 2:
        prev2_game = team_games.iloc[-2]
        prev2_date = pd.to_datetime(prev2_game['gameday'])
        days_since_prev2 = (target_dt - prev2_date).days
        is_3_in_4 = 1 if days_since_prev2 <= 3 else 0

    return {
        'roll_pts_scored': last_game.get(f'{prefix}roll_pts_scored', 112.0),
        'roll_pts_allowed': last_game.get(f'{prefix}roll_pts_allowed', 112.0),
        'roll_pace': last_game.get(f'{prefix}roll_pace', 99.5),
        'roll_off_rtg': last_game.get(f'{prefix}roll_off_rtg', 113.0),
        'roll_def_rtg': last_game.get(f'{prefix}roll_def_rtg', 113.0),
        'roll_net_rtg': last_game.get(f'{prefix}roll_net_rtg', 0.0),
        'roll_efg_pct': last_game.get(f'{prefix}roll_efg_pct', 0.54),
        'roll_ts_pct': last_game.get(f'{prefix}roll_ts_pct', 0.58),
        'roll_tov_pct': last_game.get(f'{prefix}roll_tov_pct', 0.13),
        'roll_oreb_pct': last_game.get(f'{prefix}roll_oreb_pct', 0.25),
        'roll_adj_off_rtg': last_game.get(f'{prefix}adj_off_rtg', 0.0),
        'rest_days': rest_days,
        'is_b2b': is_b2b,
        'is_3_in_4': is_3_in_4
    }


def fetch_daily_slate(target_date):
    sb = scoreboardv2.ScoreboardV2(game_date=target_date)
    header_df = sb.game_header.get_data_frame()
    if header_df.empty:
        return pd.DataFrame()

    header_df = header_df.drop_duplicates(subset=['GAME_ID'])

    games = []
    for _, row in header_df.iterrows():
        home_abbr = TEAM_ID_TO_ABBR.get(row['HOME_TEAM_ID'])
        away_abbr = TEAM_ID_TO_ABBR.get(row['VISITOR_TEAM_ID'])
        games.append({
            'game_id': str(row['GAME_ID']),
            'gameday': target_date,
            'gametime': str(row.get('GAME_STATUS_TEXT', 'TBD')).strip(),
            'home_team': home_abbr,
            'away_team': away_abbr
        })
    return pd.DataFrame(games)


if __name__ == '__main__':
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == 'src' else SCRIPT_DIR
    DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
    MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')

    TARGET_SEASON = '2026-27'
    TARGET_DATE = '2026-12-07'

    PREDICTIONS_BASE = os.path.join(PROJECT_ROOT, 'predictions')
    DATE_FOLDER_NAME = f'date_{TARGET_DATE}'
    PREDICTIONS_DIR = os.path.join(PREDICTIONS_BASE, DATE_FOLDER_NAME)
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)

    current_time_utc = datetime.now(timezone.utc)
    mt_time = current_time_utc.astimezone(ZoneInfo("America/Denver"))
    formatted_timestamp = mt_time.strftime('%I:%M %p (Mountain Time), %Y-%m-%d')

    print('=========================================================================================================')
    print(f' NBA PREDICTIVE ENGINE | RUN TIMESTAMP: {formatted_timestamp}')
    print('=========================================================================================================')

    print('Pulling live sportsbook odds for basketball_nba...')
    live_odds = fetch_live_odds_mapping()

    print(f'Pulling NBA Schedule for {TARGET_DATE}...')
    target_games = fetch_daily_slate(TARGET_DATE)

    if target_games.empty:
        print('No NBA games found for the selected date.')
        exit()

    features_df = pd.read_csv(os.path.join(DATA_DIR, 'nba_model_features.csv'))

    margin_model_path = os.path.join(MODEL_DIR, 'nba_xgb_margin_model.joblib')
    total_model_path = os.path.join(MODEL_DIR, 'nba_xgb_total_points_model.joblib')

    if not os.path.exists(margin_model_path) or not os.path.exists(total_model_path):
        print(f"❌ Error: Required NBA model artifacts missing in {MODEL_DIR}.")
        exit()

    loaded_margin_artifact = joblib.load(margin_model_path)
    if isinstance(loaded_margin_artifact, dict):
        margin_model = loaded_margin_artifact['model']
        scale_factor = float(loaded_margin_artifact.get('scale_factor', 1.0))
        STD_DEV = float(loaded_margin_artifact.get('game_margin_std', 13.5))
        prob_calibrator = loaded_margin_artifact.get('prob_calibrator')
    else:
        margin_model = loaded_margin_artifact
        scale_factor = 1.0
        STD_DEV = 13.5
        prob_calibrator = None

    total_points_model = joblib.load(total_model_path)
    cal_label = "Platt Logistic" if prob_calibrator is not None else "Normal CDF"
    print(f"Loaded NBA Margin Model | Scale: {scale_factor:.4f}x | Prob Calibrator: {cal_label}")

    batch_payload = {
        'last_updated': current_time_utc.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'season': TARGET_SEASON,
        'target_date': TARGET_DATE,
        'scale_factor': scale_factor,
        'games_by_date': {},
    }

    processed_games_by_date = {}
    skipped_games = 0

    for _, game in target_games.iterrows():
        home_team_abbr = game['home_team']
        away_team_abbr = game['away_team']
        game_id = game['game_id']

        gameday = pd.to_datetime(game['gameday']).strftime('%Y-%m-%d') if pd.notna(game.get('gameday')) else 'TBD'
        formatted_time = format_gametime_utc(gameday, game.get('gametime', 'TBD'))

        # Exclude games that have already tipped off
        if formatted_time != 'TBD':
            try:
                tipoff_utc = datetime.strptime(formatted_time, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)
                if tipoff_utc <= current_time_utc:
                    skipped_games += 1
                    continue
            except ValueError:
                pass

        mkt = live_odds.get((away_team_abbr, home_team_abbr), {})
        home_ml = mkt.get('home_ml')
        away_ml = mkt.get('away_ml')

        home_raw = american_odds_to_raw_prob(home_ml)
        away_raw = american_odds_to_raw_prob(away_ml)
        vegas_implied_prob = home_raw / (home_raw + away_raw) if (home_raw + away_raw) > 0 else 0.50

        home_stats = get_team_latest_stats(features_df, home_team_abbr, TARGET_DATE)
        away_stats = get_team_latest_stats(features_df, away_team_abbr, TARGET_DATE)

        if not home_stats or not away_stats:
            continue

        rest_diff = home_stats['rest_days'] - away_stats['rest_days']

        margin_matchup_data = pd.DataFrame([{
            'diff_pts_scored': home_stats['roll_pts_scored'] - away_stats['roll_pts_scored'],
            'diff_pts_allowed': away_stats['roll_pts_allowed'] - home_stats['roll_pts_allowed'],
            'diff_off_rtg': home_stats['roll_off_rtg'] - away_stats['roll_off_rtg'],
            'diff_def_rtg': away_stats['roll_def_rtg'] - home_stats['roll_def_rtg'],
            'diff_net_rtg': home_stats['roll_net_rtg'] - away_stats['roll_net_rtg'],
            'diff_efg_pct': home_stats['roll_efg_pct'] - away_stats['roll_efg_pct'],
            'diff_ts_pct': home_stats['roll_ts_pct'] - away_stats['roll_ts_pct'],
            'diff_tov_pct': away_stats['roll_tov_pct'] - home_stats['roll_tov_pct'],
            'diff_oreb_pct': home_stats['roll_oreb_pct'] - away_stats['roll_oreb_pct'],
            'diff_adj_off_rtg': home_stats['roll_adj_off_rtg'] - away_stats['roll_adj_off_rtg'],
            'rest_diff': rest_diff
        }])

        total_matchup_data = pd.DataFrame([{
            'sum_pts_scored': home_stats['roll_pts_scored'] + away_stats['roll_pts_scored'],
            'sum_pts_allowed': home_stats['roll_pts_allowed'] + away_stats['roll_pts_allowed'],
            'sum_pace': home_stats['roll_pace'] + away_stats['roll_pace'],
            'sum_off_rtg': home_stats['roll_off_rtg'] + away_stats['roll_off_rtg'],
            'sum_def_rtg': home_stats['roll_def_rtg'] + away_stats['roll_def_rtg'],
            'sum_efg_pct': home_stats['roll_efg_pct'] + away_stats['roll_efg_pct'],
            'sum_ts_pct': home_stats['roll_ts_pct'] + away_stats['roll_ts_pct'],
            'diff_pts_scored': home_stats['roll_pts_scored'] - away_stats['roll_pts_scored'],
            'diff_pts_allowed': away_stats['roll_pts_allowed'] - home_stats['roll_pts_allowed'],
            'diff_off_rtg': home_stats['roll_off_rtg'] - away_stats['roll_off_rtg'],
            'diff_def_rtg': away_stats['roll_def_rtg'] - home_stats['roll_def_rtg'],
            'diff_net_rtg': home_stats['roll_net_rtg'] - away_stats['roll_net_rtg'],
            'diff_efg_pct': home_stats['roll_efg_pct'] - away_stats['roll_efg_pct'],
            'diff_ts_pct': home_stats['roll_ts_pct'] - away_stats['roll_ts_pct'],
            'diff_tov_pct': away_stats['roll_tov_pct'] - home_stats['roll_tov_pct'],
            'diff_oreb_pct': home_stats['roll_oreb_pct'] - away_stats['roll_oreb_pct'],
            'diff_adj_off_rtg': home_stats['roll_adj_off_rtg'] - away_stats['roll_adj_off_rtg'],
            'rest_diff': rest_diff,
            'home_is_b2b': home_stats['is_b2b'],
            'away_is_b2b': away_stats['is_b2b'],
            'home_is_3_in_4': home_stats['is_3_in_4'],
            'away_is_3_in_4': away_stats['is_3_in_4']
        }])

        # Raw & Variance-Scaled Margins (positive = home favored)
        raw_home_margin = float(margin_model.predict(margin_matchup_data)[0])
        calibrated_home_margin = raw_home_margin * scale_factor

        # Calibrated Win Probability blended with market implied probability (65/35)
        if prob_calibrator is not None:
            stats_home_win_prob = float(prob_calibrator.predict_proba([[calibrated_home_margin]])[0, 1])
        else:
            stats_home_win_prob = float(norm.cdf(calibrated_home_margin / STD_DEV))

        model_home_win_prob = (0.65 * stats_home_win_prob) + (0.35 * vegas_implied_prob)

        edge = model_home_win_prob - vegas_implied_prob
        pick_abbr = home_team_abbr if model_home_win_prob > 0.5 else away_team_abbr

        model_picks_home = model_home_win_prob > 0.5
        vegas_picks_home = vegas_implied_prob >= 0.5
        same_winner = model_picks_home == vegas_picks_home

        model_winner_prob = model_home_win_prob if model_picks_home else (1.0 - model_home_win_prob)
        vegas_winner_prob = vegas_implied_prob if vegas_picks_home else (1.0 - vegas_implied_prob)
        projected_margin = round(abs(calibrated_home_margin), 1)

        if same_winner and (model_winner_prob > 0.68) and (vegas_winner_prob >= 0.50):
            confidence_tier = 'High'
        elif same_winner and (0.58 <= model_winner_prob) and (vegas_winner_prob >= 0.50):
            confidence_tier = 'Moderate'
        else:
            confidence_tier = 'Low'

        projected_total = float(total_points_model.predict(total_matchup_data)[0])
        home_projected_score = round((projected_total + calibrated_home_margin) / 2.0, 1)
        away_projected_score = round((projected_total - calibrated_home_margin) / 2.0, 1)

        # Allow High AND Moderate tiers (where model and Vegas agree on the winner)
        is_aligned_tier = confidence_tier in ('High', 'Moderate')

        # ATS & Over/Under Edges + Qualification Guardrails
        home_spread = mkt.get('home_spread')
        if home_spread is not None:
            vegas_home_margin = -float(home_spread)
            ats_edge = round(calibrated_home_margin - vegas_home_margin, 2)
            spread_pick_side = 'home' if ats_edge > 0 else 'away'
            spread_pick_abbr = home_team_abbr if ats_edge > 0 else away_team_abbr
            abs_ats_edge = abs(ats_edge)
            ats_qualified = (
                is_aligned_tier
                and (0.3 <= abs_ats_edge <= 6.0)
                and (abs(edge) <= 0.15)
            )
        else:
            ats_edge = None
            spread_pick_side = None
            spread_pick_abbr = None
            ats_qualified = False

        total_line = mkt.get('total_line')
        if total_line is not None:
            total_edge = round(projected_total - float(total_line), 2)
            total_pick_side = 'over' if total_edge > 0 else 'under'
            abs_total_edge = abs(total_edge)
            total_qualified = (
                is_aligned_tier
                and (1.5 <= abs_total_edge <= 18.0)
            )
        else:
            total_edge = None
            total_pick_side = None
            total_qualified = False

        home_full = get_full_name(home_team_abbr)
        away_full = get_full_name(away_team_abbr)
        pick_full = get_full_name(pick_abbr)

        game_info = {
            'game_id': game_id,
            'gametime': formatted_time,
            'home_team': {'abbr': home_team_abbr, 'name': home_full, 'moneyline': home_ml},
            'away_team': {'abbr': away_team_abbr, 'name': away_full, 'moneyline': away_ml},
            'market_lines': {
                'sportsbook': mkt.get('sportsbook'),
                'home_spread': home_spread,
                'home_spread_odds': mkt.get('home_spread_odds'),
                'away_spread': mkt.get('away_spread'),
                'away_spread_odds': mkt.get('away_spread_odds'),
                'total_line': total_line,
                'over_odds': mkt.get('over_odds'),
                'under_odds': mkt.get('under_odds'),
                'home_ml': home_ml,
                'away_ml': away_ml,
                'odds_fetched_at': mkt.get('odds_fetched_at'),
            },
            'prediction': {
                'model_home_win_prob': round(model_home_win_prob, 3),
                'vegas_home_implied_prob': round(vegas_implied_prob, 3),
                'edge': round(edge, 3),
                'pick_abbr': str(pick_abbr),
                'pick_name': str(pick_full),
                'raw_home_margin': round(raw_home_margin, 2),
                'calibrated_home_margin': round(calibrated_home_margin, 2),
                'projected_margin': projected_margin,
                'projected_total_points': round(projected_total, 1),
                'home_projected_score': home_projected_score,
                'away_projected_score': away_projected_score,
                'ats_edge': ats_edge,
                'spread_pick_side': spread_pick_side,
                'spread_pick_abbr': spread_pick_abbr,
                'ats_qualified': ats_qualified,
                'total_edge': total_edge,
                'total_pick_side': total_pick_side,
                'total_qualified': total_qualified,
                'confidence_tier': confidence_tier,
            },
        }

        if gameday not in processed_games_by_date:
            processed_games_by_date[gameday] = []
        processed_games_by_date[gameday].append(game_info)

    if skipped_games:
        print(f"Skipped {skipped_games} game(s) that have already started or finished.")

    for gameday, games in sorted(processed_games_by_date.items()):
        print(f'\nDATE: {gameday}')
        batch_payload['games_by_date'][gameday] = games
        for g in games:
            away = g['away_team']['name']
            home = g['home_team']['name']
            p = g['prediction']
            mkt_l = g['market_lines']
            score_str = f"{away} {p['away_projected_score']:.1f} @ {p['home_projected_score']:.1f} {home}"
            if p['ats_edge'] is not None:
                picked_sp = mkt_l['home_spread'] if p['spread_pick_side'] == 'home' else mkt_l['away_spread']
                q_ats = "*" if p['ats_qualified'] else ""
                ats_str = f"{p['spread_pick_abbr']}{q_ats} ({picked_sp:+.1f} / Edge {abs(p['ats_edge']):.1f})"
            else:
                ats_str = "N/A"
            q_tot = "*" if p['total_qualified'] else ""
            print(
                f"  [{g['gametime'][-9:-1] if g['gametime'].endswith('Z') else g['gametime']:<10}] "
                f"{score_str:<34} | Tot{q_tot}: {p['projected_total_points']:<5.1f} (Line {mkt_l['total_line']}) | "
                f"ATS: {ats_str:<27} | Tier: {p['confidence_tier']}"
            )

    print('\n=========================================================================================================')

    output_filename = f'nba_predictions_{TARGET_DATE}.json'
    json_path = os.path.join(PREDICTIONS_DIR, output_filename)
    with open(json_path, 'w') as f:
        json.dump(batch_payload, f, indent=2, default=int)

    print(f'✅ Exported NBA daily JSON slate to {os.path.abspath(json_path)}')