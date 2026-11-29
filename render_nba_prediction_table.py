from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import json
import math
import os
import re
import requests
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

# --- PATH CONFIGURATION ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = (
    os.path.dirname(SCRIPT_DIR)
    if os.path.basename(SCRIPT_DIR) == 'src'
    else SCRIPT_DIR
)
PREDICTIONS_BASE = os.path.join(PROJECT_ROOT, 'predictions')
ASSETS_DIR = os.path.join(PROJECT_ROOT, 'assets')
LOGOS_DIR = os.path.join(ASSETS_DIR, 'logos')
os.makedirs(LOGOS_DIR, exist_ok=True)

FULL_NBA_NAMES = {
    'ATL': 'Atlanta Hawks', 'BOS': 'Boston Celtics', 'BKN': 'Brooklyn Nets',
    'CHA': 'Charlotte Hornets', 'CHI': 'Chicago Bulls', 'CLE': 'Cleveland Cavaliers',
    'DAL': 'Dallas Mavericks', 'DEN': 'Denver Nuggets', 'DET': 'Detroit Pistons',
    'GSW': 'Golden State Warriors', 'HOU': 'Houston Rockets', 'IND': 'Indiana Pacers',
    'LAC': 'Los Angeles Clippers', 'LAL': 'Los Angeles Lakers', 'MEM': 'Memphis Grizzlies',
    'MIA': 'Miami Heat', 'MIL': 'Milwaukee Bucks', 'MIN': 'Minnesota Timberwolves',
    'NOP': 'New Orleans Pelicans', 'NYK': 'New York Knicks', 'OKC': 'Oklahoma City Thunder',
    'ORL': 'Orlando Magic', 'PHI': 'Philadelphia 76ers', 'PHX': 'Phoenix Suns',
    'POR': 'Portland Trail Blazers', 'SAC': 'Sacramento Kings', 'SAS': 'Spurs',
    'TOR': 'Toronto Raptors', 'UTA': 'Utah Jazz', 'WAS': 'Washington Wizards',
}

NBA_NICKNAMES = {
    'ATL': 'Hawks', 'BOS': 'Celtics', 'BKN': 'Nets', 'CHA': 'Hornets',
    'CHI': 'Bulls', 'CLE': 'Cavaliers', 'DAL': 'Mavericks', 'DEN': 'Nuggets',
    'DET': 'Pistons', 'GSW': 'Warriors', 'HOU': 'Rockets', 'IND': 'Pacers',
    'LAC': 'Clippers', 'LAL': 'Lakers', 'MEM': 'Grizzlies', 'MIA': 'Heat',
    'MIL': 'Bucks', 'MIN': 'Timberwolves', 'NOP': 'Pelicans', 'NYK': 'Knicks',
    'OKC': 'Thunder', 'ORL': 'Magic', 'PHI': '76ers', 'PHX': 'Suns',
    'POR': 'Trail Blazers', 'SAC': 'Kings', 'SAS': 'Spurs', 'TOR': 'Raptors',
    'UTA': 'Jazz', 'WAS': 'Wizards',
}

# --- MODERN EDITORIAL BENTO LIGHT PALETTE ---
THEME = {
    'canvas_bg': '#F4F5F7',        # Clean Studio Alabaster
    'card_bg': '#FFFFFF',          # Pure White Bento Surface
    'card_border': '#E2E8F0',      # Crisp Hairline Border
    'header_bg': '#0F172A',        # Deep Obsidian Table Header
    'header_text': '#F8FAFC',      # Crisp Off-White Header Text
    'indigo': '#4F46E5',           # Electric Indigo (Model / Probability Accent)
    'indigo_soft': '#EEF2FF',      # Soft Indigo Pill Background
    'mint': '#059669',             # Modern Emerald Mint (Winner / Edge Pick)
    'mint_bg': '#ECFDF5',          # Subtle Mint Tile Fill
    'mint_border': '#10B981',      # Crisp Mint Outline
    'mint_text': '#065F46',        # High-Contrast Forest Ink
    'edge_bg': '#059669',          # Solid Emerald Edge Tag (Qualified Play)
    'edge_text': '#FFFFFF',        # White Edge Tag Text
    'muted_edge_bg': '#E2E8F0',    # Neutral Slate Edge Tag (Unqualified Lean)
    'muted_edge_text': '#475569',  # Slate Ink for Unqualified Edge Tag
    'text_primary': '#0F172A',     # Deep Charcoal Ink
    'text_secondary': '#475569',   # Slate Body Text
    'text_muted': '#64748B',       # Muted Metadata Gray
    'tile_bg': '#F8FAFC',          # Neutral Market Tile
    'tile_border': '#E2E8F0',      # Neutral Tile Outline
    'bar_track': '#E2E8F0',        # Unselected Split Bar Track
    'row_divider': '#F1F5F9',      # Ultra-Clean Row Divider
}


def get_team_nickname(abbr: str, fallback: str = None) -> str:
    return NBA_NICKNAMES.get(abbr.upper(), fallback or abbr)


def split_city_nickname(abbr: str, fallback_full: str = None):
    full = FULL_NBA_NAMES.get(abbr.upper(), fallback_full or abbr)
    nick = NBA_NICKNAMES.get(abbr.upper())
    if nick and full.endswith(nick):
        city = full[: -len(nick)].strip()
        return city, nick
    parts = full.rsplit(' ', 1)
    return (parts[0], parts[1]) if len(parts) == 2 else ('', full)


# --- DYNAMIC TARGET CONFIGURATION ---
target_date = '2026-11-29'
predictor_path = os.path.join(SCRIPT_DIR, '07_predict_nba_slate.py')

if os.path.exists(predictor_path):
    with open(predictor_path, 'r') as f:
        content = f.read()
        match = re.search(r"TARGET_DATE\s*=\s*['\"]([^'\"]+)['\"]", content)
        if match:
            target_date = match.group(1)
            print(f"✅ Automatically synced target date to {target_date} from 07_predict_nba_slate.py")

DATE_FOLDER_NAME = f'date_{target_date}'
PREDICTIONS_DIR = os.path.join(PREDICTIONS_BASE, DATE_FOLDER_NAME)
os.makedirs(PREDICTIONS_DIR, exist_ok=True)

JSON_FILENAME = f'nba_predictions_{target_date}.json'
json_path = os.path.join(PREDICTIONS_DIR, JSON_FILENAME)

if not os.path.exists(json_path):
    print(f'❌ Error: Could not find prediction file at {json_path}')
    exit()


def get_team_logo(team_abbr: str, max_px: int = 72, zoom: float = 0.50) -> OffsetImage:
    """Fetches, caches, crops transparent whitespace, and normalizes NBA logos."""
    espn_map = {'NOP': 'no', 'UTA': 'utah'}
    code = espn_map.get(team_abbr.upper(), team_abbr.lower())
    cache_path = os.path.join(LOGOS_DIR, f'nba_{code}.png')

    if not os.path.exists(cache_path):
        try:
            url = f'https://a.espncdn.com/i/teamlogos/nba/500/{code}.png'
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            with open(cache_path, 'wb') as f:
                f.write(resp.content)
        except Exception:
            placeholder = Image.new('RGBA', (100, 100), (226, 232, 240, 255))
            placeholder.save(cache_path)

    img = Image.open(cache_path).convert('RGBA')
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
    img.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
    return OffsetImage(img, zoom=zoom)


def format_mt_tipoff(gameday_str: str, raw_time_str: str, local_tz: ZoneInfo, compact: bool = False) -> str:
    clean_date = str(gameday_str).split('T')[0].split(' ')[0]
    et_tz = ZoneInfo('America/New_York')

    if not raw_time_str or raw_time_str == 'TBD':
        try:
            dt_date = datetime.strptime(clean_date, '%Y-%m-%d')
            return f"{dt_date.strftime('%b %d')} • TBD" if compact else f"{dt_date.strftime('%a %b %d').upper()} • TBD"
        except ValueError:
            return f"{clean_date} • TBD"

    raw_str = str(raw_time_str).strip()

    iso_match = re.match(r'(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?', raw_str)
    if iso_match:
        yr, mo, dy, hr, mi, sc = iso_match.groups()
        sc = sc if sc else '00'
        try:
            dt_utc = datetime(int(yr), int(mo), int(dy), int(hr), int(mi), int(sc), tzinfo=timezone.utc)
            dt_local = dt_utc.astimezone(local_tz)
            if compact:
                return f"{dt_local.strftime('%b %d')} • {dt_local.strftime('%I:%M %p').lstrip('0')}"
            return f"{dt_local.strftime('%a %b %d').upper()} • {dt_local.strftime('%I:%M %p').lstrip('0')} MT"
        except Exception:
            pass

    et_match = re.search(r'(\d{1,2}:\d{2})\s*(am|pm)', raw_str, re.IGNORECASE)
    if et_match:
        time_part = f"{et_match.group(1)} {et_match.group(2).upper()}"
        try:
            dt_et = datetime.strptime(f"{clean_date} {time_part}", "%Y-%m-%d %I:%M %p").replace(tzinfo=et_tz)
            dt_local = dt_et.astimezone(local_tz)
            if compact:
                return f"{dt_local.strftime('%b %d')} • {dt_local.strftime('%I:%M %p').lstrip('0')}"
            return f"{dt_local.strftime('%a %b %d').upper()} • {dt_local.strftime('%I:%M %p').lstrip('0')} MT"
        except ValueError:
            pass

    return f"{clean_date} • {raw_str}"


def normalize_tier_key(raw_tier: str) -> str:
    val = str(raw_tier).strip().lower()
    if val == 'high':
        return 'HIGH'
    if val in ('moderate', 'medium'):
        return 'MEDIUM'
    return 'LOW'


def render_simple_table(all_games: list, slate_date: str, scale_factor: float, local_tz: ZoneInfo, output_path: str):
    """Renders a modern Bento-style 9-column NBA summary table grouped by confidence tier."""
    tier_order = ['HIGH', 'MEDIUM', 'LOW']
    tier_meta = {
        'HIGH': {
            'title': 'HIGH CONFIDENCE',
            'bg': '#FFFBEB',         # Soft Warm Amber Tint
            'pill_bg': '#FEF3C7',
            'accent': '#B45309',     # Rich Amber Gold Ink
            'border': '#FDE68A',
            'row_even': '#FFFFFF',
            'row_odd': '#FFFDF7',
        },
        'MEDIUM': {
            'title': 'MEDIUM CONFIDENCE',
            'bg': '#EEF2FF',         # Crisp Soft Indigo Tint
            'pill_bg': '#E0E7FF',
            'accent': '#4338CA',     # Deep Electric Indigo Ink
            'border': '#C7D2FE',
            'row_even': '#FFFFFF',
            'row_odd': '#F9FAFF',
        },
        'LOW': {
            'title': 'LOW CONFIDENCE / TOSS-UP',
            'bg': '#F8FAFC',         # Clean Neutral Slate Tint
            'pill_bg': '#E2E8F0',
            'accent': '#475569',     # Cool Slate Ink
            'border': '#E2E8F0',
            'row_even': '#FFFFFF',
            'row_odd': '#FAFAFB',
        },
    }

    grouped = {'HIGH': [], 'MEDIUM': [], 'LOW': []}
    for item in all_games:
        _, _, g = item
        t_key = normalize_tier_key(g.get('prediction', {}).get('confidence_tier', 'Low'))
        grouped[t_key].append(item)

    slots = [('column_header', None)]
    for t_key in tier_order:
        if grouped[t_key]:
            slots.append(('tier_banner', t_key))
            for game_item in grouped[t_key]:
                slots.append(('game_row', (t_key, game_item)))

    slot_weights = [
        0.90 if s_type == 'column_header' else (0.76 if s_type == 'tier_banner' else 1.04)
        for s_type, _ in slots
    ]
    total_weight = sum(slot_weights)

    header_height_in = 1.42
    footer_height_in = 0.25
    unit_row_in = 0.60
    fig_width = 15.2
    fig_height = max(4.0, header_height_in + footer_height_in + total_weight * unit_row_in)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=220)
    fig.patch.set_facecolor(THEME['canvas_bg'])
    ax.set_facecolor(THEME['canvas_bg'])
    ax.axis('off')

    # Modern Editorial Title & Metadata Subtitle
    fig.suptitle(
        f"NBA PREDICTIVE ENGINE  •  {slate_date} SLATE SUMMARY",
        fontsize=16.5, fontweight='bold', color=THEME['text_primary'], y=1.0 - (0.34 / fig_height),
    )
    fig.text(
        0.50, 1.0 - (0.68 / fig_height),
        f"Calibrated Score Projections ({scale_factor:.2f}x)  •  Grouped by Confidence Tier  •  Mountain Time (MT)",
        ha='center', va='center', fontsize=9.8, color=THEME['text_secondary'],
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.subplots_adjust(left=0.014, right=0.986, top=1.0 - (0.98 / fig_height), bottom=0.02)

    headers = [
        'Match up',
        'Date & Time',
        'Model Blend',
        'Vegas',
        'Winner Pick',
        'Margin',
        'Home Score',
        'Away Score',
        'Total',
    ]
    col_widths = [0.220, 0.130, 0.095, 0.085, 0.130, 0.075, 0.090, 0.090, 0.085]
    col_starts = []
    acc = 0.0
    for w in col_widths:
        col_starts.append(acc)
        acc += w

    # Outer Bento Card Frame
    outer_box = patches.FancyBboxPatch(
        (0.0, 0.0), 1.0, 1.0,
        boxstyle='round,pad=0.0,rounding_size=0.014',
        facecolor=THEME['card_bg'],
        edgecolor=THEME['card_border'],
        linewidth=1.3,
        zorder=1,
    )
    ax.add_patch(outer_box)

    cursor_y = 1.0
    tier_row_counter = 0

    for idx, ((s_type, payload), weight) in enumerate(zip(slots, slot_weights)):
        slot_h = weight / total_weight
        row_y = cursor_y - slot_h
        row_mid_y = row_y + slot_h / 2
        cursor_y = row_y

        if s_type == 'column_header':
            hdr_bg = patches.Rectangle((0.0, row_y), 1.0, slot_h, facecolor=THEME['header_bg'], edgecolor='none', zorder=2)
            ax.add_patch(hdr_bg)
            ax.plot([0, 1], [row_y, row_y], color=THEME['indigo'], linewidth=2.0, zorder=4)

            for cx, cw, label in zip(col_starts, col_widths, headers):
                ax.text(
                    cx + cw / 2, row_mid_y, label.upper(),
                    ha='center', va='center',
                    fontsize=8.5, fontweight='bold', color=THEME['header_text'], zorder=4,
                )

        elif s_type == 'tier_banner':
            tier_row_counter = 0
            meta = tier_meta[payload]
            count = len(grouped[payload])
            game_word = 'GAME' if count == 1 else 'GAMES'

            banner_bg = patches.Rectangle((0.0, row_y), 1.0, slot_h, facecolor=meta['bg'], edgecolor='none', zorder=2)
            ax.add_patch(banner_bg)
            ax.plot([0, 1], [row_y + slot_h, row_y + slot_h], color=meta['border'], linewidth=0.9, zorder=3)
            ax.plot([0, 1], [row_y, row_y], color=meta['border'], linewidth=0.9, zorder=3)

            # Modern Pill Badge for Tier Name
            ax.text(
                0.014, row_mid_y, f"●  {meta['title']}",
                ha='left', va='center',
                fontsize=8.3, fontweight='bold', color=meta['accent'],
                bbox=dict(boxstyle='round,pad=0.25', facecolor=meta['pill_bg'], edgecolor='none'),
                zorder=4,
            )
            ax.text(
                0.984, row_mid_y, f"{count} {game_word}",
                ha='right', va='center',
                fontsize=8.1, fontweight='bold', color=meta['accent'], zorder=4,
            )

        elif s_type == 'game_row':
            tier_key, (gameday, _, g) = payload
            meta = tier_meta[tier_key]

            row_bg_color = meta['row_odd'] if (tier_row_counter % 2 == 1) else meta['row_even']
            row_patch = patches.Rectangle((0.0, row_y), 1.0, slot_h, facecolor=row_bg_color, edgecolor='none', zorder=2)
            ax.add_patch(row_patch)
            tier_row_counter += 1

            next_is_game = (idx + 1 < len(slots)) and (slots[idx + 1][0] == 'game_row')
            if next_is_game:
                ax.plot([0.010, 0.990], [row_y, row_y], color=THEME['row_divider'], linewidth=0.9, zorder=3)

            away_abbr = g['away_team']['abbr']
            home_abbr = g['home_team']['abbr']
            away_nick = get_team_nickname(away_abbr, g['away_team'].get('name'))
            home_nick = get_team_nickname(home_abbr, g['home_team'].get('name'))

            p = g['prediction']
            home_prob = float(p.get('model_home_win_prob', 0.5))
            vegas_home_prob = float(p.get('vegas_home_implied_prob', 0.5))
            pick_abbr = p.get('pick_abbr', home_abbr if home_prob >= 0.5 else away_abbr)
            pick_nick = get_team_nickname(pick_abbr, p.get('pick_name'))

            pick_is_home = (pick_abbr == home_abbr)
            blend_pick_pct = (home_prob if pick_is_home else (1.0 - home_prob)) * 100.0
            vegas_pick_pct = (vegas_home_prob if pick_is_home else (1.0 - vegas_home_prob)) * 100.0

            projected_margin = float(p.get('projected_margin', abs(p.get('calibrated_home_margin', 0.0))))
            total_pts = float(p.get('projected_total_points', 0.0))

            signed_margin = float(p.get('calibrated_home_margin', projected_margin if pick_is_home else -projected_margin))
            home_score = float(p.get('home_projected_score', (total_pts + signed_margin) / 2.0))
            away_score = float(p.get('away_projected_score', (total_pts - signed_margin) / 2.0))

            compact_dt = format_mt_tipoff(gameday, g.get('gametime', 'TBD'), local_tz, compact=True)

            # 1. Match up
            c0_left = col_starts[0]
            c0_w = col_widths[0]
            ax.add_artist(AnnotationBbox(get_team_logo(away_abbr, max_px=40, zoom=0.45), (c0_left + 0.020, row_mid_y), frameon=False, zorder=4))
            ax.text(
                c0_left + c0_w / 2, row_mid_y, f"{away_nick}  @  {home_nick}",
                ha='center', va='center', fontsize=9.0, fontweight='bold', color=THEME['text_primary'], zorder=4,
            )
            ax.add_artist(AnnotationBbox(get_team_logo(home_abbr, max_px=40, zoom=0.45), (c0_left + c0_w - 0.020, row_mid_y), frameon=False, zorder=4))

            # 2. Date & Time
            ax.text(col_starts[1] + col_widths[1] / 2, row_mid_y, compact_dt,
                    ha='center', va='center', fontsize=8.9, color=THEME['text_secondary'], zorder=4)

            # 3. Model Blend (Electric Indigo)
            ax.text(col_starts[2] + col_widths[2] / 2, row_mid_y, f"{blend_pick_pct:.1f}%",
                    ha='center', va='center', fontsize=9.4, fontweight='bold', color=THEME['indigo'], zorder=4)

            # 4. Vegas
            ax.text(col_starts[3] + col_widths[3] / 2, row_mid_y, f"{vegas_pick_pct:.1f}%",
                    ha='center', va='center', fontsize=9.1, color=THEME['text_muted'], zorder=4)

            # 5. Winner Pick (Modern Mint Pill)
            ax.text(
                col_starts[4] + col_widths[4] / 2, row_mid_y, pick_nick,
                ha='center', va='center', fontsize=9.0, fontweight='bold', color=THEME['mint_text'],
                bbox=dict(boxstyle='round,pad=0.25', facecolor=THEME['mint_bg'], edgecolor=THEME['mint_border'], linewidth=1.0),
                zorder=4,
            )

            # 6. Margin
            ax.text(col_starts[5] + col_widths[5] / 2, row_mid_y, f"+{projected_margin:.1f}",
                    ha='center', va='center', fontsize=9.4, fontweight='bold', color=THEME['mint'], zorder=4)

            # 7. Home Score
            home_color = THEME['text_primary'] if home_score >= away_score else THEME['text_muted']
            ax.text(col_starts[6] + col_widths[6] / 2, row_mid_y, f"{home_score:.1f}",
                    ha='center', va='center', fontsize=9.4, fontweight='bold' if home_score >= away_score else 'normal',
                    color=home_color, zorder=4)

            # 8. Away Score
            away_color = THEME['text_primary'] if away_score > home_score else THEME['text_muted']
            ax.text(col_starts[7] + col_widths[7] / 2, row_mid_y, f"{away_score:.1f}",
                    ha='center', va='center', fontsize=9.4, fontweight='bold' if away_score > home_score else 'normal',
                    color=away_color, zorder=4)

            # 9. Total
            ax.text(col_starts[8] + col_widths[8] / 2, row_mid_y, f"{total_pts:.1f}",
                    ha='center', va='center', fontsize=9.4, fontweight='bold', color=THEME['text_primary'], zorder=4)

    plt.savefig(output_path, dpi=220, facecolor=THEME['canvas_bg'])
    plt.close(fig)


def format_odds_label(odds_val, has_live_odds: bool):
    """Returns formatted American odds only when real non-110 sportsbook pricing exists."""
    if odds_val is None or not has_live_odds:
        return None
    try:
        numeric_odds = int(round(float(odds_val)))
        if numeric_odds == -110:
            return None
        return f"{numeric_odds:+d}"
    except (ValueError, TypeError):
        return None


def draw_market_cell(ax, x, y, w, h, main_text, odds_text, is_pick=False, is_lean=False, edge_tag=None):
    """
    Draws a modern Bento market tile:
    - is_pick=True  -> Emerald Mint highlight box + solid emerald edge badge (Qualified Play)
    - is_lean=True  -> Neutral slate tile + muted slate edge badge (Unqualified Model Lean)
    - Otherwise     -> Clean neutral slate tile
    """
    bg_color = THEME['mint_bg'] if is_pick else THEME['tile_bg']
    edge_color = THEME['mint_border'] if is_pick else THEME['tile_border']
    lw = 1.6 if is_pick else 0.9

    tile = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0.0,rounding_size=0.020',
        facecolor=bg_color,
        edgecolor=edge_color,
        linewidth=lw,
        transform=ax.transAxes,
        zorder=2,
    )
    ax.add_patch(tile)

    main_color = THEME['mint_text'] if is_pick else THEME['text_primary']
    main_y = y + h * (0.50 if odds_text is None else 0.64)
    ax.text(
        x + w / 2, main_y, main_text,
        ha='center', va='center',
        fontsize=11.8, fontweight='bold', color=main_color,
        transform=ax.transAxes, zorder=3,
    )

    if odds_text is not None:
        sub_color = THEME['mint'] if is_pick else THEME['text_muted']
        ax.text(
            x + w / 2, y + h * 0.25, odds_text,
            ha='center', va='center',
            fontsize=8.8, fontweight='normal', color=sub_color,
            transform=ax.transAxes, zorder=3,
        )

    if (is_pick or is_lean) and edge_tag:
        tag_bg = THEME['edge_bg'] if is_pick else THEME['muted_edge_bg']
        tag_fg = THEME['edge_text'] if is_pick else THEME['muted_edge_text']
        ax.text(
            x + w - 0.012, y + h - 0.014, edge_tag,
            ha='right', va='top',
            fontsize=6.8, fontweight='bold', color=tag_fg,
            bbox=dict(boxstyle='round,pad=0.16', facecolor=tag_bg, edgecolor='none'),
            transform=ax.transAxes, zorder=4,
        )


def draw_custom_matchup_card(ax, game_obj: dict, tipoff_label: str):
    ax.set_facecolor(THEME['canvas_bg'])
    ax.axis('off')

    # Modern White Bento Card
    card_bg = patches.FancyBboxPatch(
        (0.015, 0.02), 0.97, 0.96,
        boxstyle='round,pad=0.0,rounding_size=0.032',
        facecolor=THEME['card_bg'],
        edgecolor=THEME['card_border'],
        linewidth=1.2,
        transform=ax.transAxes,
        zorder=1,
    )
    ax.add_patch(card_bg)

    # Clean Top Header Divider
    ax.plot([0.045, 0.955], [0.892, 0.892], color='#F1F5F9', linewidth=1.0, transform=ax.transAxes, zorder=2)

    away_abbr = game_obj['away_team']['abbr']
    home_abbr = game_obj['home_team']['abbr']
    away_city, away_nick = split_city_nickname(away_abbr, game_obj['away_team'].get('name'))
    home_city, home_nick = split_city_nickname(home_abbr, game_obj['home_team'].get('name'))

    p = game_obj['prediction']
    mkt = game_obj.get('market_lines') or game_obj.get('betmgm_lines', {})

    home_prob = float(p.get('model_home_win_prob', 0.5))
    away_prob = 1.0 - home_prob
    projected_margin = float(p.get('projected_margin', 0.0))
    total_pts = float(p.get('projected_total_points', 0.0))
    pick_is_home = (p.get('pick_abbr', home_abbr) == home_abbr)
    signed_margin = float(p.get('calibrated_home_margin', projected_margin if pick_is_home else -projected_margin))

    away_score = float(p.get('away_projected_score', (total_pts - signed_margin) / 2.0))
    home_score = float(p.get('home_projected_score', (total_pts + signed_margin) / 2.0))

    # --- TOP BAR: Tipoff & Confidence Pill ---
    ax.text(0.045, 0.930, tipoff_label, ha='left', va='center',
            fontsize=8.2, fontweight='bold', color=THEME['text_secondary'], transform=ax.transAxes, zorder=3)

    tier = p.get('confidence_tier', 'Low')
    tier_palette = {
        'High': ('#FEF3C7', '#B45309'),
        'Moderate': ('#E0E7FF', '#4338CA'),
        'Low': ('#F1F5F9', '#475569'),
    }
    t_bg, t_fg = tier_palette.get(tier, ('#F1F5F9', '#475569'))
    tier_text = 'MEDIUM' if tier.lower() in ('moderate', 'medium') else tier.upper()
    ax.text(
        0.955, 0.930, f"● {tier_text} CONFIDENCE",
        ha='right', va='center', fontsize=7.5, fontweight='bold', color=t_fg,
        bbox=dict(boxstyle='round,pad=0.25', facecolor=t_bg, edgecolor='none'),
        transform=ax.transAxes, zorder=3,
    )

    # --- SCOREBOARD HERO HEADER ---
    ax.text(0.50, 0.856, 'PROJECTED SCORE', ha='center', va='center',
            fontsize=7.5, fontweight='bold', color=THEME['indigo'], transform=ax.transAxes, zorder=3)

    ax.add_artist(AnnotationBbox(get_team_logo(away_abbr, max_px=74), (0.11, 0.742), frameon=False, xycoords='axes fraction', zorder=4))
    ax.text(0.195, 0.792, away_city.upper(), ha='left', va='center',
            fontsize=7.3, fontweight='bold', color=THEME['text_muted'], transform=ax.transAxes, zorder=3)
    ax.text(0.195, 0.739, away_nick, ha='left', va='center',
            fontsize=12.0, fontweight='bold', color=THEME['text_primary'], transform=ax.transAxes, zorder=3)
    away_score_color = THEME['mint'] if away_score > home_score else THEME['text_secondary']
    ax.text(0.195, 0.675, f"{away_score:.1f}", ha='left', va='center',
            fontsize=14.8, fontweight='bold', color=away_score_color, transform=ax.transAxes, zorder=3)

    ax.text(0.50, 0.732, '@', ha='center', va='center',
            fontsize=11.5, fontweight='bold', color='#CBD5E1', transform=ax.transAxes, zorder=3)

    ax.add_artist(AnnotationBbox(get_team_logo(home_abbr, max_px=74), (0.89, 0.742), frameon=False, xycoords='axes fraction', zorder=4))
    ax.text(0.805, 0.792, home_city.upper(), ha='right', va='center',
            fontsize=7.3, fontweight='bold', color=THEME['text_muted'], transform=ax.transAxes, zorder=3)
    ax.text(0.805, 0.739, home_nick, ha='right', va='center',
            fontsize=12.0, fontweight='bold', color=THEME['text_primary'], transform=ax.transAxes, zorder=3)
    home_score_color = THEME['mint'] if home_score >= away_score else THEME['text_secondary']
    ax.text(0.805, 0.675, f"{home_score:.1f}", ha='right', va='center',
            fontsize=14.8, fontweight='bold', color=home_score_color, transform=ax.transAxes, zorder=3)

    # --- WIN PROBABILITY SPLIT BAR (Electric Indigo vs Soft Slate Track) ---
    bar_x, bar_y, bar_w, bar_h = 0.045, 0.578, 0.91, 0.024
    away_w = max(0.08, min(0.92, away_prob)) * bar_w
    home_w = bar_w - away_w

    away_bar_color = THEME['indigo'] if away_prob > home_prob else THEME['bar_track']
    home_bar_color = THEME['indigo'] if home_prob >= away_prob else THEME['bar_track']

    ax.add_patch(patches.Rectangle((bar_x, bar_y), away_w, bar_h, facecolor=away_bar_color, edgecolor='none', transform=ax.transAxes, zorder=3))
    ax.add_patch(patches.Rectangle((bar_x + away_w, bar_y), home_w, bar_h, facecolor=home_bar_color, edgecolor='none', transform=ax.transAxes, zorder=3))

    ax.text(bar_x, bar_y + 0.040, f"{away_abbr} {away_prob*100:.1f}%", ha='left', va='center',
            fontsize=7.6, fontweight='bold', color=THEME['text_secondary'], transform=ax.transAxes, zorder=3)
    ax.text(0.50, bar_y + 0.040, "WIN PROBABILITY", ha='center', va='center',
            fontsize=7.0, fontweight='bold', color=THEME['text_muted'], transform=ax.transAxes, zorder=3)
    ax.text(bar_x + bar_w, bar_y + 0.040, f"{home_prob*100:.1f}% {home_abbr}", ha='right', va='center',
            fontsize=7.6, fontweight='bold', color=THEME['text_secondary'], transform=ax.transAxes, zorder=3)

    # --- 2-COLUMN MARKET MATRIX HEADERS (SPREAD & TOTAL ONLY) ---
    col_x = [0.130, 0.550]
    col_w = 0.405
    for cx, title in zip(col_x, ['SPREAD', 'TOTAL']):
        ax.text(cx + col_w / 2, 0.525, title, ha='center', va='center',
                fontsize=8.3, fontweight='bold', color=THEME['text_muted'], transform=ax.transAxes, zorder=3)

    ax.add_artist(AnnotationBbox(get_team_logo(away_abbr, max_px=56), (0.078, 0.39), frameon=False, xycoords='axes fraction', zorder=4))
    ax.add_artist(AnnotationBbox(get_team_logo(home_abbr, max_px=56), (0.078, 0.165), frameon=False, xycoords='axes fraction', zorder=4))

    row_h = 0.185
    away_y, home_y = 0.298, 0.072

    has_live_odds = bool(mkt.get('odds_fetched_at'))
    away_spread = mkt.get('away_spread')
    home_spread = mkt.get('home_spread')
    away_sp_odds = format_odds_label(mkt.get('away_spread_odds'), has_live_odds)
    home_sp_odds = format_odds_label(mkt.get('home_spread_odds'), has_live_odds)

    total_line = mkt.get('total_line')
    over_odds = format_odds_label(mkt.get('over_odds'), has_live_odds)
    under_odds = format_odds_label(mkt.get('under_odds'), has_live_odds)

    ats_edge = p.get('ats_edge')
    tot_edge = p.get('total_edge')
    ats_qualified = bool(p.get('ats_qualified', False))
    total_qualified = bool(p.get('total_qualified', False))

    sp_side = p.get('spread_pick_side')
    tot_side = p.get('total_pick_side')
    sp_tag = f"+{abs(ats_edge):.1f}" if ats_edge is not None else None
    tot_tag = f"+{abs(tot_edge):.1f}" if tot_edge is not None else None

    # 1. Spread Cells (Green mint only when ats_qualified is True)
    draw_market_cell(
        ax, col_x[0], away_y, col_w, row_h,
        f"{away_spread:+.1f}" if away_spread is not None else "N/A",
        away_sp_odds if away_spread is not None else None,
        is_pick=(sp_side == 'away' and ats_qualified),
        is_lean=(sp_side == 'away' and not ats_qualified),
        edge_tag=sp_tag,
    )
    draw_market_cell(
        ax, col_x[0], home_y, col_w, row_h,
        f"{home_spread:+.1f}" if home_spread is not None else "N/A",
        home_sp_odds if home_spread is not None else None,
        is_pick=(sp_side == 'home' and ats_qualified),
        is_lean=(sp_side == 'home' and not ats_qualified),
        edge_tag=sp_tag,
    )

    # 2. Total Cells (Green mint only when total_qualified is True)
    draw_market_cell(
        ax, col_x[1], away_y, col_w, row_h,
        f"O {total_line:.1f}" if total_line is not None else "N/A",
        over_odds if total_line is not None else None,
        is_pick=(tot_side == 'over' and total_qualified),
        is_lean=(tot_side == 'over' and not total_qualified),
        edge_tag=tot_tag,
    )
    draw_market_cell(
        ax, col_x[1], home_y, col_w, row_h,
        f"U {total_line:.1f}" if total_line is not None else "N/A",
        under_odds if total_line is not None else None,
        is_pick=(tot_side == 'under' and total_qualified),
        is_lean=(tot_side == 'under' and not total_qualified),
        edge_tag=tot_tag,
    )


def render_detailed_cards(all_games: list, slate_date: str, scale_factor: float, output_path: str):
    """Renders the modern Bento 2-column NBA matchup card board PNG."""
    num_games = len(all_games)
    ncols = 2
    nrows = math.ceil(num_games / ncols)

    fig_width = 15.5
    fig_height = max(4.5, 4.15 * nrows + 1.0)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(fig_width, fig_height), dpi=220)
    fig.patch.set_facecolor(THEME['canvas_bg'])

    if nrows == 1:
        axes_flat = list(axes)
    else:
        axes_flat = [ax for row in axes for ax in row]

    fig.suptitle(
        f"NBA PREDICTIVE ENGINE  •  {slate_date} MODEL vs. MARKET LINES",
        fontsize=16.5, fontweight='bold', color=THEME['text_primary'], y=0.985,
    )
    fig.text(
        0.50, 0.962,
        f"Calibrated Score & Market Edge Projections (Scale: {scale_factor:.2f}x)  •  All Tipoffs Mountain Time (MT)",
        ha='center', va='center', fontsize=10.0, fontweight='normal', color=THEME['text_secondary'],
    )

    for idx, (_, tipoff_str, game_obj) in enumerate(all_games):
        draw_custom_matchup_card(axes_flat[idx], game_obj, tipoff_str)

    for empty_idx in range(num_games, len(axes_flat)):
        axes_flat[empty_idx].set_facecolor(THEME['canvas_bg'])
        axes_flat[empty_idx].axis('off')

    plt.subplots_adjust(left=0.015, right=0.985, top=0.94, bottom=0.015, wspace=0.04, hspace=0.06)
    plt.savefig(output_path, dpi=220, facecolor=THEME['canvas_bg'])
    plt.close(fig)


# --- LOAD DATA & RENDER BOTH PNGS ---
with open(json_path, 'r') as f:
    data = json.load(f)

slate_date = data.get('target_date', target_date)
scale_factor = float(data.get('scale_factor', 1.0))
games_by_date = data.get('games_by_date', {})
local_tz = ZoneInfo('America/Denver')

all_games = []
for gameday, games in sorted(games_by_date.items()):
    for g in games:
        tipoff_str = format_mt_tipoff(gameday, g.get('gametime', 'TBD'), local_tz)
        all_games.append((gameday, tipoff_str, g))

if not all_games:
    print('⚠️ No games found in JSON to render.')
    exit()

simple_image_path = os.path.join(PREDICTIONS_DIR, f'nba_predictions_{slate_date}_simple.png')
detailed_image_path = os.path.join(PREDICTIONS_DIR, f'nba_predictions_{slate_date}.png')

render_simple_table(all_games, slate_date, scale_factor, local_tz, simple_image_path)
render_detailed_cards(all_games, slate_date, scale_factor, detailed_image_path)

print(f'Generated modern Bento simple table at: {os.path.abspath(simple_image_path)}')
print(f'Generated modern Bento detailed cards at: {os.path.abspath(detailed_image_path)}')