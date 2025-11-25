
import os
import argparse
import math
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DEFAULT_DELIVERIES = r"D:\DataSets\ipl_2024_deliveries.csv"
DEFAULT_MATCHES    = r"D:\DataSets\ipl_2024_matches.csv"
PIPELINE_FILE      = "ipl_score_pipeline_gb.joblib"
TOTAL_BALLS        = 20 * 6

def build_training_dataset(deliveries_path: str, matches_path: str):
    """Read CSVs and prepare end-of-over snapshot dataset (features + target)."""
    print("Reading CSVs...")
    df_del = pd.read_csv(deliveries_path)
    df_match = pd.read_csv(matches_path)

    df = df_del.copy()
    df['original_idx'] = np.arange(len(df))

    sort_keys = [c for c in ['season','match_no','innings','over','original_idx'] if c in df.columns]
    df = df.sort_values(sort_keys).reset_index(drop=True)

    df['runs_of_bat'] = df['runs_of_bat'].fillna(0)
    df['extras'] = df['extras'].fillna(0)
    df['total_runs'] = df['runs_of_bat'] + df['extras']

    # ball counters (1-based)
    if all(c in df.columns for c in ['season','match_no','innings','over']):
        df['ball_in_over'] = df.groupby(['season','match_no','innings','over']).cumcount() + 1
    else:
        df['ball_in_over'] = df.groupby([c for c in ['season','match_no','innings'] if c in df.columns]).cumcount() + 1
    df['ball_in_innings'] = df.groupby([c for c in ['season','match_no','innings'] if c in df.columns]).cumcount() + 1

    df['is_wicket'] = df['player_dismissed'].notna().astype(int)
    df['cumulative_runs'] = df.groupby([c for c in ['season','match_no','innings'] if c in df.columns])['total_runs'].cumsum()
    df['cumulative_wickets'] = df.groupby([c for c in ['season','match_no','innings'] if c in df.columns])['is_wicket'].cumsum()

    final_scores = df.groupby([c for c in ['season','match_no','innings'] if c in df.columns])['cumulative_runs'].max().rename('final_score').reset_index()
    df = df.merge(final_scores, on=[c for c in ['season','match_no','innings'] if c in df.columns], how='left')

    # end-of-over snapshots
    group_over = [c for c in ['season','match_no','innings','over'] if c in df.columns]
    over_snap = df.groupby(group_over, as_index=False).last()

    keep_cols = [
        'season','match_no','innings','over','ball_in_over','ball_in_innings',
        'batting_team','bowling_team','total_runs','cumulative_runs','cumulative_wickets','final_score'
    ]
    keep_cols = [c for c in keep_cols if c in over_snap.columns]
    over_snap = over_snap[keep_cols].copy()

    # recent 5-over stats (lookback 30 balls)
    def add_recent_stats(snapshots, deliveries, lookback_balls=30):
        rows = []
        grp = deliveries.groupby([c for c in ['season','match_no','innings'] if c in deliveries.columns])
        snaps_grp = snapshots.groupby([c for c in ['season','match_no','innings'] if c in snapshots.columns])
        for grp_key, snap in snaps_grp:
            series = grp.get_group(grp_key).reset_index(drop=True)
            for _, r in snap.iterrows():
                bi = int(r['ball_in_innings'])
                bi0 = max(0, bi - 1)
                start0 = max(0, bi0 - lookback_balls + 1)
                window = series.iloc[start0:bi0+1] if len(series) > 0 else pd.DataFrame()
                recent_runs = int(window['total_runs'].sum()) if len(window) > 0 else 0
                recent_wickets = int(window['is_wicket'].sum()) if len(window) > 0 else 0
                row = {col: r[col] for col in [c for c in ['season','match_no','innings','over'] if c in snapshots.columns]}
                row.update({'recent_runs_5over': recent_runs, 'recent_wickets_5over': recent_wickets})
                rows.append(row)
        return snapshots.merge(pd.DataFrame(rows), on=[c for c in ['season','match_no','innings','over'] if c in snapshots.columns], how='left')

    over_snap = add_recent_stats(over_snap, df, lookback_balls=30)
    over_snap['recent_runs_5over'] = over_snap['recent_runs_5over'].fillna(0).astype(int)
    over_snap['recent_wickets_5over'] = over_snap['recent_wickets_5over'].fillna(0).astype(int)

    # merge match-level metadata safely
    for col in ['season','match_no']:
        if col in over_snap.columns and col in df_match.columns:
            over_snap[col] = over_snap[col].astype(str)
            df_match[col] = df_match[col].astype(str)
    match_keep = [c for c in ['season','match_no','toss_winner','toss_decision','team1','team2','venue','city'] if c in df_match.columns]
    df_match_small = df_match[match_keep].drop_duplicates(subset=[c for c in ['season','match_no'] if c in df_match.columns])
    merge_on = [c for c in ['season','match_no'] if c in over_snap.columns and c in df_match_small.columns]
    if merge_on:
        over_snap = over_snap.merge(df_match_small, on=merge_on, how='left')

    # toss features (element-wise compare to avoid alignment issues)
    if 'toss_winner' not in over_snap.columns:
        over_snap['toss_winner'] = np.nan
    bat_arr = over_snap['batting_team'].fillna('').astype(str).to_numpy()
    toss_arr = over_snap['toss_winner'].fillna('').astype(str).to_numpy()
    over_snap['batting_is_toss_winner'] = (bat_arr == toss_arr).astype(int)
    if 'toss_decision' in over_snap.columns:
        over_snap['toss_decision_bat_first'] = over_snap['toss_decision'].fillna('').astype(str).str.lower().eq('bat').astype(int)
    else:
        over_snap['toss_decision_bat_first'] = 0

    # derive common features
    over_snap['balls_done'] = over_snap['ball_in_innings'].astype(int)
    over_snap['balls_left'] = TOTAL_BALLS - over_snap['balls_done']
    over_snap['wickets_lost'] = over_snap['cumulative_wickets'].astype(int)
    over_snap['wickets_left'] = 10 - over_snap['wickets_lost']
    over_snap['overs_completed'] = over_snap['over'].astype(float)
    over_snap['current_score'] = over_snap['cumulative_runs'].astype(int)
    over_snap['current_run_rate'] = over_snap['current_score'] / over_snap['overs_completed'].replace(0, np.nan)
    over_snap['current_run_rate'] = over_snap['current_run_rate'].fillna(0)
    over_snap['is_powerplay'] = (over_snap['overs_completed'] <= 6).astype(int)
    over_snap = over_snap[over_snap['balls_left'] >= 0].reset_index(drop=True)

    # select features and target
    feat_cols = [
        'current_score','overs_completed','balls_done','balls_left',
        'wickets_lost','wickets_left','current_run_rate','is_powerplay',
        'recent_runs_5over','recent_wickets_5over',
        'batting_team','bowling_team','venue','batting_is_toss_winner','toss_decision_bat_first'
    ]
    feat_cols = [c for c in feat_cols if c in over_snap.columns]
    target_col = 'final_score'
    data = over_snap[feat_cols + [target_col]].dropna().reset_index(drop=True)
    print("Prepared dataset rows:", len(data))
    return data

def train_and_save_pipeline(data, pipeline_file=PIPELINE_FILE):
    """Train pipelines and save the best (GradientBoosting). Returns trained pipeline."""
    X = data.drop(columns=['final_score'])
    y = data['final_score']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    cat_cols = [c for c in ['batting_team','bowling_team','venue'] if c in X.columns]
    preprocessor = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ], remainder='passthrough')

    lr_pipe = Pipeline([('pre', preprocessor), ('model', LinearRegression())])
    lr_pipe.fit(X_train, y_train)
    y_pred_lr = lr_pipe.predict(X_test)

    gb_pipe = Pipeline([('pre', preprocessor),
                        ('model', GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42))])
    gb_pipe.fit(X_train, y_train)
    y_pred_gb = gb_pipe.predict(X_test)

    def report(y_true, y_pred, name):
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = math.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        print(f"{name} -> MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.3f}")

    print("\nEvaluation on held-out test set:")
    report(y_test, y_pred_lr, "LinearRegression")
    report(y_test, y_pred_gb, "GradientBoosting")

    # save gb_pipe
    joblib.dump(gb_pipe, pipeline_file)
    print(f"Saved pipeline to {pipeline_file}")
    return gb_pipe

# --------- Prediction utilities (prepare single snapshot) ----------
def prepare_snapshot_for_model(snapshot: dict):
    """
    Convert user-provided snapshot dict into one-row DataFrame matching training features.
    Required keys: 'batting_team','bowling_team','overs_completed' or 'over', 'current_score','wickets_lost'
    Optional: 'ball_in_over', 'venue','toss_winner','toss_decision','recent_runs_5over','recent_wickets_5over'
    """
    s = dict(snapshot)  # copy
    # required checks
    if 'current_score' not in s or 'wickets_lost' not in s:
        raise ValueError("snapshot must include 'current_score' and 'wickets_lost'")
    if 'overs_completed' in s:
        overs = float(s['overs_completed'])
    elif 'over' in s:
        overs = float(s['over'])
    else:
        raise ValueError("snapshot must include 'overs_completed' or 'over'")

    ball_in_over = int(s.get('ball_in_over', 6))  # assume end-of-over if not provided
    # approximate balls_done
    balls_done = int(overs) * 6 if ball_in_over == 6 else int(overs) * 6 + ball_in_over
    if 'balls_done' in s:
        balls_done = int(s['balls_done'])

    balls_left = max(TOTAL_BALLS - balls_done, 0)
    wickets_lost = int(s['wickets_lost'])
    wickets_left = max(10 - wickets_lost, 0)
    current_score = int(s['current_score'])

    overs_for_rr = overs if overs > 0 else (balls_done/6.0 if balls_done>0 else 1.0)
    current_run_rate = current_score / overs_for_rr if overs_for_rr > 0 else 0.0
    is_powerplay = 1 if overs <= 6 else 0

    recent_runs_5over = int(s.get('recent_runs_5over', 0))
    recent_wickets_5over = int(s.get('recent_wickets_5over', 0))
    batting_team = str(s['batting_team'])
    bowling_team = str(s['bowling_team'])
    venue = s.get('venue', np.nan)
    toss_winner = s.get('toss_winner', None)
    batting_is_toss_winner = int(bool(toss_winner) and str(toss_winner) == batting_team)
    toss_decision_bat_first = 1 if str(s.get('toss_decision','')).lower() == 'bat' else 0

    row = {
        'current_score': current_score,
        'overs_completed': float(overs),
        'balls_done': balls_done,
        'balls_left': balls_left,
        'wickets_lost': wickets_lost,
        'wickets_left': wickets_left,
        'current_run_rate': current_run_rate,
        'is_powerplay': is_powerplay,
        'recent_runs_5over': recent_runs_5over,
        'recent_wickets_5over': recent_wickets_5over,
        'batting_team': batting_team,
        'bowling_team': bowling_team,
        'venue': venue,
        'batting_is_toss_winner': batting_is_toss_winner,
        'toss_decision_bat_first': toss_decision_bat_first
    }
    return pd.DataFrame([row])

def interactive_predict_loop(pipeline):
    print("\nEnter match snapshot values when prompted. Type 'exit' to quit.")
    while True:
        try:
            batting_team = input("batting_team: ").strip()
            if batting_team.lower() in ('exit','quit'): break
            bowling_team = input("bowling_team: ").strip()
            over_in = input("overs_completed (e.g. 10 or 10.0): ").strip()
            if over_in.lower() in ('exit','quit'): break
            ball_in_over = input("ball_in_over (1-6, default 6): ").strip()
            current_score = input("current_score (integer): ").strip()
            wickets_lost = input("wickets_lost (integer): ").strip()
            venue = input("venue (optional): ").strip()
            toss_winner = input("toss_winner (optional): ").strip()
            toss_decision = input("toss_decision (bat/field optional): ").strip()
            recent_runs_5 = input("recent_runs_5over (optional, default 0): ").strip()
            recent_wickets_5 = input("recent_wickets_5over (optional, default 0): ").strip()

            # exit checks
            if any(x.lower() in ('exit','quit') for x in [batting_team, bowling_team, over_in, current_score, wickets_lost]):
                break

            snap = {
                'batting_team': batting_team,
                'bowling_team': bowling_team,
                'overs_completed': float(over_in),
                'ball_in_over': int(ball_in_over) if ball_in_over else 6,
                'current_score': int(current_score),
                'wickets_lost': int(wickets_lost),
                'venue': venue if venue else None,
                'toss_winner': toss_winner if toss_winner else None,
                'toss_decision': toss_decision if toss_decision else None,
                'recent_runs_5over': int(recent_runs_5) if recent_runs_5 else 0,
                'recent_wickets_5over': int(recent_wickets_5) if recent_wickets_5 else 0
            }

            X = prepare_snapshot_for_model(snap)
            pred = pipeline.predict(X)
            print(f"Predicted final score: {float(pred[0]):.2f}\n")
        except Exception as e:
            print("Error:", e)
            print("Try again or type 'exit' to quit.\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deliveries", "-d", default=DEFAULT_DELIVERIES, help="Path to deliveries CSV")
    parser.add_argument("--matches", "-m", default=DEFAULT_MATCHES, help="Path to matches CSV")
    parser.add_argument("--train", action="store_true", help="Force retrain pipeline")
    args = parser.parse_args()

    pipeline = None
    if (not args.train) and os.path.exists(PIPELINE_FILE):
        try:
            pipeline = joblib.load(PIPELINE_FILE)
            print(f"Loaded saved pipeline from {PIPELINE_FILE}")
        except Exception as e:
            print("Failed to load existing pipeline (will retrain). Error:", e)
            pipeline = None

    if pipeline is None:
        print("Building training dataset...")
        data = build_training_dataset(args.deliveries, args.matches)
        if data.shape[0] == 0:
            raise SystemExit("Training dataset empty. Check CSVs and columns.")
        pipeline = train_and_save_pipeline(data, PIPELINE_FILE)

    # interactive prompt for predictions
    interactive_predict_loop(pipeline)
    print("Goodbye!")

if __name__ == "__main__":
    main()
