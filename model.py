"""
Sweeps DECISION_THRESHOLD over the walk-forward out-of-sample predictions
and prints precision / recall / F1 / implied strategy Sharpe at each
level, so you can pick a threshold that matches your precision-vs-recall
(and Sharpe-vs-trade-frequency) preference instead of hardcoding one.

Run from the project root:
    python scripts/tune_threshold.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.data_loader import load_all
from src.features import build_features
from src.model import walk_forward_validate
from src.backtest import run_backtest


def main():
    stock, bench = load_all()
    df = build_features(stock, bench, edge_threshold=config.RETURN_EDGE_THRESHOLD)
    feature_cols = [c for c in df.columns if c not in ("target", "fwd_return")]

    fold_results = walk_forward_validate(
        df, feature_cols, config.XGB_PARAMS,
        config.MIN_TRAIN_SIZE, config.TEST_WINDOW, config.STEP_SIZE,
    )
    y_true = np.concatenate([f.y_true for f in fold_results])
    y_prob = np.concatenate([f.y_prob for f in fold_results])
    fwd_ret = np.concatenate([f.fwd_return for f in fold_results])

    print(f"{'Threshold':>10} {'Precision':>10} {'Recall':>10} {'F1':>8} {'StratSharpe':>12} {'%InMarket':>10}")
    for t in np.arange(0.45, 0.81, 0.025):
        y_pred = (y_prob >= t).astype(int)
        if y_pred.sum() == 0:
            continue
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        bt = run_backtest(y_prob, fwd_ret, t, config.TRANSACTION_COST_BPS,
                           config.RISK_FREE_RATE, config.TRADING_DAYS_PER_YEAR)
        print(f"{t:>10.3f} {p:>10.3f} {r:>10.3f} {f1:>8.3f} {bt['strategy_sharpe']:>12.3f} {bt['pct_days_in_market']:>9.1f}%")


if __name__ == "__main__":
    main()
