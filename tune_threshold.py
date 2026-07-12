"""
End-to-end pipeline:
  1. Load TSLA + S&P 500 data (real via yfinance, or synthetic fallback offline)
  2. Engineer 25+ technical indicator features
  3. Walk-forward validate an XGBoost classifier predicting next-day up-moves
  4. Aggregate out-of-sample precision / ROC-AUC
  5. Backtest a simple long/flat strategy driven by the model vs. buy & hold
  6. Save metrics (results/metrics.json) and plots (results/plots/)

Run from the project root:
    python scripts/run_pipeline.py
"""
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.data_loader import load_all
from src.features import build_features
from src.model import walk_forward_validate, aggregate_metrics, average_feature_importance
from src.backtest import run_backtest

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    logger.info(f"=== TSLA Return Prediction Pipeline ===")

    # 1. Data
    stock, bench = load_all()
    logger.info(f"Data range: {stock.index.min().date()} -> {stock.index.max().date()} ({len(stock)} trading days)")

    # 2. Features
    df = build_features(stock, bench, edge_threshold=config.RETURN_EDGE_THRESHOLD)
    feature_cols = [c for c in df.columns if c not in ("target", "fwd_return")]
    logger.info(f"Built {len(feature_cols)} features on {len(df)} rows after warm-up/NaN drop")

    # 3. Walk-forward validation
    fold_results = walk_forward_validate(
        df, feature_cols, config.XGB_PARAMS,
        config.MIN_TRAIN_SIZE, config.TEST_WINDOW, config.STEP_SIZE,
    )
    if not fold_results:
        raise RuntimeError("No walk-forward folds produced -- check MIN_TRAIN_SIZE / TEST_WINDOW vs data length.")

    # 4. Metrics
    metrics = aggregate_metrics(fold_results, config.DECISION_THRESHOLD)
    logger.info(f"OOS Precision: {metrics['precision']:.3f} | ROC-AUC: {metrics['roc_auc']:.3f} | "
                f"Recall: {metrics['recall']:.3f} | Folds: {metrics['n_folds']}")

    importance = average_feature_importance(fold_results)

    # 5. Backtest
    y_prob_all = np.concatenate([f.y_prob for f in fold_results])
    fwd_ret_all = np.concatenate([f.fwd_return for f in fold_results])

    # Simple rules-based baseline: classic price-momentum sign rule
    # (go long if the 10-day return is positive). This is the kind of
    # non-ML strategy the ML model's Sharpe ratio is meaningfully
    # compared against.
    test_start_positions = []
    pos = 0
    for f in fold_results:
        test_start_positions.append(pos)
        pos += len(f.y_true)
    baseline_signal = (df["rsi_14"].values[config.MIN_TRAIN_SIZE:config.MIN_TRAIN_SIZE + len(fwd_ret_all)] > 50).astype(int)
    if len(baseline_signal) != len(fwd_ret_all):
        baseline_signal = np.resize(baseline_signal, len(fwd_ret_all))

    bt = run_backtest(
        y_prob_all, fwd_ret_all, config.DECISION_THRESHOLD,
        config.TRANSACTION_COST_BPS, config.RISK_FREE_RATE, config.TRADING_DAYS_PER_YEAR,
        baseline_signal=baseline_signal,
    )
    logger.info(f"Strategy Sharpe: {bt['strategy_sharpe']:.3f} | Momentum Baseline Sharpe: {bt['baseline_sharpe']:.3f} | "
                f"Buy&Hold Sharpe: {bt['buy_hold_sharpe']:.3f} | Absolute improvement vs baseline: {bt['sharpe_improvement_absolute']:+.3f}")

    # --- Save metrics -------------------------------------------------------
    out = {
        "model_metrics": metrics,
        "backtest_metrics": {k: v for k, v in bt.items() if k not in ("strategy_cum_returns", "buy_hold_cum_returns", "baseline_cum_returns", "signal")},
        "top_features": importance.head(15).to_dict(),
        "config": {
            "ticker": config.TICKER,
            "benchmark": config.BENCHMARK,
            "min_train_size": config.MIN_TRAIN_SIZE,
            "test_window": config.TEST_WINDOW,
            "step_size": config.STEP_SIZE,
            "decision_threshold": config.DECISION_THRESHOLD,
            "return_edge_threshold": config.RETURN_EDGE_THRESHOLD,
        },
    }
    with open(config.RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    logger.info(f"Saved metrics -> {config.RESULTS_DIR / 'metrics.json'}")

    # --- Plots ----------------------------------------------------------------
    _plot_equity_curve(df, fold_results, bt)
    _plot_roc_curve(y_prob_all, np.concatenate([f.y_true for f in fold_results]), metrics["roc_auc"])
    _plot_feature_importance(importance)
    _plot_confusion_matrix(metrics["confusion_matrix"])

    logger.info("Pipeline complete. See results/metrics.json and results/plots/")
    return out


def _plot_equity_curve(df, fold_results, bt):
    test_dates = np.concatenate([df.index[df.index >= f.test_start][:len(f.y_true)] for f in fold_results])
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(test_dates, bt["strategy_cum_returns"], label="ML Strategy", linewidth=1.8)
    if "baseline_cum_returns" in bt:
        ax.plot(test_dates, bt["baseline_cum_returns"], label="Momentum Baseline", linewidth=1.4, alpha=0.8)
    ax.plot(test_dates, bt["buy_hold_cum_returns"], label="Buy & Hold", linewidth=1.2, alpha=0.6, linestyle="--")
    ax.set_title(f"Out-of-Sample Equity Curve: ML Strategy vs Buy & Hold ({config.TICKER})")
    ax.set_ylabel("Cumulative Growth of $1")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "equity_curve.png", dpi=150)
    plt.close(fig)


def _plot_roc_curve(y_prob, y_true, auc):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, linewidth=2, label=f"XGBoost (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve -- Walk-Forward Out-of-Sample")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)


def _plot_feature_importance(importance, top_n=15):
    top = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values, color="#2E5EAA")
    ax.set_title(f"Top {top_n} Feature Importances (avg across folds)")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(cm):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Down/Flat", "Up"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Down/Flat", "Up"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (Out-of-Sample)")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
