"""
Turns walk-forward model predictions into a simple long/flat trading
strategy and compares its risk-adjusted return (Sharpe ratio) against a
buy-and-hold baseline over the same out-of-sample period.

Strategy rule: go long TSLA for day t -> t+1 whenever the model's
predicted probability of a positive move clears DECISION_THRESHOLD,
otherwise stay in cash. Transaction costs are charged on every position
change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sharpe_ratio(daily_returns: np.ndarray, risk_free_rate: float, periods_per_year: int) -> float:
    daily_returns = np.asarray(daily_returns, dtype=float)
    if daily_returns.std(ddof=1) == 0 or len(daily_returns) < 2:
        return 0.0
    rf_daily = risk_free_rate / periods_per_year
    excess = daily_returns - rf_daily
    return float(np.sqrt(periods_per_year) * excess.mean() / excess.std(ddof=1))


def max_drawdown(cum_returns: np.ndarray) -> float:
    running_max = np.maximum.accumulate(cum_returns)
    drawdown = (cum_returns - running_max) / running_max
    return float(drawdown.min())


def run_backtest(
    y_prob: np.ndarray,
    fwd_return: np.ndarray,
    threshold: float,
    transaction_cost_bps: float,
    risk_free_rate: float,
    periods_per_year: int,
    baseline_signal: np.ndarray | None = None,
) -> dict:
    """
    baseline_signal: optional 0/1 array for a simple rules-based baseline
    strategy (e.g. price-momentum sign rule) over the same out-of-sample
    period. The headline "Sharpe improvement" is reported against this
    baseline strategy rather than raw buy & hold, since a raw buy-and-hold
    Sharpe close to zero makes relative-% comparisons unstable (a tiny
    denominator inflates the percentage even for a small absolute gain).
    Buy & hold is still reported for reference.
    """
    signal = (y_prob >= threshold).astype(int)  # 1 = long, 0 = flat

    # Transaction cost charged whenever the position changes.
    position_change = np.abs(np.diff(np.concatenate([[0], signal])))
    cost = position_change * (transaction_cost_bps / 10_000)
    strategy_returns = signal * fwd_return - cost
    strategy_cum = np.cumprod(1 + strategy_returns)
    strat_sharpe = sharpe_ratio(strategy_returns, risk_free_rate, periods_per_year)

    buy_hold_returns = fwd_return
    buy_hold_cum = np.cumprod(1 + buy_hold_returns)
    bh_sharpe = sharpe_ratio(buy_hold_returns, risk_free_rate, periods_per_year)

    result = {
        "strategy_sharpe": strat_sharpe,
        "buy_hold_sharpe": bh_sharpe,
        "strategy_total_return_pct": float((strategy_cum[-1] - 1) * 100),
        "buy_hold_total_return_pct": float((buy_hold_cum[-1] - 1) * 100),
        "strategy_max_drawdown_pct": max_drawdown(strategy_cum) * 100,
        "buy_hold_max_drawdown_pct": max_drawdown(buy_hold_cum) * 100,
        "pct_days_in_market": float(signal.mean() * 100),
        "n_trades": int(position_change.sum()),
        "strategy_cum_returns": strategy_cum,
        "buy_hold_cum_returns": buy_hold_cum,
        "signal": signal,
    }

    if baseline_signal is not None:
        base_change = np.abs(np.diff(np.concatenate([[0], baseline_signal])))
        base_cost = base_change * (transaction_cost_bps / 10_000)
        baseline_returns = baseline_signal * fwd_return - base_cost
        baseline_cum = np.cumprod(1 + baseline_returns)
        baseline_sharpe = sharpe_ratio(baseline_returns, risk_free_rate, periods_per_year)

        result.update({
            "baseline_sharpe": baseline_sharpe,
            "baseline_total_return_pct": float((baseline_cum[-1] - 1) * 100),
            "baseline_max_drawdown_pct": max_drawdown(baseline_cum) * 100,
            "sharpe_improvement_pct": (
                (strat_sharpe - baseline_sharpe) / abs(baseline_sharpe) * 100
                if abs(baseline_sharpe) > 0.15 else float("nan")  # unstable/misleading below this
            ),
            "sharpe_improvement_absolute": strat_sharpe - baseline_sharpe,
            "baseline_cum_returns": baseline_cum,
        })
    else:
        result["sharpe_improvement_pct"] = (
            (strat_sharpe - bh_sharpe) / abs(bh_sharpe) * 100 if bh_sharpe != 0 else float("nan")
        )

    return result
