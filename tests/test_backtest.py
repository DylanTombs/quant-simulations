import numpy as np
import pandas as pd
import pytest

from quantsims.backtest import crossover_backtest, synthetic_bars


@pytest.fixture
def bars():
    return synthetic_bars(n=300)


def test_ohlc_invariants(bars):
    assert (bars["high"] >= bars[["open", "close"]].max(axis=1)).all()
    assert (bars["low"] <= bars[["open", "close"]].min(axis=1)).all()
    assert (bars["volume"] > 0).all()


def test_each_bar_opens_at_previous_close(bars):
    np.testing.assert_allclose(bars["open"].iloc[1:], bars["close"].iloc[:-1])


def test_position_is_lagged_one_bar(bars):
    frame = crossover_backtest(bars).frame
    signal = (frame["sma9"] > frame["sma21"]).astype(float)
    pd.testing.assert_series_equal(
        frame["position"].iloc[1:], signal.shift(1).iloc[1:], check_names=False
    )
    assert frame["position"].iloc[0] == 0


def test_equity_starts_at_one_and_follows_returns(bars):
    frame = crossover_backtest(bars).frame
    assert frame["equity"].iloc[0] == pytest.approx(1.0)
    np.testing.assert_allclose(frame["equity"], (1 + frame["strategy"]).cumprod())


def test_fees_lower_equity(bars):
    free = crossover_backtest(bars, fee=0.0).frame["equity"].iloc[-1]
    costly = crossover_backtest(bars, fee=0.01).frame["equity"].iloc[-1]
    assert costly < free


def test_input_frame_is_not_mutated(bars):
    before = bars.copy()
    crossover_backtest(bars)
    pd.testing.assert_frame_equal(bars, before)


def test_run_that_never_trades_has_zero_sharpe():
    # with 21 bars the slow SMA appears only on the last bar, so the lagged position stays flat
    result = crossover_backtest(synthetic_bars(n=21), fee=0.0)
    assert (result.frame["position"] == 0).all()
    assert result.sharpe == 0.0


@pytest.mark.parametrize("fast,slow", [(21, 9), (0, 5), (5, 5)])
def test_rejects_bad_windows(bars, fast, slow):
    with pytest.raises(ValueError):
        crossover_backtest(bars, fast=fast, slow=slow)


def test_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing"):
        crossover_backtest(pd.DataFrame({"close": [1.0, 2.0]}))


@pytest.mark.parametrize("kwargs", [{"n": 1}, {"s0": 0}, {"vol": 0}])
def test_bars_reject_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        synthetic_bars(**kwargs)
