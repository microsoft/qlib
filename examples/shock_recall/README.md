# A two-input custom expression with a finite history

Suppose a stock repeatedly opens below the previous close and recovers by the end of the day. A close-to-close return hides those losses. `ShockRecall` compares recent downside moves with past downside moves in the same phase of the day. It demonstrates how to register a `PairOperator`, keep two windows separate and request enough history even for a single date.

## Try it without downloading data

Run from the root of a Qlib source checkout with its dependencies and extensions installed.

```python
import pandas as pd
from examples.shock_recall.shock_recall import shock_recall

close = pd.Series(100.0, index=range(271))
opening = pd.Series(98.0, index=close.index)
repeated = shock_recall(close, opening).iloc[-1]

opening.iloc[-20:] = 102.0
switched = shock_recall(close, opening).iloc[-1]
print(f"{repeated:.2f}, {switched:.2f}")  # 25.00, 0.00
```

Both paths close at 100 every day. In the second path the recent losses move from overnight to intraday, where the history has no losses. The score ranges from 0 to 100 and describes historical overlap. It has no calibrated probability or trading direction.

## Register for daily Qlib data

Set `provider_uri` to a local daily dataset. Use the same adjustment convention for both price inputs.

```python
import qlib
from qlib.data import D
from examples.shock_recall.shock_recall import ShockRecall

qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", custom_ops=[ShockRecall])
scores = D.features(
    ["SH600000"],
    ["ShockRecall($close,$open,20,250,60,150)"],
    start_time="2019-01-02",
    end_time="2019-01-31",
    freq="day",
)
```

The four numbers are the recent window, history window, historical half-life and minimum valid historical observations. All use trading sessions. The defaults also apply to `ShockRecall($close,$open)`.

## Window and missing values

At the close of day `t`, the recent window covers `t-19` through `t`. History covers up to 250 sessions ending at `t-20`. The first overnight return needs the close at `t-270`. The operator therefore adds **270 left-hand bars** to the input expressions' own requirements and preserves their right-hand requirements. The parameters appear in the expression string so different configurations have separate cache keys.

- Overnight and intraday returns are `log(open / previous close)` and `log(close / open)`. Phase loss is `max(0, -return)`.
- A valid session needs all three positive finite prices. Keep missing dates in the calendar. A missing close invalidates that session and the next overnight return.
- Require all 20 recent sessions and at least 150 historical sessions. Otherwise return `NaN`. Historical weight is `2^(-k/60)` at age `k` from the latest historical session. Gaps have zero weight and still occupy a time slot.
- Let `R` and `H` be the recent mean and historical weighted mean loss for one phase. Let `S` be the historical weighted mean of `(abs(overnight) + abs(intraday)) / 2`. Add `R/(R+S) * H/(H+S)` for the two phases and multiply the sum by 100. A ratio with a zero denominator contributes zero.

The offline tests use a scalar reference and the existing synthetic workflow fixture. Run `python -m pytest -q tests/ops/test_shock_recall.py`.
