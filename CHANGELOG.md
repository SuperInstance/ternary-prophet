# Changelog

## 0.2.0

- The `Prophet::new` parameter is now a recency weight and changes the forecast. Before, it only scaled the confidence, so the evolver could not tell candidates apart.
- Confidence is the smoothed share of recent forecasts at the same horizon that were right. It used to be 0.8 times the parameter, whatever the data.
- The seasonal forecast uses the last full cycle.
- A population of 1 no longer panics. A bad `test_split` or ensemble weight is refused.
- `evaluate`, `accuracy`, `recent_accuracy` and `Seasonality::forecast` return `Option`; `add_prophet` returns `Result`.
- The ensemble's confidence counts only the prophets that agree; a tie goes to Zero.

## 0.1.0

First release.
