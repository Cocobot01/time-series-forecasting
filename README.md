# Time Series Forecasting: Bakery Demand with Statistical Models

Forecasting 7-day product sales for a French bakery, so it can bake the right amount, cut waste and avoid selling out.

**Best result:** SARIMA with Fourier and calendar features reaches **15.0 MAE**. That's **29% lower error** than the seasonal-naive baseline and **22% lower** than plain SARIMA, measured with 8-window time-series cross-validation.

## Problem

A bakery has to decide each morning how much of each product to bake. If it bakes too much, the extra stock is wasted. If it bakes too little, it loses sales. This project forecasts daily sales one week ahead and adds prediction intervals, so the forecast can guide how much to bake.

## Data

- Daily sales for 148 products, January 2021 to September 2022
- Columns: `unique_id` (product), `ds` (date), `y` (units sold), `unit_price`

Key observations:

- **Strong weekly seasonality:** weekends are busiest.
- **Closed days:** most zero-sales days fall on a Wednesday, so the bakery appears to close most Wednesdays.
- **Prices rarely change:** Baguette's price takes only three values in almost two years.

## Approach

1. **Baselines:** Naive, Historic Average, Window Average and Seasonal Naive, tested across all products.
2. **ARIMA vs SARIMA:** AutoARIMA with and without a weekly season (m = 7).
3. **Cross-validation:** 8 rolling 7-day windows with refitting. The model never sees future data.
4. **Exogenous features:** unit price as a future-known feature, then Fourier terms (period 7) plus day, week and month features.
5. **Prediction intervals:** 80% intervals to show forecast uncertainty.
6. **Evaluation:** MAE, MSE, RMSE, MAPE, sMAPE, MASE and scaled CRPS.

## Results

8-window cross-validation on Baguette and Croissant (MAE, lower is better):

| Model | MAE |
| --- | --- |
| ARIMA | 21.17 |
| Seasonal Naive | 21.12 |
| SARIMA | 19.28 |
| SARIMA + price | 19.21 |
| **SARIMA + time features** | **15.00** |

What the results show:

- **Seasonality matters:** ARIMA without a seasonal term does no better than the baseline.
- **Price carries almost no signal,** because it barely changes.
- **Calendar features give the largest gain,** improving on plain SARIMA by 22%.

## Limitations

- ARIMA models were tested on 2 of 148 products.
- Closed Wednesdays are treated as zero demand. This pulls forecasts down and makes the percentage metrics (MAPE, sMAPE) unreliable.

## Next steps

- Add a closed-day flag, or forecast open days only
- Try Croston, IMAPA or TSB on intermittent products with many zero days
- Compare against LightGBM with lag features
- Scale the best model to all 148 products
- Turn the 80% intervals into a daily baking recommendation

## How to run

```bash
git clone https://github.com/Cocobot01/time-series-forecasting.git
cd time-series-forecasting
pip install -r requirements.txt
jupyter lab Time_Series_Forecasting.ipynb
```

Put `daily_sales_french_bakery.csv` in the same folder as the notebook.

## Tools

Python, pandas, NumPy, Matplotlib, [StatsForecast](https://github.com/Nixtla/statsforecast), [utilsforecast](https://github.com/Nixtla/utilsforecast)
