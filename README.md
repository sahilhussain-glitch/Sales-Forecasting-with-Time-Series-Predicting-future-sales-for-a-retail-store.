# Sales-Forecasting-with-Time-Series-Predicting-future-sales-for-a-retail-store.
Used time-series dataset (daily/weekly sales) Handle trends, seasonality, and noise Apply models: ARIMA / SARIMA Prophet LSTM (advanced)
# Sales Forecasting using ARIMA

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

# Generate synthetic time series data
np.random.seed(42)
dates = pd.date_range(start='2022-01-01', periods=200)
sales = 200 + np.sin(np.arange(200)/10)*20 + np.random.normal(0, 5, 200)

data = pd.DataFrame({'date': dates, 'sales': sales})
data.set_index('date', inplace=True)

# Train-test split
train = data[:150]
test = data[150:]

# Model
model = ARIMA(train['sales'], order=(5,1,0))
model_fit = model.fit()

# Forecast
forecast = model_fit.forecast(steps=len(test))

# Plot
plt.figure()
plt.plot(train.index, train['sales'], label='Train')
plt.plot(test.index, test['sales'], label='Test')
plt.plot(test.index, forecast, label='Forecast')
plt.legend()
plt.show()
