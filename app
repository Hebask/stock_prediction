import yfinance as yf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

#stock data (yahoo finance)
data = yf.download("AAPL", start="2018-01-01")

#Use yesterday's price to predict tomorrow's price
data["Tomorrow"] = data["Close"].shift(-1)

data = data.dropna()

X = data[["Close"]]
y = data["Tomorrow"]

#train = past test = recent
X_train, X_test, y_train, y_test = train_test_split(
    X, y, shuffle=False, test_size=0.2
)

#Train model
model = LinearRegression()
model.fit(X_train, y_train)

#predictions
predictions = model.predict(X_test)

#accuracy
error = mean_absolute_error(y_test, predictions)
print("Average prediction error:", error)

#results
plt.plot(y_test.values, label="Real Price")
plt.plot(predictions, label="Predicted Price")
plt.legend()
plt.show()
