import pandas as pd
import math
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# membaca dataset
df = pd.read_csv("cleaned_spotify_dataset.csv")

# menentukan fitur dan target
X = df.drop("popularity", axis=1)
y = df["popularity"]

# membagi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# membuat model Linear Regression
model = LinearRegression()

# melatih model
model.fit(X_train, y_train)

# melakukan prediksi
y_pred = model.predict(X_test)

# evaluasi model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = math.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("=== HASIL PREDIKSI POPULARITY - LINEAR REGRESSION ===")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# visualisasi actual vs predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.xlabel("Actual Popularity")
plt.ylabel("Predicted Popularity")
plt.title("Actual vs Predicted Popularity - Linear Regression")

# garis diagonal prediksi sempurna
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--')

plt.show()