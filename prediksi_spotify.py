import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import math

# membaca dataset
df = pd.read_csv("cleaned_spotify_dataset.csv")

# menentukan fitur dan target
X = df.drop("popularity", axis=1)
y = df["popularity"]

# membagi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# membuat model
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

print("=== HASIL PREDIKSI POPULARITY ===")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)