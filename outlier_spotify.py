import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns

df= pd.read_csv("cleaned_spotify_dataset.csv")

print("Ukuran data:", df.shape)
print("\nMissing value:")
print(df.isnull().sum())

print("\nStatistik deskriptif:")
print(df.describe())

# analisis outlier dengan metode IQR
columns_outlier = [
    "popularity", "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo"
]

for col in columns_outlier:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"Jumlah outlier pada {col}: {len(outliers)}")

# boxplot beberapa kolom
for col in ["popularity", "tempo", "energy", "danceability"]:
    plt.figure(figsize=(8, 4))
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")
    plt.show()