import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# membaca dataset
df = pd.read_csv("cleaned_spotify_dataset.csv")

print("Ukuran data:", df.shape)

# menghitung korelasi
corr_matrix = df.corr()

print("\nMatriks Korelasi:")
print(corr_matrix)

# heatmap korelasi
plt.figure(figsize=(12, 8))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap of Spotify Features")
plt.show()