import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

# ===============================
# 1. Load data
# ===============================
df = pd.read_csv("airbnb.csv")

# ===============================
# 2. Definisikan "harga tinggi"
# ===============================
HIGH_PRICE_THRESHOLD = 300   # bisa diubah (misal 250 / 400)

high_price_df = df[
    (df["price"] >= HIGH_PRICE_THRESHOLD) &
    (df["latitude"].notna()) &
    (df["longitude"].notna())
]

# ===============================
# 3. Clustering (DBSCAN)
# ===============================
coords = high_price_df[["latitude", "longitude"]].values

dbscan = DBSCAN(
    eps=0.01,       # kira-kira radius ~1km
    min_samples=20
)
labels = dbscan.fit_predict(coords)

high_price_df["cluster"] = labels

# buang noise (-1)
clusters = high_price_df[high_price_df["cluster"] != -1]

# ===============================
# 4. Cari klaster TERBESAR
# ===============================
largest_cluster_label = (
    clusters["cluster"]
    .value_counts()
    .idxmax()
)

largest_cluster = clusters[
    clusters["cluster"] == largest_cluster_label
]

# ===============================
# 5. Hitung centroid klaster terbesar
# ===============================
centroid_lat = largest_cluster["latitude"].mean()
centroid_lon = largest_cluster["longitude"].mean()

print("Centroid klaster properti harga tinggi terbesar:")
print("Latitude :", centroid_lat)
print("Longitude:", centroid_lon)

# ===============================
# 6. Plot peta (scatter)
# ===============================
plt.figure(figsize=(10, 8))

# semua properti (opsional)
plt.scatter(
    df["longitude"],
    df["latitude"],
    c="lightgray",
    s=1,
    label="Semua Properti"
)

# properti harga tinggi
plt.scatter(
    high_price_df["longitude"],
    high_price_df["latitude"],
    c="orange",
    s=10,
    label="Harga Tinggi"
)

# klaster terbesar
plt.scatter(
    largest_cluster["longitude"],
    largest_cluster["latitude"],
    c="red",
    s=15,
    label="Klaster Harga Tinggi Terbesar"
)

# centroid
plt.scatter(
    centroid_lon,
    centroid_lat,
    c="blue",
    s=200,
    marker="X",
    label="Centroid"
)

plt.title("Peta Properti Airbnb NYC & Centroid Klaster Harga Tinggi")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.legend()
plt.show()
