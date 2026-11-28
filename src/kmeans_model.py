
import pandas as pd
import matplotlib.pyplot as plt
import os
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Load RFM dataset
df = pd.read_csv("data/processed/rfm_data.csv")

# Select RFM features
features = df[["Recency", "Frequency", "Monetary"]]

# Scale the features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# Train K-Means model
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(scaled_features)

# Evaluate clustering
score = silhouette_score(scaled_features, df["Cluster"])

print("K-Means Model Training Completed!")
print("\nSilhouette Score:", round(score, 4))

# Display cluster counts
print("\nCustomers in Each Cluster:")
print(df["Cluster"].value_counts().sort_index())

# Calculate cluster summary
cluster_summary = df.groupby("Cluster")[
    ["Recency", "Frequency", "Monetary"]
].mean().round(2)

print("\nCluster Summary:")
print(cluster_summary)

# Save trained model and scaler
joblib.dump(kmeans, "models/kmeans_model.pkl")
joblib.dump(scaler, "models/rfm_scaler.pkl")

# Save customer clusters
df.to_csv("data/processed/customer_segments.csv", index=False)

# Create cluster visualization
plt.figure(figsize=(10, 6))

plt.scatter(
    df["Recency"],
    df["Monetary"],
    c=df["Cluster"],
    cmap="viridis",
    alpha=0.6
)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Recency")
plt.ylabel("Monetary")
plt.colorbar(label="Cluster")
plt.tight_layout()

plt.savefig("outputs/customer_segments.png")
plt.close()

print("\nModel and customer segments saved successfully!")
