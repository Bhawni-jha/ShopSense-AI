
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.metrics.pairwise import cosine_similarity

os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/processed/cleaned_retail.csv")

print("Dataset Loaded Successfully!")
print("Original Shape:", df.shape)

product_customer_matrix = df.pivot_table(
    index="StockCode",
    columns="CustomerID",
    values="Quantity",
    aggfunc="sum",
    fill_value=0
)

print("\nProduct-Customer Matrix Created!")
print("Matrix Shape:", product_customer_matrix.shape)

customer_count = (product_customer_matrix > 0).sum(axis=1)

product_customer_matrix = product_customer_matrix[
    customer_count >= 5
]

print("\nProducts after filtering:", len(product_customer_matrix))

similarity_matrix = cosine_similarity(product_customer_matrix)

product_names = (
    df.drop_duplicates("StockCode")
    .set_index("StockCode")["Description"]
    .to_dict()
)

recommendation_data = {
    "product_codes": product_customer_matrix.index.tolist(),
    "product_names": product_names,
    "similarity_matrix": similarity_matrix
}

joblib.dump(
    recommendation_data,
    "models/product_recommendation.pkl"
)

print("\nCosine Similarity Completed!")
print("Similarity Matrix Shape:", similarity_matrix.shape)
print("Recommendation Model Saved Successfully!")
