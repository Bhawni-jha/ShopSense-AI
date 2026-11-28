
import joblib
import numpy as np

data = joblib.load("models/product_recommendation.pkl")

product_codes = data["product_codes"]
product_names = data["product_names"]
similarity_matrix = data["similarity_matrix"]


def recommend_products(product_code, top_n=5):

    if product_code not in product_codes:
        print("Product not found!")
        return

    product_index = product_codes.index(product_code)

    similarity_scores = similarity_matrix[product_index]

    similar_indices = np.argsort(similarity_scores)[::-1]

    similar_indices = [
        index for index in similar_indices
        if index != product_index
    ]

    print("\nRecommended Products:\n")

    for index in similar_indices[:top_n]:

        code = product_codes[index]
        name = product_names.get(code, "Unknown Product")
        score = similarity_scores[index]

        print("Product Code:", code)
        print("Product Name:", name)
        print("Similarity Score:", round(score, 4))
        print("-----------------------------")


if __name__ == "__main__":

    test_product = product_codes[0]

    print("Selected Product:")
    print(product_names.get(test_product, "Unknown Product"))

    recommend_products(test_product)
