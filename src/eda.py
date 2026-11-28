
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_retail.csv")

# Convert InvoiceDate into datetime
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Set graph style
sns.set_theme(style="whitegrid")

# 1. Top 10 Best-Selling Products
top_products = (
    df.groupby("Description")["Quantity"]
    .sum()
    .nlargest(10)
)

plt.figure(figsize=(12, 6))
top_products.sort_values().plot(kind="barh")
plt.title("Top 10 Best-Selling Products")
plt.xlabel("Quantity Sold")
plt.ylabel("Product")
plt.tight_layout()
plt.savefig("outputs/top_products.png")
plt.close()

# 2. Top 10 Countries by Revenue
country_revenue = (
    df.groupby("Country")["TotalAmount"]
    .sum()
    .nlargest(10)
)

plt.figure(figsize=(12, 6))
country_revenue.sort_values().plot(kind="barh")
plt.title("Top 10 Countries by Revenue")
plt.xlabel("Revenue")
plt.ylabel("Country")
plt.tight_layout()
plt.savefig("outputs/country_revenue.png")
plt.close()

# 3. Monthly Revenue Analysis
df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

monthly_revenue = (
    df.groupby("Month")["TotalAmount"]
    .sum()
)

plt.figure(figsize=(12, 6))
monthly_revenue.plot(kind="line", marker="o")
plt.title("Monthly Revenue Analysis")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/monthly_revenue.png")
plt.close()

# 4. Top 10 Customers by Spending
customer_spending = (
    df.groupby("CustomerID")["TotalAmount"]
    .sum()
    .nlargest(10)
)

plt.figure(figsize=(12, 6))
customer_spending.sort_values().plot(kind="barh")
plt.title("Top 10 Customers by Spending")
plt.xlabel("Total Spending")
plt.ylabel("Customer ID")
plt.tight_layout()
plt.savefig("outputs/top_customers.png")
plt.close()

# 5. Customer Spending Distribution
customer_total = (
    df.groupby("CustomerID")["TotalAmount"]
    .sum()
)

plt.figure(figsize=(12, 6))
sns.histplot(customer_total, bins=30, kde=True)
plt.title("Customer Spending Distribution")
plt.xlabel("Total Spending")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("outputs/spending_distribution.png")
plt.close()

# 6. Top 10 Products by Quantity Sold
product_quantity = (
    df.groupby("Description")["Quantity"]
    .sum()
    .nlargest(10)
)

plt.figure(figsize=(12, 6))
sns.barplot(
    x=product_quantity.values,
    y=product_quantity.index
)
plt.title("Top 10 Products by Quantity Sold")
plt.xlabel("Quantity")
plt.ylabel("Product")
plt.tight_layout()
plt.savefig("outputs/product_quantity.png")
plt.close()

print("EDA completed successfully!")

print("\nTop 10 Products:")
print(top_products)

print("\nTop 10 Countries by Revenue:")
print(country_revenue)

print("\nTop 10 Customers:")
print(customer_spending)

print("\nAll graphs saved in outputs folder!")
