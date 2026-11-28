
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_retail.csv")

# Convert InvoiceDate to datetime
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Set reference date
reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

# Calculate RFM values
rfm = df.groupby("CustomerID").agg({
    "InvoiceDate": lambda x: (reference_date - x.max()).days,
    "InvoiceNo": "nunique",
    "TotalAmount": "sum"
})

# Rename columns
rfm.rename(columns={
    "InvoiceDate": "Recency",
    "InvoiceNo": "Frequency",
    "TotalAmount": "Monetary"
}, inplace=True)

# Reset index
rfm.reset_index(inplace=True)

# Save RFM dataset
rfm.to_csv("data/processed/rfm_data.csv", index=False)

# Display results
print("RFM Analysis Completed!")

print("\nRFM Dataset Shape:")
print(rfm.shape)

print("\nFirst 10 Customers:")
print(rfm.head(10))

print("\nRFM Statistical Summary:")
print(rfm[["Recency", "Frequency", "Monetary"]].describe())

print("\nRFM Dataset Saved Successfully!")
