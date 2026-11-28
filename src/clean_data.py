
import pandas as pd

# Load original dataset
df = pd.read_excel("data/raw/online_retail.xlsx")

print("Original Dataset Shape:", df.shape)

# Remove duplicate records
df = df.drop_duplicates()

# Remove records with missing CustomerID
df = df.dropna(subset=["CustomerID"])

# Remove records with missing Description
df = df.dropna(subset=["Description"])

# Remove invalid quantities
df = df[df["Quantity"] > 0]

# Remove invalid and zero prices
df = df[df["UnitPrice"] > 0]

# Convert CustomerID into integer
df["CustomerID"] = df["CustomerID"].astype(int)

# Create TotalAmount column
df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

# Save cleaned dataset
df.to_csv(
    "data/processed/cleaned_retail.csv",
    index=False
)

print("\nCleaning Completed!")

print("Cleaned Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nFirst 5 Cleaned Records:")
print(df.head())

print("\nCleaned data saved successfully!")
