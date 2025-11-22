# ============================================================
# Project: NFHS-5 Business Analytics Project
# Step 1: Data Overview and Basic Exploration
# ============================================================

# Import required libraries
import pandas as pd
import os

# ------------------------------------------------------------
# Step 1: Define file path safely
# ------------------------------------------------------------
# Automatically detect dataset in ../data relative to this script
base_dir = os.path.dirname(os.path.abspath(__file__))
data_folder = os.path.join(base_dir, "../data")
data_folder = os.path.normpath(data_folder)

# Find the first Excel file in the data folder
file_name = None
for f in os.listdir(data_folder):
    if f.endswith(".xls") or f.endswith(".xlsx"):
        file_name = f
        break

if not file_name:
    raise FileNotFoundError("⚠️ No Excel file found in the 'data' folder!")

file_path = os.path.join(data_folder, file_name)
print(f"📂 Loaded file: {file_name}")

# ------------------------------------------------------------
# Step 2: Read the dataset (requires xlrd for .xls files)
# ------------------------------------------------------------
try:
    df = pd.read_excel(file_path, engine='xlrd')  # explicitly specify engine
except Exception as e:
    raise Exception(f"Error reading Excel file: {e}")

# ------------------------------------------------------------
# Step 3: Basic information
# ------------------------------------------------------------
print("\n--- Dataset Shape ---")
print(df.shape)

print("\n--- Column Names ---")
print(df.columns.tolist())

print("\n--- Data Types ---")
print(df.dtypes)

# ------------------------------------------------------------
# Step 4: Quick look at data
# ------------------------------------------------------------
print("\n--- First 5 Rows ---")
print(df.head())

# ------------------------------------------------------------
# Step 5: Summary statistics
# ------------------------------------------------------------
print("\n--- Summary Statistics ---")
print(df.describe(include='all'))


# ------------------------------------------------------------
# Step 6: Missing values
# ------------------------------------------------------------
print("\n--- Missing Values per Column ---")
print(df.isnull().sum())

print("\n✅ Data overview completed successfully.")
