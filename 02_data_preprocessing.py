# ==============================
# 📘 DATA PREPROCESSING SCRIPT
# ==============================

import os
import glob
import pandas as pd

# --- STEP 1: Locate dataset automatically ---
data_folder = r"C:\Users\S.n.umamahesh\Downloads\ba_project_final\data"

# Look for any file starting with 'NFHS' and ending with .xls or .xlsx
files = glob.glob(os.path.join(data_folder, "NFHS*.xls*"))

if not files:
    raise FileNotFoundError(f"❌ No NFHS dataset found in folder: {data_folder}\nPlease check the file name.")
else:
    file_path = files[0]
    print(f"📂 Using dataset file: {file_path}")

# --- STEP 2: Read the Excel file safely ---
try:
    df = pd.read_excel(file_path, engine="openpyxl")
except Exception:
    df = pd.read_excel(file_path)  # fallback for .xls
print("\n✅ Data loaded successfully!")

# --- STEP 3: Basic structure info ---
print("\n🔹 Data Overview:")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n🔹 Column Names:")
print(df.columns.tolist())

print("\n🔹 Data Types:")
print(df.dtypes)

# --- STEP 4: Missing value check ---
print("\n🔹 Missing Values per Column:")
print(df.isnull().sum())

# --- STEP 5: Summary statistics ---
print("\n🔹 Summary Statistics:")
print(df.describe(include="all").transpose())

# --- STEP 6: Quick peek at data ---
print("\n🔹 First 5 Rows of Data:")
print(df.head())

# --- STEP 7: Save cleaned version (optional) ---
cleaned_path = os.path.join(data_folder, "NFHS5_cleaned_preview.csv")
df.to_csv(cleaned_path, index=False)
print(f"\n💾 Cleaned preview saved to: {cleaned_path}")
