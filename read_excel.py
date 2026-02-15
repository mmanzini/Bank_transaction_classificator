import pandas as pd
import sys
import json

# Read the Google Sheets audit file
audit_df = pd.read_excel("/Users/massimilianomanzini/Downloads/Family share Jun 24 - Dec 24.xlsx")
print("=== AUDIT FILE (Family share Jun 24 - Dec 24.xlsx) ===")
print(f"Shape: {audit_df.shape}")
print(f"\nColumn names:\n{list(audit_df.columns)}")
print(f"\nFirst 10 rows:\n{audit_df.head(10).to_string()}")
print(f"\nData types:\n{audit_df.dtypes}")

print("\n\n=== BANK TRANSFERS FILE ===")
# Read the bank transfers file
bank_df = pd.read_excel("/Users/massimilianomanzini/Downloads/Bank transfers.xls")
print(f"Shape: {bank_df.shape}")
print(f"\nColumn names:\n{list(bank_df.columns)}")
print(f"\nFirst 10 rows:\n{bank_df.head(10).to_string()}")
print(f"\nData types:\n{bank_df.dtypes}")
print(f"\nLast 5 rows:\n{bank_df.tail(5).to_string()}")
