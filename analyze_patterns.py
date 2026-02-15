import pandas as pd
from collections import Counter

# Read the audit file - these are all FAMILY transactions
audit_df = pd.read_excel("/Users/massimilianomanzini/Downloads/Family share Jun 24 - Dec 24.xlsx")

print("=== FAMILY TRANSACTION PATTERNS ===")
print(f"\nTotal family transactions in audit: {len(audit_df)}")
print(f"Total family amount: €{audit_df['Amount'].sum():.2f}")

# Analyze beneficiaries
print("\n=== TOP BENEFICIARIES (Family) ===")
beneficiary_counts = audit_df['Beneficiary'].value_counts()
print(beneficiary_counts.head(20))

# Analyze amounts
print("\n=== AMOUNT STATISTICS (Family) ===")
print(audit_df['Amount'].describe())

# Look for unique beneficiaries (case-insensitive)
unique_beneficiaries = set([str(b).strip().lower() for b in audit_df['Beneficiary'].dropna()])
print(f"\n=== UNIQUE BENEFICIARIES ({len(unique_beneficiaries)}) ===")
print(sorted(unique_beneficiaries))

# Now let's see how bank transfers look
bank_df = pd.read_excel("/Users/massimilianomanzini/Downloads/Bank transfers.xls")
print("\n\n=== SAMPLE BANK TRANSFER DESCRIPTIONS ===")
for i in range(min(20, len(bank_df))):
    desc = bank_df.iloc[i]['description']
    amount = bank_df.iloc[i]['amount']
    print(f"{amount:8.2f} | {desc[:150]}")
