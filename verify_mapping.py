import pandas as pd
import re

audit_df = pd.read_excel("/Users/massimilianomanzini/Downloads/Family share Jun 24 - Dec 24.xlsx")
bank_df = pd.read_excel("/Users/massimilianomanzini/Downloads/Bank transfers.xls")

print("=== MAPPING VALIDATION ===\n")

# Check if we can find audit transactions in bank data
print("Looking for AH (Albert Heijn) transactions in audit:")
ah_audit = audit_df[audit_df['Beneficiary'].str.contains('AH', case=False, na=False)]
print(f"AH in audit: {len(ah_audit)} transactions, total: €{ah_audit['Amount'].sum():.2f}\n")

print("Looking for AH in bank transfers:")
ah_bank = bank_df[bank_df['description'].str.contains('Albert Heijn|ALBERT HEIJN', case=False, na=False)]
print(f"AH in bank: {len(ah_bank)} transactions, total: €{ah_bank['amount'].sum():.2f}")
print(f"Sample amounts: {ah_bank['amount'].head(10).tolist()}\n")

print("Looking for Karwei transactions:")
karwei_audit = audit_df[audit_df['Beneficiary'].str.contains('karwei', case=False, na=False)]
print(f"Karwei in audit: {len(karwei_audit)} transactions")

karwei_bank = bank_df[bank_df['description'].str.contains('Karwei|KARWEI', case=False, na=False)]
print(f"Karwei in bank: {len(karwei_bank)} transactions")
print(f"Sample Karwei amounts from bank: {karwei_bank['amount'].head(5).tolist()}\n")

print("=== CHALLENGE: Class Imbalance ===")
print(f"Total bank transactions: {len(bank_df)}")
print(f"Total audit (family) transactions: {len(audit_df)}")
print(f"Estimated family rate: {len(audit_df)/len(bank_df)*100:.1f}%")
print(f"This means ~{len(bank_df) - len(audit_df)} transactions are likely 'personal'")

