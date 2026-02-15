import pandas as pd

# Read bank transfers
bank_df = pd.read_excel("/Users/massimilianomanzini/Downloads/Bank transfers.xls")

print("=== SAMPLE TRANSACTIONS FOR PLAN VALIDATION ===\n")

# Show diverse transaction types
print("1. APPLE PAY TRANSACTION (Karwei - likely family):")
sample = bank_df[bank_df['description'].str.contains('Karwei', na=False)].iloc[0]
print(f"   Date: {sample['transactiondate']}")
print(f"   Amount: €{sample['amount']:.2f}")
print(f"   Description: {sample['description'][:200]}\n")

print("2. ALBERT HEIJN TRANSACTION (AH - likely family):")
sample = bank_df[bank_df['description'].str.contains('Albert Heijn|ALBERT HEIJN', na=False)].iloc[0]
print(f"   Date: {sample['transactiondate']}")
print(f"   Amount: €{sample['amount']:.2f}")
print(f"   Description: {sample['description'][:200]}\n")

print("3. SEPA iDEAL TRANSACTION:")
sample = bank_df[bank_df['description'].str.contains('iDEAL', na=False)].iloc[0]
print(f"   Date: {sample['transactiondate']}")
print(f"   Amount: €{sample['amount']:.2f}")
print(f"   Description: {sample['description'][:200]}\n")

print("4. SEPA INCASSO (Direct Debit):")
sample = bank_df[bank_df['description'].str.contains('Incasso', na=False)].iloc[0]
print(f"   Date: {sample['transactiondate']}")
print(f"   Amount: €{sample['amount']:.2f}")
print(f"   Description: {sample['description'][:200]}\n")

print("5. TRANSFER (could be personal):")
sample = bank_df[bank_df['description'].str.contains('Overboeking', na=False)].iloc[0]
print(f"   Date: {sample['transactiondate']}")
print(f"   Amount: €{sample['amount']:.2f}")
print(f"   Description: {sample['description'][:200]}\n")

# Check date format
print("6. DATE FORMAT CHECK:")
print(f"   Sample dates: {bank_df['transactiondate'].head().tolist()}")
print(f"   Data type: {bank_df['transactiondate'].dtype}")

