"""
Merchant name extraction from bank transaction descriptions.
Handles various formats: Apple Pay, SEPA, iDEAL, Instant Payments, etc.
"""

import re
import pandas as pd


def extract_merchant_name(description):
    """
    Extract merchant name from complex bank description.

    Args:
        description: Bank transaction description string

    Returns:
        tuple: (merchant_name, transaction_type)
    """
    if pd.isna(description):
        return ("Unknown", "Unknown")

    desc = str(description).strip()

    # Pattern 1: Apple Pay transactions
    # Example: "BEA, Apple Pay   Karwei Hillegom,PAS523   NR:HT7701..."
    apple_pay_match = re.search(r'Apple Pay\s+(.*?),PAS\d+', desc, re.IGNORECASE)
    if apple_pay_match:
        merchant = apple_pay_match.group(1).strip()
        return (clean_merchant_name(merchant), "Apple Pay")

    # Pattern 2: Direct card payment (BEA without Apple Pay)
    # Example: "BEA,   Albert Heijn 1533,PAS523..."
    bea_match = re.search(r'BEA,\s+(.*?),PAS\d+', desc, re.IGNORECASE)
    if bea_match:
        merchant = bea_match.group(1).strip()
        return (clean_merchant_name(merchant), "Card Payment")

    # Pattern 3: Wero/Tikkie instant payments
    # Example: "/TRTP/iDEAL/Wero/IBAN/NL05.../NAME/BUX via Tikkie Zakelijk/REMI/..."
    if '/TRTP/' in desc and '/NAME/' in desc:
        name_match = re.search(r'/NAME/(.*?)(?:/|$)', desc)
        if name_match:
            merchant = name_match.group(1).strip()
            return (clean_merchant_name(merchant), "Instant Payment")

    # Pattern 4: SEPA transactions with "Naam:" field
    # Example: "SEPA iDEAL   IBAN: NL04...   Naam: Sony Interactive..."
    naam_match = re.search(r'Naam:\s+(.*?)(?:\s{2,}|$)', desc)
    if naam_match:
        merchant = naam_match.group(1).strip()

        # Determine SEPA type
        if 'iDEAL' in desc:
            tx_type = "iDEAL"
        elif 'Incasso' in desc:
            tx_type = "Direct Debit"
        elif 'Overboeking' in desc:
            tx_type = "Transfer"
        else:
            tx_type = "SEPA"

        return (clean_merchant_name(merchant), tx_type)

    # Fallback: return first 50 chars as merchant name
    return (desc[:50].strip(), "Other")


def clean_merchant_name(merchant):
    """
    Normalize merchant name for better matching.

    Args:
        merchant: Raw merchant name string

    Returns:
        str: Cleaned and normalized merchant name
    """
    # Remove extra whitespace
    merchant = ' '.join(merchant.split())

    # Remove location suffixes (numbers at end)
    # "Albert Heijn 1533" -> "Albert Heijn"
    merchant = re.sub(r'\s+\d+$', '', merchant)

    # Normalize case
    merchant = merchant.lower()

    # Remove common business suffixes
    suffixes = ['b.v.', 'bv', 'n.v.', 'nv', 'b.v', 'n.v', 'limited', 'ltd']
    for suffix in suffixes:
        if merchant.endswith(suffix):
            merchant = merchant[:-len(suffix)].strip()

    # Standardize common merchant variations
    replacements = {
        'albert heijn': 'ah',
        'etos': 'etos',
        'shell': 'shell',
        'gamma': 'gamma',
        'karwei': 'karwei',
        'ikea': 'ikea',
        'hema': 'hema',
        'kruidvat': 'kruidvat',
        'action': 'action',
    }

    for original, replacement in replacements.items():
        if original in merchant:
            return replacement

    return merchant.strip()


def extract_merchant_features(description):
    """
    Extract both merchant name and transaction type features.

    Args:
        description: Bank transaction description string

    Returns:
        dict: Features including merchant, type, and is_transfer flag
    """
    merchant, tx_type = extract_merchant_name(description)

    # Additional features
    is_transfer = tx_type in ["Transfer", "Instant Payment"]
    is_direct_debit = tx_type == "Direct Debit"
    is_pos = tx_type in ["Apple Pay", "Card Payment"]

    return {
        'merchant': merchant,
        'transaction_type': tx_type,
        'is_transfer': is_transfer,
        'is_direct_debit': is_direct_debit,
        'is_pos': is_pos,
    }


if __name__ == "__main__":
    # Test extraction patterns
    test_cases = [
        "BEA, Apple Pay                   Karwei Hillegom,PAS523          NR:HT7701, 31.08.24/09:36        HILLEGOM",
        "BEA, Apple Pay                   Albert Heijn 1533,PAS523        NR:9JV2GZ, 02.09.24/18:23        HILLEGOM",
        "SEPA iDEAL                       IBAN: NL04ADYB2017400157        BIC: ADYBNL2A                    Naam: Sony Interactive Entertainment Europe Limited",
        "SEPA Incasso algemeen doorlopend Incassant: NL98ZZZ343342590000  Naam: ABN AMRO BANK NV           Machtiging: ST11107003501340001",
        "SEPA Overboeking                 IBAN: NL16ABNA0877951055        BIC: ABNANL2A                    Naam: MA MANZINI",
        "/TRTP/iDEAL/Wero/IBAN/NL05ABNA0811086631/BIC/ABNANL2A/NAME/BUX via Tikkie Zakelijk/REMI/001165679216",
    ]

    print("=== MERCHANT EXTRACTION TESTS ===\n")
    for desc in test_cases:
        merchant, tx_type = extract_merchant_name(desc)
        print(f"Type: {tx_type:20} | Merchant: {merchant}")
        print(f"  Description: {desc[:80]}...")
        print()
