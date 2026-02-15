#!/usr/bin/env python3
"""
Extract credit card transactions from ICS PDF statements and compile to XLS format.

This script processes monthly credit card PDF statements and outputs a single XLS file
matching the Bank transfers.xls template structure for use with the Family Expense Tracker app.
"""

import pdfplumber
import xlwt
import re
import glob
import os
from datetime import datetime
from typing import List, Dict, Tuple


def extract_month_year_from_filename(pdf_path: str) -> Tuple[int, int]:
    """
    Extract month and year from PDF filename.

    Args:
        pdf_path: Path to PDF file (e.g., '72696030013_2025-01.pdf')

    Returns:
        Tuple of (month, year) as integers
    """
    filename = os.path.basename(pdf_path)
    # Pattern: 72696030013_2025-01.pdf -> extract 2025 and 01
    match = re.search(r'_(\d{4})-(\d{2})\.pdf$', filename)
    if match:
        year = int(match.group(1))
        month = int(match.group(2))
        return month, year
    raise ValueError(f"Could not extract month/year from filename: {filename}")


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text from PDF using pdfplumber.

    Args:
        pdf_path: Path to PDF file

    Returns:
        Extracted text as string
    """
    try:
        with pdfplumber.open(pdf_path) as pdf:
            text = ""
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            return text
    except Exception as e:
        print(f"Error extracting text from {pdf_path}: {e}")
        return ""


def parse_dutch_date(date_str: str, month: int, year: int) -> int:
    """
    Parse Dutch date string to YYYYMMDD integer.

    Args:
        date_str: Date string (e.g., "15 dec." or "01 jan.")
        month: Expected month (1-12) from filename
        year: Expected year (e.g., 2025)

    Returns:
        Date as YYYYMMDD integer
    """
    # Dutch month abbreviations
    dutch_months = {
        'jan': 1, 'feb': 2, 'mrt': 3, 'apr': 4, 'mei': 5, 'jun': 6,
        'jul': 7, 'aug': 8, 'sep': 9, 'okt': 10, 'nov': 11, 'dec': 12
    }

    # Extract day and month abbreviation
    match = re.search(r'(\d{1,2})\s+([a-z]{3})', date_str.lower())
    if match:
        day = int(match.group(1))
        month_abbr = match.group(2)
        parsed_month = dutch_months.get(month_abbr)

        if parsed_month is None:
            print(f"Warning: Unknown month abbreviation '{month_abbr}' in date '{date_str}'")
            return None

        # Handle year boundary: if parsed month doesn't match expected month,
        # it might be from previous/next month (statements can include cross-month transactions)
        # Use the parsed month but validate it's close to expected month
        if abs(parsed_month - month) > 1 and not (month == 1 and parsed_month == 12) and not (month == 12 and parsed_month == 1):
            print(f"Warning: Month mismatch for date '{date_str}' (expected month {month}, got {parsed_month})")

        # Adjust year for December transactions in January statement
        actual_year = year
        if month == 1 and parsed_month == 12:
            actual_year = year - 1

        date_int = actual_year * 10000 + parsed_month * 100 + day
        return date_int

    return None


def parse_amount(amount_str: str) -> float:
    """
    Parse Dutch amount string to float.

    Args:
        amount_str: Amount string (e.g., "€ 52,30" or "14,95 USD 14,74")

    Returns:
        Amount as float (negative for expenses, positive for credits)
    """
    # Remove currency symbols and extra spaces
    amount_str = amount_str.replace('€', '').replace('USD', '').strip()

    # Handle "Bij" (credit) vs "Af" (debit) indicators
    is_credit = 'Bij' in amount_str
    amount_str = amount_str.replace('Bij', '').replace('Af', '').strip()

    # Find the amount pattern: digits with comma or period as decimal
    match = re.search(r'(\d{1,3}(?:[.,]\d{3})*[.,]\d{2})', amount_str)
    if match:
        amount = match.group(1)
        # Replace comma with period for decimal
        amount = amount.replace('.', '').replace(',', '.')
        value = float(amount)

        # Expenses are negative, credits are positive
        return value if is_credit else -value

    return 0.0


def parse_transactions(text: str, month: int, year: int) -> List[Dict]:
    """
    Parse transaction text into structured data.

    Args:
        text: Extracted PDF text
        month: Month number (1-12)
        year: Year (e.g., 2025)

    Returns:
        List of transaction dictionaries
    """
    transactions = []

    # Split text into lines
    lines = text.split('\n')

    # Pattern to identify transaction lines:
    # Date (transaction) Date (booking) Description Amount
    # Example: "09 dec. 10 dec. WORLD VISION ITALIA ON ROMA ITA 20,00 Af"

    transaction_pattern = re.compile(
        r'(\d{1,2}\s+[a-z]{3})\.\s+(\d{1,2}\s+[a-z]{3})\.\s+(.+?)(\d{1,3}(?:[.,]\d{3})*[.,]\d{2}\s+(?:Af|Bij))$',
        re.IGNORECASE
    )

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # Try to match transaction pattern
        match = transaction_pattern.match(line)
        if match:
            trans_date_str = match.group(1)
            book_date_str = match.group(2)
            description = match.group(3).strip()
            amount_str = match.group(4)

            # Check next line for additional info (exchange rate, etc.)
            additional_info = ""
            if i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                # If next line starts with "Wisselkoers" (exchange rate), include it
                if next_line.startswith('Wisselkoers'):
                    additional_info = " " + next_line
                    i += 1  # Skip this line in next iteration

            # Parse date and amount
            trans_date = parse_dutch_date(trans_date_str, month, year)
            amount = parse_amount(amount_str)

            if trans_date and amount != 0.0:
                full_description = description + additional_info

                transaction = {
                    'transactiondate': trans_date,
                    'valuedate': trans_date,  # Use same date for valuedate
                    'amount': amount,
                    'description': full_description
                }
                transactions.append(transaction)

        i += 1

    return transactions


def calculate_balances(transactions: List[Dict], starting_balance: float = 0.0) -> List[Dict]:
    """
    Calculate running balance for each transaction.

    Args:
        transactions: List of transaction dictionaries
        starting_balance: Starting balance (default 0.0)

    Returns:
        Transactions with startsaldo and endsaldo added
    """
    # Sort by date (oldest first)
    transactions.sort(key=lambda x: x['transactiondate'])

    current_balance = starting_balance

    for tx in transactions:
        tx['startsaldo'] = current_balance
        current_balance += tx['amount']
        tx['endsaldo'] = current_balance

    return transactions


def write_to_xls(transactions: List[Dict], output_path: str, account_number: float = 72696030013.0):
    """
    Write transactions to .xls file matching template format.

    Args:
        transactions: List of transaction dictionaries
        output_path: Path to output XLS file
        account_number: Credit card account number
    """
    # Create workbook
    workbook = xlwt.Workbook()
    worksheet = workbook.add_sheet('Sheet0')

    # Write headers (must match template exactly)
    headers = [
        'accountNumber',
        'mutationcode',
        'transactiondate',
        'valuedate',
        'startsaldo',
        'endsaldo',
        'amount',
        'description'
    ]

    for col_idx, header in enumerate(headers):
        worksheet.write(0, col_idx, header)

    # Write data rows
    for row_idx, tx in enumerate(transactions, start=1):
        worksheet.write(row_idx, 0, account_number)  # accountNumber
        worksheet.write(row_idx, 1, 'EUR')  # mutationcode
        worksheet.write(row_idx, 2, tx['transactiondate'])  # transactiondate (int)
        worksheet.write(row_idx, 3, tx['valuedate'])  # valuedate (int)
        worksheet.write(row_idx, 4, tx['startsaldo'])  # startsaldo (float)
        worksheet.write(row_idx, 5, tx['endsaldo'])  # endsaldo (float)
        worksheet.write(row_idx, 6, tx['amount'])  # amount (float)
        worksheet.write(row_idx, 7, tx['description'])  # description (string)

    # Save workbook
    workbook.save(output_path)


def main():
    """Main execution flow."""
    print("=" * 80)
    print("Credit Card PDF Transaction Extractor")
    print("=" * 80)
    print()

    # Find all PDF files
    pdf_pattern = '/Users/massimilianomanzini/Downloads/72696030013_2025-*.pdf'
    pdf_files = sorted(glob.glob(pdf_pattern))

    if not pdf_files:
        print(f"ERROR: No PDF files found matching pattern: {pdf_pattern}")
        return

    print(f"Found {len(pdf_files)} PDF files to process")
    print()

    # Extract transactions from each PDF
    all_transactions = []
    failed_files = []

    for pdf_path in pdf_files:
        try:
            filename = os.path.basename(pdf_path)
            month, year = extract_month_year_from_filename(pdf_path)

            # Dutch month names for display
            month_names = ['jan', 'feb', 'mrt', 'apr', 'mei', 'jun',
                          'jul', 'aug', 'sep', 'okt', 'nov', 'dec']
            month_name = month_names[month - 1] if 1 <= month <= 12 else str(month)

            print(f"Processing: {filename} ({month_name.capitalize()} {year})...")

            # Extract text
            text = extract_text_from_pdf(pdf_path)
            if not text:
                print(f"  WARNING: No text extracted from {filename}")
                failed_files.append((filename, "No text extracted"))
                continue

            # Parse transactions
            transactions = parse_transactions(text, month, year)
            print(f"  Extracted {len(transactions)} transactions")

            all_transactions.extend(transactions)

        except Exception as e:
            print(f"  ERROR: Failed to process {filename}: {e}")
            failed_files.append((filename, str(e)))

    print()
    print(f"Total transactions extracted: {len(all_transactions)}")

    if not all_transactions:
        print("ERROR: No transactions were extracted from any PDF files")
        return

    # Calculate balances
    print("Calculating running balances...")
    all_transactions = calculate_balances(all_transactions)

    # Write to XLS
    output_path = '/Users/massimilianomanzini/Documents/Bank Transactions/credit_card_transactions_2025.xls'
    print(f"Writing to XLS: {output_path}")
    write_to_xls(all_transactions, output_path)

    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Successfully extracted: {len(all_transactions)} transactions")
    print(f"Output file: {output_path}")

    if failed_files:
        print(f"\nFailed files ({len(failed_files)}):")
        for filename, error in failed_files:
            print(f"  - {filename}: {error}")

    print()
    print("Next steps:")
    print("1. Open the Family Expense Tracker web app")
    print("2. Upload the generated XLS file")
    print("3. Verify transactions appear correctly")
    print("4. Classify and train the ML model")
    print()


if __name__ == '__main__':
    main()
