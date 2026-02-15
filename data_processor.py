"""
Data loading and feature engineering for bank transactions.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from merchant_extractor import extract_merchant_features
import os


class DataProcessor:
    """Handles loading and processing of audit and bank transfer data."""

    def __init__(self, audit_file_path=None):
        """
        Initialize DataProcessor.

        Args:
            audit_file_path: Path to audit Excel file (optional)
        """
        self.audit_file_path = audit_file_path or "/Users/massimilianomanzini/Downloads/Family share Jun 24 - Dec 24.xlsx"

    def load_audit_data(self):
        """
        Load audit file containing family transactions.

        Returns:
            DataFrame: Audit data with family transactions
        """
        try:
            df = pd.read_excel(self.audit_file_path)
            print(f"Loaded {len(df)} family transactions from audit file")
            return df
        except FileNotFoundError:
            print(f"Warning: Audit file not found at {self.audit_file_path}")
            return pd.DataFrame()

    def load_bank_transfers(self, file_path):
        """
        Load bank transfer file.

        Args:
            file_path: Path to bank transfer Excel file (.xls or .xlsx)

        Returns:
            DataFrame: Bank transactions with parsed dates
        """
        # Determine file extension
        _, ext = os.path.splitext(file_path)

        if ext.lower() == '.xls':
            df = pd.read_excel(file_path, engine='xlrd')
        else:
            df = pd.read_excel(file_path, engine='openpyxl')

        # Parse date from integer format (YYYYMMDD)
        if 'transactiondate' in df.columns:
            df['date'] = pd.to_datetime(df['transactiondate'], format='%Y%m%d', errors='coerce')

        print(f"Loaded {len(df)} bank transactions")
        return df

    def extract_features(self, row):
        """
        Extract features from a transaction row.

        Args:
            row: DataFrame row with transaction data

        Returns:
            dict: Feature dictionary
        """
        # Extract merchant features
        merchant_features = extract_merchant_features(row.get('description', ''))

        # Amount features
        amount = abs(float(row.get('amount', 0)))
        amount_bucket = self._get_amount_bucket(amount)

        # Temporal features
        if 'date' in row and pd.notna(row['date']):
            month = row['date'].month
            day_of_week = row['date'].dayofweek  # 0=Monday, 6=Sunday
            is_weekend = day_of_week >= 5
        else:
            month = 0
            day_of_week = 0
            is_weekend = False

        # Combine all features
        features = {
            'merchant': merchant_features['merchant'],
            'transaction_type': merchant_features['transaction_type'],
            'is_transfer': merchant_features['is_transfer'],
            'is_direct_debit': merchant_features['is_direct_debit'],
            'is_pos': merchant_features['is_pos'],
            'amount': amount,
            'amount_bucket': amount_bucket,
            'month': month,
            'day_of_week': day_of_week,
            'is_weekend': is_weekend,
        }

        return features

    def _get_amount_bucket(self, amount):
        """
        Categorize transaction amount into buckets.

        Args:
            amount: Transaction amount (absolute value)

        Returns:
            str: Amount bucket category
        """
        if amount < 20:
            return '0-20'
        elif amount < 50:
            return '20-50'
        elif amount < 100:
            return '50-100'
        elif amount < 500:
            return '100-500'
        else:
            return '500+'

    def create_synthetic_negatives(self, bank_df, num_samples=300):
        """
        Generate synthetic "personal" transaction samples using heuristics.

        Args:
            bank_df: DataFrame with all bank transactions
            num_samples: Target number of synthetic samples

        Returns:
            list: List of feature dicts for personal transactions
        """
        synthetic_samples = []

        # Heuristic 1: SEPA transfers to individuals (names without merchant keywords)
        transfer_mask = bank_df['description'].str.contains('Overboeking', na=False)
        transfers = bank_df[transfer_mask]

        merchant_keywords = ['bv', 'nv', 'bank', 'limited', 'ltd', 'store', 'shop']

        for _, row in transfers.iterrows():
            merchant_features = extract_merchant_features(row['description'])
            merchant = merchant_features['merchant'].lower()

            # Check if merchant name looks like a person (no business keywords)
            is_person = not any(keyword in merchant for keyword in merchant_keywords)

            if is_person and len(synthetic_samples) < num_samples // 3:
                features = self.extract_features(row)
                features['class'] = 'personal'
                features['source'] = 'synthetic_transfer'
                synthetic_samples.append(features)

        # Heuristic 2: Gaming/entertainment purchases
        gaming_keywords = ['sony interactive', 'playstation', 'xbox', 'nintendo', 'steam', 'epic games']

        for _, row in bank_df.iterrows():
            desc = str(row.get('description', '')).lower()

            if any(keyword in desc for keyword in gaming_keywords) and len(synthetic_samples) < num_samples // 2:
                features = self.extract_features(row)
                features['class'] = 'personal'
                features['source'] = 'synthetic_gaming'
                synthetic_samples.append(features)

        # Heuristic 3: Small bar/restaurant purchases (<€15)
        restaurant_keywords = ['bar', 'cafe', 'restaurant', 'snack', 'kiosk', 'coffee']

        for _, row in bank_df.iterrows():
            desc = str(row.get('description', '')).lower()
            amount = abs(float(row.get('amount', 0)))

            if any(keyword in desc for keyword in restaurant_keywords) and amount < 15 and len(synthetic_samples) < num_samples * 0.7:
                features = self.extract_features(row)
                features['class'] = 'personal'
                features['source'] = 'synthetic_restaurant'
                synthetic_samples.append(features)

        # Heuristic 4: Bank fees and mortgage payments
        bank_keywords = ['abn amro bank', 'ing bank', 'rabobank', 'hypotheek', 'mortgage']

        for _, row in bank_df.iterrows():
            desc = str(row.get('description', '')).lower()

            if any(keyword in desc for keyword in bank_keywords) and 'incasso' in desc and len(synthetic_samples) < num_samples:
                features = self.extract_features(row)
                features['class'] = 'personal'
                features['source'] = 'synthetic_bank'
                synthetic_samples.append(features)

        print(f"Generated {len(synthetic_samples)} synthetic personal transaction samples")
        return synthetic_samples

    def prepare_training_data(self, audit_df, bank_df):
        """
        Prepare training data from audit file and synthetic negatives.

        Args:
            audit_df: DataFrame with family transactions from audit
            bank_df: DataFrame with all bank transactions

        Returns:
            list: List of feature dicts with 'class' label
        """
        training_samples = []

        # Process audit data (all are family transactions)
        for _, row in audit_df.iterrows():
            # Match audit transaction to bank transaction by amount and beneficiary
            beneficiary = str(row.get('Beneficiary', '')).lower()
            amount_val = row.get('Amount', 0)
            if pd.isna(amount_val):
                continue
            amount_audit = abs(float(amount_val))

            # Find matching bank transactions
            matches = bank_df[
                (bank_df['amount'].abs() >= amount_audit - 1) &
                (bank_df['amount'].abs() <= amount_audit + 1)
            ]

            for _, bank_row in matches.head(1).iterrows():  # Take first match
                merchant_features = extract_merchant_features(bank_row['description'])

                # Check if merchant name matches beneficiary
                if beneficiary in merchant_features['merchant'] or merchant_features['merchant'] in beneficiary:
                    features = self.extract_features(bank_row)
                    features['class'] = 'family'
                    features['source'] = 'audit'
                    training_samples.append(features)
                    break

        # If we didn't get enough matches, use audit data directly
        if len(training_samples) < len(audit_df) * 0.5:
            print(f"Warning: Only matched {len(training_samples)} of {len(audit_df)} audit transactions")
            print("Using audit beneficiaries directly as features")

            for _, row in audit_df.iterrows():
                amount_val = row.get('Amount', 0)
                if pd.isna(amount_val):
                    continue
                amount = abs(float(amount_val))

                features = {
                    'merchant': str(row.get('Beneficiary', 'unknown')).lower(),
                    'transaction_type': 'Unknown',
                    'is_transfer': False,
                    'is_direct_debit': False,
                    'is_pos': True,
                    'amount': amount,
                    'amount_bucket': self._get_amount_bucket(amount),
                    'month': 0,
                    'day_of_week': 0,
                    'is_weekend': False,
                    'class': 'family',
                    'source': 'audit_direct'
                }
                training_samples.append(features)

        # Add synthetic negative samples
        synthetic_samples = self.create_synthetic_negatives(bank_df, num_samples=min(300, len(training_samples) * 2))
        training_samples.extend(synthetic_samples)

        print(f"Total training samples: {len(training_samples)} ({sum(1 for s in training_samples if s['class'] == 'family')} family, {sum(1 for s in training_samples if s['class'] == 'personal')} personal)")

        return training_samples


if __name__ == "__main__":
    # Test data processing
    processor = DataProcessor()

    # Load audit data
    audit_df = processor.load_audit_data()

    # Load bank transfers
    bank_df = processor.load_bank_transfers("/Users/massimilianomanzini/Downloads/Bank transfers.xls")

    # Test feature extraction on first transaction
    if len(bank_df) > 0:
        features = processor.extract_features(bank_df.iloc[0])
        print("\n=== SAMPLE TRANSACTION FEATURES ===")
        for key, value in features.items():
            print(f"{key:20} : {value}")

    # Prepare training data
    print("\n=== PREPARING TRAINING DATA ===")
    training_data = processor.prepare_training_data(audit_df, bank_df)
    print(f"\nTraining data ready: {len(training_data)} samples")
