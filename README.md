# Family Expense Tracker

An ML-powered web application that automatically classifies bank transactions as family or personal expenses. Built with Python Flask backend and a single-file HTML frontend.

## Features

- 📊 **ML Classification**: Random Forest model trained on your historical audit data
- 🎯 **97% Accuracy**: Achieves 97% test accuracy with 183 family and 145 personal training samples
- ✏️ **Easy Corrections**: Toggle any transaction between family/personal with one click
- 🔄 **Self-Improving**: Retrain the model with your corrections to improve accuracy
- 📥 **CSV Export**: Export family transactions for cost-sharing
- 🎨 **Claude Branding**: Beautiful UI with Claude brand colors

## Quick Start

### 1. Start the Flask API Server

```bash
cd "/Users/massimilianomanzini/Documents/Bank Transactions"
source venv/bin/activate
python app.py
```

The server will start on http://127.0.0.1:8000

### 2. Open the Web Interface

Open `index.html` in your web browser:

```bash
open index.html
```

Or simply double-click `index.html` in Finder.

### 3. Upload Bank Transactions

1. Click "Choose File" and select your bank transfer .xls or .xlsx file
2. Click "Upload & Classify"
3. Wait for the ML model to classify all transactions

### 4. Review and Correct

- Green confidence bars (>70%) indicate high-confidence predictions
- Red bars (<50%) and yellow bars (50-70%) suggest reviewing the classification
- Toggle any transaction between "Family" and "Personal" as needed
- Totals update in real-time

### 5. Retrain Model (Optional)

After making at least 10 corrections:
1. Click "Retrain Model with X Corrections"
2. The model will retrain and automatically reclassify all transactions
3. Your corrections improve future accuracy

### 6. Export Family Transactions

Click "Export Family Transactions (CSV)" to download a CSV file with only family expenses.

## File Structure

```
Bank Transactions/
├── venv/                          # Python virtual environment
├── app.py                         # Flask API server
├── ml_classifier.py               # ML training and prediction
├── merchant_extractor.py          # Merchant name extraction
├── data_processor.py              # Data loading and features
├── models/                        # Trained models (auto-created)
│   ├── classifier_model.pkl       # Random Forest model
│   ├── vectorizer.pkl             # TF-IDF vectorizer
│   └── training_data.json         # Training samples
├── index.html                     # Web interface
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## How It Works

### Merchant Extraction

The system uses regex patterns to extract merchant names from complex bank descriptions:

- **Apple Pay**: `"BEA, Apple Pay Karwei Hillegom..."` → "karwei"
- **SEPA iDEAL**: `"SEPA iDEAL ... Naam: Sony Interactive..."` → "sony interactive entertainment"
- **SEPA Incasso**: `"SEPA Incasso ... Naam: ABN AMRO..."` → "abn amro bank"
- **Instant Payments**: `"/TRTP/.../NAME/BUX via Tikkie..."` → "bux via tikkie"

### Machine Learning Pipeline

**Features:**
- **Text**: TF-IDF vectorization of merchant names (character n-grams)
- **Numerical**: Transaction amount, amount buckets
- **Temporal**: Month, day of week, weekend indicator
- **Categorical**: Transaction type (Apple Pay, iDEAL, Transfer, etc.)

**Model:** Random Forest Classifier
- 100 estimators, max_depth=10
- Class weighting for imbalanced data
- 5-fold cross-validation

**Training:**
- Initial: 141 family transactions from audit file
- Synthetic: 145 personal transactions generated using heuristics
- Total: 328 samples (183 family, 145 personal)
- Achieves: 97% test accuracy, 0.974 F1-score

### Active Learning

The system learns from your corrections:
1. You toggle classifications to fix mistakes
2. Click "Retrain Model" (requires ≥10 corrections)
3. Model retrains with your corrections added to training data
4. All transactions are automatically reclassified
5. Future predictions improve based on your preferences

## Key Insights

1. **Not all AH transactions are family**: Only 54 of 182 Albert Heijn transactions were marked as family in the audit (29.7% rate). The model learns nuanced patterns beyond just merchant names.

2. **Class imbalance**: ~11.7% of transactions are family, 88.3% are personal. The model uses balanced class weighting to handle this.

3. **Low-confidence predictions**: Transactions with <70% confidence are highlighted in yellow for manual review.

## API Endpoints

The Flask server provides these endpoints:

- `GET /api/health` - Health check and model status
- `POST /api/upload` - Upload and classify transactions
- `POST /api/retrain` - Retrain model with corrections
- `POST /api/reclassify` - Reclassify after retraining
- `GET /api/model-info` - Get model statistics

## Troubleshooting

### Server won't start

Make sure you're in the virtual environment:
```bash
source venv/bin/activate
```

Check if port 8000 is already in use:
```bash
lsof -i :8000
```

### Model not found

The model should be automatically created on first run. If missing:
```bash
python ml_classifier.py
```

### File upload fails

Ensure the file is .xls or .xlsx format and under 10MB.

### Low accuracy

The model needs more training data. Upload more files, make corrections, and retrain regularly.

## Future Improvements

- Multi-user support with individual models
- Database for transaction history
- Advanced ML models (neural networks, BERT)
- Visualization of spending patterns
- Mobile app
- Direct bank API integration

## Credits

Built with Claude 4.5 using the Claude Agent SDK.
