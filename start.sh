#!/bin/bash

# Family Expense Tracker - Quick Start Script

echo "============================================"
echo "  Family Expense Tracker"
echo "============================================"
echo ""

# Navigate to project directory
cd "/Users/massimilianomanzini/Documents/Bank Transactions"

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Check if model exists
if [ ! -f "models/classifier_model.pkl" ]; then
    echo ""
    echo "No model found. Training initial model..."
    python ml_classifier.py
    echo ""
fi

# Start Flask server
echo ""
echo "Starting Flask API server on http://127.0.0.1:8000"
echo ""
echo "Next steps:"
echo "  1. Open index.html in your web browser"
echo "  2. Upload your bank transaction file (.xls or .xlsx)"
echo "  3. Review and correct classifications"
echo "  4. Export family transactions as CSV"
echo ""
echo "Press Ctrl+C to stop the server"
echo "============================================"
echo ""

python app.py
