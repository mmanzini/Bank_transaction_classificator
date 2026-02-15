"""
Flask API server for Family Expense Tracker.
Provides endpoints for file upload, classification, and model retraining.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import os
import hashlib
import json
from werkzeug.utils import secure_filename
from ml_classifier import MLClassifier
from data_processor import DataProcessor

app = Flask(__name__)
CORS(app)  # Enable CORS for local development

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'xls', 'xlsx'}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Initialize classifier and processor
classifier = MLClassifier()
processor = DataProcessor()

# Load or train initial model
if not classifier.load_model():
    print("No existing model found. Training initial model...")
    try:
        classifier.train_initial_model()
        print("Initial model trained successfully!")
    except Exception as e:
        print(f"Error training initial model: {e}")
        print("Server will start but classification will fail until model is trained")


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def generate_transaction_id(tx_data):
    """
    Generate unique hash ID for transaction.
    Uses: date + amount + merchant + description_prefix

    Args:
        tx_data: Dictionary with date, amount, merchant, description

    Returns:
        str: 16-character hash ID
    """
    date_str = tx_data.get('date', '').strftime('%Y-%m-%d') if pd.notna(tx_data.get('date')) else ''
    amount_str = f"{float(tx_data.get('amount', 0)):.2f}"
    merchant = tx_data.get('merchant', '').lower().strip()
    desc_prefix = str(tx_data.get('description', ''))[:50].lower().strip()

    hash_input = f"{date_str}|{amount_str}|{merchant}|{desc_prefix}"
    tx_id = hashlib.sha256(hash_input.encode('utf-8')).hexdigest()[:16]

    return tx_id


def detect_duplicates(existing_transactions, new_transactions):
    """
    Detect duplicate transactions between existing and new data.

    Criteria: Same date + amount (±€0.01) + merchant

    Args:
        existing_transactions: List of existing transaction dicts
        new_transactions: List of new transaction dicts

    Returns:
        tuple: (unique_new_transactions, duplicate_count)
    """
    # Build lookup index: {(date, merchant): [transactions]}
    existing_index = {}
    for tx in existing_transactions:
        key = (tx['date'], tx['merchant'].lower())
        if key not in existing_index:
            existing_index[key] = []
        existing_index[key].append(tx)

    unique_new = []
    duplicate_count = 0

    for new_tx in new_transactions:
        key = (new_tx['date'], new_tx['merchant'].lower())
        candidates = existing_index.get(key, [])

        is_duplicate = False
        for existing_tx in candidates:
            # Amount tolerance: ±€0.01 for floating point
            amount_diff = abs(existing_tx['amount'] - new_tx['amount'])

            if amount_diff <= 0.01:
                is_duplicate = True
                duplicate_count += 1
                print(f"Duplicate: {new_tx['merchant']} €{new_tx['amount']} on {new_tx['date']}")
                break

        if not is_duplicate:
            unique_new.append(new_tx)

    print(f"Merge: {len(unique_new)} new, {duplicate_count} duplicates")
    return unique_new, duplicate_count


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    model_info = classifier.get_model_info()
    return jsonify({
        'status': 'healthy',
        'model': model_info
    })


@app.route('/api/upload', methods=['POST'])
def upload_file():
    """
    Upload and classify bank transaction file with optional merge.

    Form Data:
        - file: multipart/form-data file
        - merge_mode: 'true' or 'false' (optional, default='false')
        - existing_transactions: JSON string (required if merge_mode=true)
        - existing_corrections: JSON string (optional)

    Returns: JSON with classified transactions (merged or replaced)
    """
    # Check if file is present
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Must be .xls or .xlsx'}), 400

    # Check merge mode
    merge_mode = request.form.get('merge_mode', 'false').lower() == 'true'

    try:
        # Save file temporarily
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Load bank transfers
        bank_df = processor.load_bank_transfers(filepath)

        if len(bank_df) == 0:
            return jsonify({'error': 'File contains no transactions'}), 400

        # Extract features for new transactions
        new_transactions = []
        for idx, row in bank_df.iterrows():
            features = processor.extract_features(row)

            # Add original data for display
            features['index'] = int(idx)
            features['date'] = row['date'].strftime('%Y-%m-%d') if pd.notna(row.get('date')) else ''
            features['amount'] = float(row['amount'])
            features['description'] = str(row['description'])[:200]

            # Generate unique transaction ID
            features['transaction_id'] = generate_transaction_id({
                'date': row.get('date'),
                'amount': row['amount'],
                'merchant': features['merchant'],
                'description': row['description']
            })

            new_transactions.append(features)

        # Classify new transactions
        predictions = classifier.predict(new_transactions)

        # Merge logic
        if merge_mode:
            # Parse existing transactions from request
            existing_transactions_json = request.form.get('existing_transactions', '[]')
            existing_transactions = json.loads(existing_transactions_json)

            # Detect and remove duplicates
            unique_new, duplicate_count = detect_duplicates(existing_transactions, predictions)

            # Merge: existing + unique new
            all_transactions = existing_transactions + unique_new

            # Restore corrections
            existing_corrections_json = request.form.get('existing_corrections', '{}')
            existing_corrections = json.loads(existing_corrections_json)
        else:
            # Replace mode (original behavior)
            all_transactions = predictions
            existing_corrections = {}
            duplicate_count = 0

        # Calculate summary statistics for all transactions
        family_transactions = [t for t in all_transactions if t['predicted_class'] == 'family']
        personal_transactions = [t for t in all_transactions if t['predicted_class'] == 'personal']

        family_total = sum(abs(t['amount']) for t in family_transactions)
        personal_total = sum(abs(t['amount']) for t in personal_transactions)

        # Clean up uploaded file
        os.remove(filepath)

        # Return results
        response_data = {
            'transactions': all_transactions,
            'summary': {
                'total_transactions': len(all_transactions),
                'family_count': len(family_transactions),
                'family_total': round(family_total, 2),
                'personal_count': len(personal_transactions),
                'personal_total': round(personal_total, 2)
            }
        }

        # Add merge metadata
        if merge_mode:
            response_data['merge_info'] = {
                'new_count': len(unique_new),
                'duplicate_count': duplicate_count,
                'total_count': len(all_transactions)
            }
            response_data['restored_corrections'] = existing_corrections

        return jsonify(response_data)

    except Exception as e:
        # Clean up on error
        if os.path.exists(filepath):
            os.remove(filepath)

        return jsonify({'error': f'Error processing file: {str(e)}'}), 500


@app.route('/api/retrain', methods=['POST'])
def retrain_model():
    """
    Retrain model with user corrections.

    Expected: JSON with corrections array
    Returns: New model metrics
    """
    try:
        data = request.get_json()

        if 'corrections' not in data:
            return jsonify({'error': 'Missing corrections data'}), 400

        corrections = data['corrections']

        if len(corrections) < 10:
            return jsonify({'error': 'Need at least 10 corrections to retrain'}), 400

        # Format corrections for retraining
        formatted_corrections = []
        for correction in corrections:
            formatted_corrections.append({
                'features': correction,
                'class': correction['corrected_class']
            })

        # Retrain model
        metrics = classifier.retrain(formatted_corrections)

        return jsonify({
            'status': 'success',
            'message': f'Model retrained with {len(corrections)} corrections',
            'metrics': metrics
        })

    except Exception as e:
        return jsonify({'error': f'Error retraining model: {str(e)}'}), 500


@app.route('/api/reclassify', methods=['POST'])
def reclassify():
    """
    Reclassify transactions after retraining.

    Expected: JSON with transactions array
    Returns: Updated predictions
    """
    try:
        data = request.get_json()

        if 'transactions' not in data:
            return jsonify({'error': 'Missing transactions data'}), 400

        transactions = data['transactions']

        # Reclassify
        predictions = classifier.predict(transactions)

        # Calculate new summary
        family_transactions = [t for t in predictions if t['predicted_class'] == 'family']
        personal_transactions = [t for t in predictions if t['predicted_class'] == 'personal']

        family_total = sum(abs(t['amount']) for t in family_transactions)
        personal_total = sum(abs(t['amount']) for t in personal_transactions)

        return jsonify({
            'transactions': predictions,
            'summary': {
                'total_transactions': len(predictions),
                'family_count': len(family_transactions),
                'family_total': round(family_total, 2),
                'personal_count': len(personal_transactions),
                'personal_total': round(personal_total, 2)
            }
        })

    except Exception as e:
        return jsonify({'error': f'Error reclassifying: {str(e)}'}), 500


@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get current model information."""
    info = classifier.get_model_info()
    return jsonify(info)


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error."""
    return jsonify({'error': 'File too large. Maximum size is 10MB'}), 413


if __name__ == '__main__':
    print("\n" + "="*60)
    print("Family Expense Tracker API Server")
    print("="*60)
    print("\nEndpoints:")
    print("  GET  /api/health      - Health check")
    print("  POST /api/upload      - Upload and classify transactions")
    print("  POST /api/retrain     - Retrain model with corrections")
    print("  POST /api/reclassify  - Reclassify transactions")
    print("  GET  /api/model-info  - Get model information")
    print("\nServer starting on http://127.0.0.1:8000")
    print("="*60 + "\n")

    app.run(debug=True, port=8000, host='127.0.0.1')
