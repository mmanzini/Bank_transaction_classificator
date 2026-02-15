"""
Machine Learning classifier for transaction classification.
Uses Random Forest with TF-IDF features for merchant names.
"""

import pickle
import json
import os
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, f1_score
from data_processor import DataProcessor


class MLClassifier:
    """Handles ML model training, prediction, and persistence."""

    def __init__(self, models_dir='models'):
        """
        Initialize ML classifier.

        Args:
            models_dir: Directory to store model files
        """
        self.models_dir = models_dir
        self.model = None
        self.vectorizer = None
        self.training_data = []
        self.version = 1

        # Create models directory if it doesn't exist
        os.makedirs(self.models_dir, exist_ok=True)

    def load_model(self):
        """
        Load existing model from disk.

        Returns:
            bool: True if model loaded successfully, False otherwise
        """
        model_path = os.path.join(self.models_dir, 'classifier_model.pkl')
        vectorizer_path = os.path.join(self.models_dir, 'vectorizer.pkl')
        training_data_path = os.path.join(self.models_dir, 'training_data.json')

        try:
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)

            with open(vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)

            with open(training_data_path, 'r') as f:
                data = json.load(f)
                self.training_data = data['samples']
                self.version = data.get('version', 1)

            print(f"Loaded model version {self.version} with {len(self.training_data)} training samples")
            return True

        except FileNotFoundError:
            print("No existing model found")
            return False

    def save_model(self):
        """Save model to disk."""
        model_path = os.path.join(self.models_dir, 'classifier_model.pkl')
        vectorizer_path = os.path.join(self.models_dir, 'vectorizer.pkl')
        training_data_path = os.path.join(self.models_dir, 'training_data.json')

        # Save model
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)

        # Save vectorizer
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)

        # Save training data
        training_data_export = {
            'version': self.version,
            'created_at': datetime.now().isoformat(),
            'samples': self.training_data
        }

        with open(training_data_path, 'w') as f:
            json.dump(training_data_export, f, indent=2)

        print(f"Saved model version {self.version}")

    def prepare_features(self, samples):
        """
        Convert feature dicts to ML-ready format.

        Args:
            samples: List of feature dictionaries

        Returns:
            tuple: (X, y) feature matrix and labels
        """
        # Extract text features for TF-IDF
        merchants = [s['merchant'] for s in samples]

        # Train or use existing vectorizer
        if self.vectorizer is None:
            self.vectorizer = TfidfVectorizer(
                max_features=100,
                ngram_range=(2, 3),  # Character n-grams
                analyzer='char',
                lowercase=True
            )
            text_features = self.vectorizer.fit_transform(merchants).toarray()
        else:
            text_features = self.vectorizer.transform(merchants).toarray()

        # Extract numerical and categorical features
        numerical_features = []
        for s in samples:
            features = [
                s.get('amount', 0),
                1 if s.get('is_transfer', False) else 0,
                1 if s.get('is_direct_debit', False) else 0,
                1 if s.get('is_pos', False) else 0,
                s.get('month', 0),
                s.get('day_of_week', 0),
                1 if s.get('is_weekend', False) else 0,
                # Amount bucket features (one-hot encoded)
                1 if s.get('amount_bucket') == '0-20' else 0,
                1 if s.get('amount_bucket') == '20-50' else 0,
                1 if s.get('amount_bucket') == '50-100' else 0,
                1 if s.get('amount_bucket') == '100-500' else 0,
                1 if s.get('amount_bucket') == '500+' else 0,
            ]
            numerical_features.append(features)

        numerical_features = np.array(numerical_features)

        # Combine text and numerical features
        X = np.hstack([text_features, numerical_features])

        # Extract labels if available
        if 'class' in samples[0]:
            class_mapping = {'exclude': 0, 'personal': 1, 'family': 2}
            y = np.array([class_mapping.get(s['class'], 1) for s in samples])
        else:
            y = None

        return X, y

    def _validate_training_data(self, samples):
        """
        Validate training data has sufficient samples per class.

        Args:
            samples: List of training samples with 'class' field

        Raises:
            ValueError: If validation fails
        """
        class_counts = {}
        for s in samples:
            cls = s.get('class', 'unknown')
            class_counts[cls] = class_counts.get(cls, 0) + 1

        # Check we have at least 2 classes
        valid_classes = {k: v for k, v in class_counts.items()
                         if k in ['exclude', 'personal', 'family']}

        if len(valid_classes) < 2:
            raise ValueError(
                f"Need at least 2 classes for training. Got: {list(valid_classes.keys())}"
            )

        # Warn if exclude class is missing (not fatal, just informational)
        if 'exclude' not in valid_classes:
            print("Warning: No 'exclude' samples in training data. Model will only predict family/personal.")

        print(f"Training data class distribution: {dict(valid_classes)}")
        return True

    def train_initial_model(self):
        """
        Train initial model from audit data.

        Returns:
            dict: Training metrics
        """
        print("Training initial model from audit data...")

        # Load data
        processor = DataProcessor()
        audit_df = processor.load_audit_data()
        bank_df = processor.load_bank_transfers("/Users/massimilianomanzini/Downloads/Bank transfers.xls")

        # Prepare training data
        self.training_data = processor.prepare_training_data(audit_df, bank_df)

        if len(self.training_data) < 50:
            raise ValueError(f"Insufficient training data: {len(self.training_data)} samples (need at least 50)")

        # Prepare features
        X, y = self.prepare_features(self.training_data)
        self._validate_training_data(self.training_data)

        # Split data
        # Check if we have enough samples per class for stratification
        # (stratify requires at least 2 samples per class)
        unique, counts = np.unique(y, return_counts=True)
        can_stratify = all(c >= 2 for c in counts)

        if can_stratify:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
        else:
            print(f"Warning: Skipping stratification (class distribution: {dict(zip(unique, counts))})")
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

        # Train Random Forest
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42
        )

        self.model.fit(X_train, y_train)

        # Evaluate
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        y_pred = self.model.predict(X_test)
        f1 = f1_score(y_test, y_pred, average='weighted')

        # Cross-validation
        cv_scores = cross_val_score(self.model, X, y, cv=min(5, len(self.training_data) // 10))

        metrics = {
            'train_accuracy': float(train_score),
            'test_accuracy': float(test_score),
            'f1_score': float(f1),
            'cv_mean': float(cv_scores.mean()),
            'cv_std': float(cv_scores.std()),
            'training_samples': len(self.training_data)
        }

        print(f"\nTraining Metrics:")
        print(f"  Train Accuracy: {train_score:.3f}")
        print(f"  Test Accuracy: {test_score:.3f}")
        print(f"  F1 Score: {f1:.3f}")
        print(f"  CV Score: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

        # Save model
        self.save_model()

        return metrics

    def predict(self, transactions):
        """
        Predict classification for transactions.

        Args:
            transactions: List of feature dictionaries

        Returns:
            list: List of dicts with predictions and confidence scores
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train_initial_model() or load_model() first")

        # Prepare features
        X, _ = self.prepare_features(transactions)

        # Predict
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)

        # Format results
        results = []
        for i, tx in enumerate(transactions):
            class_labels = {0: 'exclude', 1: 'personal', 2: 'family'}
            pred_class = class_labels.get(predictions[i], 'personal')
            confidence = float(probabilities[i][predictions[i]])

            results.append({
                **tx,
                'predicted_class': pred_class,
                'confidence': confidence
            })

        return results

    def retrain(self, corrections):
        """
        Retrain model with user corrections.

        Args:
            corrections: List of dicts with corrections
                        [{'features': {...}, 'class': 'family/personal'}, ...]

        Returns:
            dict: New training metrics
        """
        print(f"Retraining with {len(corrections)} corrections...")

        # Add corrections to training data
        for correction in corrections:
            features = correction['features']
            features['class'] = correction['class']
            features['source'] = 'user_correction'
            self.training_data.append(features)

        # Increment version
        self.version += 1

        # Retrain model
        X, y = self.prepare_features(self.training_data)
        self._validate_training_data(self.training_data)

        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42
        )

        self.model.fit(X, y)

        # Evaluate on full dataset (since we don't have separate test set)
        train_score = self.model.score(X, y)
        y_pred = self.model.predict(X)
        f1 = f1_score(y, y_pred, average='weighted')

        metrics = {
            'accuracy': float(train_score),
            'f1_score': float(f1),
            'training_samples': len(self.training_data),
            'version': self.version
        }

        print(f"  New Accuracy: {train_score:.3f}")
        print(f"  New F1 Score: {f1:.3f}")
        print(f"  Total samples: {len(self.training_data)}")

        # Save updated model
        self.save_model()

        return metrics

    def get_model_info(self):
        """
        Get model information and statistics.

        Returns:
            dict: Model information
        """
        if self.model is None:
            return {'status': 'not_trained'}

        family_count = sum(1 for s in self.training_data if s.get('class') == 'family')
        personal_count = sum(1 for s in self.training_data if s.get('class') == 'personal')
        exclude_count = sum(1 for s in self.training_data if s.get('class') == 'exclude')

        return {
            'status': 'trained',
            'version': self.version,
            'training_samples': len(self.training_data),
            'family_samples': family_count,
            'personal_samples': personal_count,
            'exclude_samples': exclude_count,
            'feature_count': self.model.n_features_in_ if hasattr(self.model, 'n_features_in_') else 0,
            'classes': 3
        }


if __name__ == "__main__":
    # Test ML classifier
    classifier = MLClassifier()

    # Try to load existing model or train new one
    if not classifier.load_model():
        print("Training new model...")
        metrics = classifier.train_initial_model()
        print("\nModel trained successfully!")
    else:
        print("Model loaded successfully!")

    # Show model info
    info = classifier.get_model_info()
    print("\n=== MODEL INFO ===")
    for key, value in info.items():
        print(f"{key:20} : {value}")
