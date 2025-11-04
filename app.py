"""
Inventory Allocation Model - Production API
============================================
Flask-based REST API for inventory classification predictions
"""

from flask import Flask, request, jsonify, render_template, send_file
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime

app = Flask(__name__)

# Global variables for model artifacts
model = None
scaler = None
feature_columns = None

def load_model_artifacts():
    """Load the trained model and preprocessing objects"""
    global model, scaler, feature_columns
    
    try:
        # Load Random Forest model
        with open('/app/models/rf_model.pkl', 'rb') as f:
            model = pickle.load(f)
        print("✓ Model loaded successfully")
        
        # Load scaler
        with open('/app/models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        print("✓ Scaler loaded successfully")
        
        # Load feature columns
        with open('/app/models/feature_columns.pkl', 'rb') as f:
            feature_columns = pickle.load(f)
        print("✓ Feature columns loaded successfully")
        print(f"  Number of features: {len(feature_columns)}")
        
        return True
    except Exception as e:
        print(f"Error loading model artifacts: {str(e)}")
        return False

def preprocess_input_data(df):
    """
    Preprocess input data to match training format
    
    Parameters:
    -----------
    df : DataFrame
        Raw input data with demand history
        
    Returns:
    --------
    X : ndarray
        Preprocessed feature matrix ready for prediction
    """
    # Ensure all required features are present
    for col in feature_columns:
        if col not in df.columns:
            # Fill missing features with median or zero
            df[col] = 0
    
    # Select and order features
    X = df[feature_columns].copy()
    
    # Handle missing values (fill with median)
    X = X.fillna(X.median())
    
    # Scale features
    X_scaled = scaler.transform(X)
    
    return X_scaled

@app.route('/', methods=['GET'])
def index():
    """Serve the web interface"""
    return render_template('index.html')

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    status = {
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None,
        'feature_columns_loaded': feature_columns is not None
    }
    return jsonify(status), 200

@app.route('/predict', methods=['POST'])
def predict():
    """
    Prediction endpoint
    
    Expected input (JSON):
    {
        "data": [
            {
                "SKU_ID": "SKU-00001",
                "Avg_Weekly_Demand": 1.71,
                "Weekly_CV": 1.27,
                "Service_Priority_Score": 43.21,
                "Unit_Cost": 36.76,
                ... (all other features)
            },
            ...
        ]
    }
    
    Returns (JSON):
    {
        "predictions": [
            {
                "SKU_ID": "SKU-00001",
                "predicted_class": "C_DC_Only",
                "probabilities": {
                    "A_Car_Stock": 0.00,
                    "B_Depot": 0.01,
                    "C_DC_Only": 0.99
                },
                "confidence": 0.99
            },
            ...
        ],
        "metadata": {
            "model_version": "1.0",
            "timestamp": "2025-10-31T12:00:00",
            "n_predictions": 100
        }
    }
    """
    try:
        # Get input data
        data = request.get_json()
        
        if 'data' not in data:
            return jsonify({'error': 'Missing "data" field in request'}), 400
        
        # Convert to DataFrame
        input_df = pd.DataFrame(data['data'])
        
        # Validate SKU_ID column
        if 'SKU_ID' not in input_df.columns:
            return jsonify({'error': 'Missing required field: SKU_ID'}), 400
        
        # Store SKU_IDs for later
        sku_ids = input_df['SKU_ID'].tolist()
        
        # Preprocess features
        X = preprocess_input_data(input_df)
        
        # Make predictions
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)
        
        # Get class labels
        class_labels = model.classes_
        
        # Format results
        results = []
        for i, sku_id in enumerate(sku_ids):
            pred_class = predictions[i]
            probs = probabilities[i]
            
            prob_dict = {label: float(prob) for label, prob in zip(class_labels, probs)}
            confidence = float(max(probs))
            
            results.append({
                'SKU_ID': sku_id,
                'predicted_class': pred_class,
                'probabilities': prob_dict,
                'confidence': confidence
            })
        
        # Create response
        response = {
            'predictions': results,
            'metadata': {
                'model_version': '1.0',
                'timestamp': datetime.now().isoformat(),
                'n_predictions': len(results)
            }
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict_csv():
    """
    Batch prediction endpoint for CSV file upload
    
    Expects a CSV file with columns matching the feature set
    Returns a CSV file with predictions
    """
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400
        
        # Read CSV
        input_df = pd.read_csv(file)
        
        # Validate SKU_ID column
        if 'SKU_ID' not in input_df.columns:
            return jsonify({'error': 'Missing required field: SKU_ID'}), 400
        
        # Store for results
        results_df = input_df[['SKU_ID']].copy()
        
        # Preprocess and predict
        X = preprocess_input_data(input_df)
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)
        
        # Add predictions to results
        results_df['Predicted_Class'] = predictions
        
        # Add probabilities
        class_labels = model.classes_
        for i, label in enumerate(class_labels):
            results_df[f'Prob_{label}'] = probabilities[:, i]
        
        # Add confidence
        results_df['Confidence'] = probabilities.max(axis=1)
        
        # Add timestamp
        results_df['Prediction_Timestamp'] = datetime.now().isoformat()
        
        # Convert to CSV
        output_csv = results_df.to_csv(index=False)
        
        return output_csv, 200, {
            'Content-Type': 'text/csv',
            'Content-Disposition': 'attachment; filename=predictions.csv'
        }
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model_info', methods=['GET'])
def model_info():
    """Get information about the loaded model"""
    try:
        info = {
            'model_type': 'RandomForestClassifier',
            'n_features': len(feature_columns),
            'feature_names': feature_columns,
            'classes': model.classes_.tolist(),
            'n_estimators': model.n_estimators if hasattr(model, 'n_estimators') else 'N/A',
            'model_version': '1.0',
            'last_loaded': datetime.now().isoformat()
        }
        return jsonify(info), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Load model artifacts on startup
    print("="*50)
    print("Inventory Allocation Model - Starting Up")
    print("="*50)
    success = load_model_artifacts()
    if success:
        print("✓ Application ready to serve predictions")
    else:
        print("✗ Failed to load model artifacts")
    print("="*50)
    
    # Run Flask app
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port, debug=False)
else:
    # For production servers (gunicorn, etc.)
    # Load models when module is imported
    load_model_artifacts()