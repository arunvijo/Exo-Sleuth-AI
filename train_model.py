import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import json
import warnings

warnings.filterwarnings('ignore')

# This script represents the complete, end-to-end pipeline for training the Exo-Sleuth AI model.
# It includes data loading, preprocessing, feature engineering, hyperparameter tuning,
# model training, evaluation, and artifact serialization.

def load_and_preprocess_data():
    """
    Simulates loading data from NASA's archives. In a real scenario, this would
    involve fetching and merging multiple CSV files.
    """
    print("Step 1: Loading and Preprocessing Data...")
    
    # Create a more extensive mock DataFrame to simulate a realistic dataset.
    np.random.seed(42)
    num_samples = 500
    data = {
        'koi_disposition': np.random.choice(['CONFIRMED', 'FALSE POSITIVE', 'CANDIDATE'], num_samples, p=[0.3, 0.6, 0.1]),
        'koi_duration': np.random.uniform(1, 15, num_samples), # Transit Duration (hours)
        'koi_depth': np.random.lognormal(mean=5, sigma=1.5, size=num_samples) * np.random.choice([1, 10], num_samples, p=[0.3, 0.7]), # Transit Depth (ppm)
        'koi_period': np.random.lognormal(mean=2, sigma=1, size=num_samples), # Orbital Period (days)
        'koi_srad': np.random.uniform(0.7, 2.5, num_samples), # Stellar Radius (solar radii)
        'koi_steff': np.random.uniform(3000, 7000, num_samples), # Stellar Effective Temp (K)
        'koi_prad': np.random.lognormal(mean=1, sigma=0.8, size=num_samples) # Planetary Radius (earth radii)
    }
    df = pd.DataFrame(data)

    # Make data for confirmed planets more distinct
    confirmed_mask = df['koi_disposition'] == 'CONFIRMED'
    df.loc[confirmed_mask, 'koi_depth'] *= 1.5
    df.loc[confirmed_mask, 'koi_duration'] *= 1.2
    
    # --- Data Cleaning ---
    # Drop CANDIDATE rows to create a binary classification problem (Planet vs. Not Planet)
    df = df[df['koi_disposition'] != 'CANDIDATE'].copy()
    
    # Encode the target variable
    df['label'] = df['koi_disposition'].apply(lambda x: 1 if x == 'CONFIRMED' else 0)
    df = df.drop('koi_disposition', axis=1)
    
    # Handle potential missing values (though none in this mock data)
    df.fillna(df.median(), inplace=True)
    
    print(f"Data loaded. Shape: {df.shape}")
    print(f"Class distribution:\n{df['label'].value_counts(normalize=True)}")
    return df

def feature_engineering(df):
    """
    Creates new features from existing ones to potentially improve model performance.
    """
    print("\nStep 2: Feature Engineering...")
    # Calculate stellar density (proxy) - higher density stars can affect transit signals
    # g ~ M/R^2, but M ~ R for main sequence, so density ~ 1/R^2 (very rough)
    df['stellar_density_proxy'] = 1 / (df['koi_srad']**2)
    
    # Calculate transit-to-period ratio
    df['duration_period_ratio'] = df['koi_duration'] / (df['koi_period'] * 24) # ensure hours/hours
    
    print("New features created: 'stellar_density_proxy', 'duration_period_ratio'")
    return df

def train_and_evaluate_model(df):
    """
    Splits data, scales features, performs hyperparameter tuning with GridSearchCV,
    and trains the final best model.
    """
    print("\nStep 3: Training and Evaluating Model...")
    
    X = df.drop('label', axis=1)
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    # Scale features for better model performance
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # --- Hyperparameter Tuning with GridSearchCV ---
    print("Performing Hyperparameter Tuning with GridSearchCV...")
    param_grid = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'num_leaves': [31, 40],
        'max_depth': [-1, 10]
    }
    
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    grid_search = GridSearchCV(
        estimator=LGBMClassifier(random_state=42),
        param_grid=param_grid,
        scoring='roc_auc',
        cv=cv,
        verbose=0,
        n_jobs=-1
    )
    
    grid_search.fit(X_train_scaled, y_train)
    best_params = grid_search.best_params_
    print(f"Best parameters found: {best_params}")
    
    # --- Train Final Model with Best Parameters ---
    print("Training final model with best parameters...")
    final_model = LGBMClassifier(random_state=42, **best_params)
    final_model.fit(X_train_scaled, y_train)
    
    # --- Evaluation ---
    print("Evaluating final model on test set...")
    y_pred = final_model.predict(X_test_scaled)
    y_pred_proba = final_model.predict_proba(X_test_scaled)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    
    print(f"\nFinal Model Accuracy: {accuracy:.4f}")
    print("Classification Report:\n", classification_report(y_test, y_pred))
    
    evaluation_metrics = {
        'accuracy': accuracy,
        'classification_report': report,
        'best_params': best_params
    }
    
    return final_model, scaler, evaluation_metrics

def save_artifacts(model, scaler, metrics):
    """
    Saves the trained model, scaler, and evaluation metrics to disk.
    """
    print("\nStep 4: Saving Model and Supporting Artifacts...")
    
    # Save the trained model
    joblib.dump(model, 'exo_sleuth_model.joblib')
    
    # Save the scaler
    joblib.dump(scaler, 'scaler.joblib')
    
    # Save metrics and parameters to a JSON file
    with open('evaluation_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    print("Artifacts (model, scaler, metrics) saved successfully.")

if __name__ == "__main__":
    # Execute the full pipeline
    dataset = load_and_preprocess_data()
    dataset_featured = feature_engineering(dataset)
    model, scaler, metrics = train_and_evaluate_model(dataset_featured)
    save_artifacts(model, scaler, metrics)
    print("\n✅ Exo-Sleuth AI model training pipeline executed successfully!")

