#!/usr/bin/env python3

import sys
import os
import time
from data_processor import DataProcessor
from ml_trainer import MLTrainer

def main():
    print("="*80)
    print("PASSWORD STRENGTH CLASSIFIER - ML TRAINING PIPELINE")
    print("="*80)
    
    # Check command line arguments
    if len(sys.argv) != 2:
        print("\nUsage: python train_model.py <path_to_csv_file>")
        print("Example: python train_model.py datasets/password_data.csv")
        print("\nDataset format should have columns:")
        print("- password: The password text")
        print("- strength: Labels like 'Weak', 'Medium', 'Strong' or 0, 1, 2, 3, 4, etc.")
        return
    
    csv_path = sys.argv[1]
    
    if not os.path.exists(csv_path):
        print(f"Error: Dataset file '{csv_path}' not found!")
        return
    
    try:
        start_time = time.time()
        
        # Initialize components
        processor = DataProcessor()
        trainer = MLTrainer()
        
        # Phase 1: Load Dataset
        df = processor.load_dataset(csv_path)
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Phase 2: Preprocessing
        df = processor.preprocess_data()
        
        # Display dataset info
        print(f"\nDataset Info:")
        print(f"- Total samples: {len(df)}")
        print(f"- Unique passwords: {df['password'].nunique()}")
        print(f"- Strength distribution:")
        print(df['strength'].value_counts().to_string())
        
        # Phase 3: Feature Extraction
        X, y = processor.create_feature_matrix()
        
        # Phase 4: Normalization
        X_scaled, y_encoded = processor.normalize_features()
        
        # Split data
        X_train, X_test, y_train, y_test = processor.split_data()
        print(f"\nData split:")
        print(f"- Training samples: {len(X_train)}")
        print(f"- Testing samples: {len(X_test)}")
        
        # Phase 5: Model Building
        models = trainer.build_models()
        
        # Phase 6: Training and Evaluation
        results = trainer.train_and_evaluate(X_train, X_test, y_train, y_test)
        
        # Generate detailed report
        trainer.generate_report(results, y_test)
        
        # Save best model
        model_data = trainer.save_model(
            processor.scaler,
            processor.label_encoder,
            X.columns.tolist()
        )
        
        # Training summary
        end_time = time.time()
        training_time = end_time - start_time
        
        print(f"\n{'='*80}")
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print(f"{'='*80}")
        print(f"Training Time: {training_time:.2f} seconds")
        print(f"Best Model: {trainer.best_model_name}")
        print(f"Cross-Validation Score: {trainer.best_score:.4f}")
        print(f"Features Used: {len(X.columns)}")
        print(f"Model Saved: password_strength_model.pkl")
        print("\nNext Steps:")
        print("1. Run the UI application: python password_checker_app.py")
        print("2. Test individual passwords: python predict_password.py")
        print(f"{'='*80}")
        
    except Exception as e:
        print(f"\nError during training: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)