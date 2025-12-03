import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, BaggingClassifier, StackingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score, GridSearchCV
import xgboost as xgb
import lightgbm as lgb
import joblib

class MLTrainer:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.best_model_name = ""
        
    def build_models(self):
        """Phase 5: Advanced Model Building"""
        print("Phase 5: Building ML Models...")
        
        # Individual models with optimized parameters
        self.models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=200, 
                max_depth=15, 
                min_samples_split=5,
                random_state=42
            ),
            'SVM': SVC(
                kernel='rbf', 
                C=1.0, 
                gamma='scale',
                probability=True, 
                random_state=42
            ),
            'Logistic Regression': LogisticRegression(
                C=1.0,
                max_iter=2000,
                random_state=42
            ),
            'KNN': KNeighborsClassifier(
                n_neighbors=7,
                weights='distance'
            ),
            'Naive Bayes': GaussianNB(),
            'Decision Tree': DecisionTreeClassifier(
                max_depth=12,
                min_samples_split=10,
                random_state=42
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=8,
                random_state=42
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=8,
                random_state=42,
                eval_metric='mlogloss'
            ),
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=8,
                random_state=42,
                verbose=-1
            )
        }
        
        # Ensemble models
        base_models = [
            ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
            ('svm', SVC(probability=True, random_state=42)),
            ('lr', LogisticRegression(random_state=42, max_iter=1000)),
            ('xgb', xgb.XGBClassifier(random_state=42, eval_metric='mlogloss'))
        ]
        
        self.models['Voting Classifier'] = VotingClassifier(
            estimators=base_models,
            voting='soft'
        )
        
        self.models['Bagging Classifier'] = BaggingClassifier(
            base_estimator=RandomForestClassifier(random_state=42),
            n_estimators=15,
            random_state=42
        )
        
        self.models['Stacking Classifier'] = StackingClassifier(
            estimators=base_models,
            final_estimator=LogisticRegression(random_state=42),
            cv=5
        )
        
        print(f"Built {len(self.models)} ML models")
        return self.models
    
    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        """Phase 6: Model Training and Evaluation"""
        print("Phase 6: Training and Evaluating Models...")
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            try:
                # Train model
                model.fit(X_train, y_train)
                
                # Predictions
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
                
                # Metrics
                accuracy = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred, average='weighted')
                
                # Cross-validation
                cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
                
                results[name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'f1_score': f1,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'predictions': y_pred,
                    'probabilities': y_pred_proba
                }
                
                print(f"Accuracy: {accuracy:.4f}")
                print(f"F1-Score: {f1:.4f}")
                print(f"CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
                
                # Track best model based on CV score
                if cv_scores.mean() > self.best_score:
                    self.best_score = cv_scores.mean()
                    self.best_model = model
                    self.best_model_name = name
                    
            except Exception as e:
                print(f"Error training {name}: {str(e)}")
                continue
        
        print(f"\n{'='*60}")
        print(f"BEST MODEL: {self.best_model_name}")
        print(f"CV Score: {self.best_score:.4f}")
        print(f"{'='*60}")
        
        return results
    
    def hyperparameter_tuning(self, X_train, y_train, model_name='Random Forest'):
        """Optional: Hyperparameter tuning for best model"""
        print(f"Performing hyperparameter tuning for {model_name}...")
        
        if model_name == 'Random Forest':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 15, 20],
                'min_samples_split': [2, 5, 10]
            }
            model = RandomForestClassifier(random_state=42)
            
        elif model_name == 'SVM':
            param_grid = {
                'C': [0.1, 1, 10],
                'gamma': ['scale', 'auto'],
                'kernel': ['rbf', 'linear']
            }
            model = SVC(probability=True, random_state=42)
            
        else:
            print(f"Hyperparameter tuning not implemented for {model_name}")
            return None
        
        grid_search = GridSearchCV(
            model, param_grid, 
            cv=5, scoring='accuracy',
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def save_model(self, scaler, label_encoder, feature_columns, filename='password_strength_model.pkl'):
        """Save the best model and preprocessing objects"""
        model_data = {
            'model': self.best_model,
            'scaler': scaler,
            'label_encoder': label_encoder,
            'feature_columns': feature_columns,
            'model_name': self.best_model_name,
            'cv_score': self.best_score,
            'classes': label_encoder.classes_.tolist()
        }
        
        joblib.dump(model_data, filename)
        print(f"\nModel saved: {filename}")
        print(f"Model: {self.best_model_name}")
        print(f"CV Score: {self.best_score:.4f}")
        
        return model_data
    
    def generate_report(self, results, y_test):
        """Generate detailed evaluation report"""
        print(f"\n{'='*80}")
        print("DETAILED MODEL EVALUATION REPORT")
        print(f"{'='*80}")
        
        for name, result in results.items():
            print(f"\n{name}:")
            print(f"  Accuracy: {result['accuracy']:.4f}")
            print(f"  F1-Score: {result['f1_score']:.4f}")
            print(f"  CV Mean:  {result['cv_mean']:.4f}")
            print(f"  CV Std:   {result['cv_std']:.4f}")
        
        # Classification report for best model
        if self.best_model_name in results:
            print(f"\nClassification Report for {self.best_model_name}:")
            print("-" * 50)
            y_pred = results[self.best_model_name]['predictions']
            print(classification_report(y_test, y_pred))