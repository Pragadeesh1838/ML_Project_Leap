import joblib
import pandas as pd
import numpy as np
import os
import math
import re

class PasswordPredictor:
    def __init__(self, model_path='password_strength_model.pkl'):
        self.model_path = model_path
        self.model_data = None
        self.load_model()
    
    def load_model(self):
        """Load trained model and preprocessing objects"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model file '{self.model_path}' not found. "
                "Please train the model first using: python train_model.py <dataset.csv>"
            )
        
        self.model_data = joblib.load(self.model_path)
        self.model = self.model_data['model']
        self.scaler = self.model_data['scaler']
        self.label_encoder = self.model_data['label_encoder']
        self.feature_columns = self.model_data['feature_columns']
        
        # Convert all classes to standard text format
        raw_classes = self.model_data['classes']
        self.classes = [self._convert_to_text_label(cls) for cls in raw_classes]
        
        print(f"Model loaded: {self.model_data['model_name']}")
        print(f"CV Score: {self.model_data['cv_score']:.4f}")
        print(f"Classes: {self.classes}")
    
    def extract_features(self, password):
        """Extract features from password (same as training)"""
        features = {}
        
        # Basic features
        features['length'] = len(password)
        features['digit_count'] = sum(c.isdigit() for c in password)
        features['upper_count'] = sum(c.isupper() for c in password)
        features['lower_count'] = sum(c.islower() for c in password)
        features['symbol_count'] = sum(not c.isalnum() for c in password)
        
        # Ratios
        length = len(password) if len(password) > 0 else 1
        features['digit_ratio'] = features['digit_count'] / length
        features['upper_ratio'] = features['upper_count'] / length
        features['lower_ratio'] = features['lower_count'] / length
        features['symbol_ratio'] = features['symbol_count'] / length
        
        # Advanced features
        features['entropy'] = self._calculate_entropy(password)
        features['repetition_score'] = self._calculate_repetition(password)
        features['unique_chars'] = len(set(password))
        features['char_diversity'] = features['unique_chars'] / length
        features['sequential_score'] = self._calculate_sequential(password)
        features['keyboard_patterns'] = self._detect_keyboard_patterns(password)
        features['dictionary_words'] = self._count_dictionary_words(password)
        features['year_patterns'] = self._detect_year_patterns(password)
        
        return features
    
    def _calculate_entropy(self, password):
        """Calculate Shannon entropy"""
        if not password:
            return 0
        
        char_counts = {}
        for char in password:
            char_counts[char] = char_counts.get(char, 0) + 1
        
        entropy = 0
        length = len(password)
        for count in char_counts.values():
            probability = count / length
            entropy -= probability * math.log2(probability)
        
        return entropy
    
    def _calculate_repetition(self, password):
        """Calculate character repetition score"""
        if len(password) <= 1:
            return 0
        
        repetitions = 0
        for i in range(len(password) - 1):
            if password[i] == password[i + 1]:
                repetitions += 1
        
        return repetitions / (len(password) - 1)
    
    def _calculate_sequential(self, password):
        """Detect sequential character patterns"""
        if len(password) <= 2:
            return 0
        
        sequential = 0
        for i in range(len(password) - 2):
            if (ord(password[i+1]) - ord(password[i]) == 1 and 
                ord(password[i+2]) - ord(password[i+1]) == 1):
                sequential += 1
        
        return sequential / max(1, len(password) - 2)
    
    def _detect_keyboard_patterns(self, password):
        """Detect keyboard patterns"""
        keyboard_patterns = [
            'qwerty', 'asdf', 'zxcv', 'qaz', 'wsx', 'edc',
            '123456', '098765', 'abcdef'
        ]
        
        password_lower = password.lower()
        pattern_count = 0
        
        for pattern in keyboard_patterns:
            if pattern in password_lower:
                pattern_count += 1
        
        return pattern_count
    
    def _count_dictionary_words(self, password):
        """Count common dictionary words"""
        common_words = [
            'password', 'admin', 'user', 'login', 'welcome',
            'test', 'guest', 'root', 'master', 'super'
        ]
        
        password_lower = password.lower()
        word_count = 0
        
        for word in common_words:
            if word in password_lower:
                word_count += 1
        
        return word_count
    
    def _detect_year_patterns(self, password):
        """Detect year patterns"""
        year_pattern = re.findall(r'(19|20)\d{2}', password)
        return len(year_pattern)
    
    def predict(self, password):
        """Phase 7: Make prediction for a single password"""
        if not password:
            return "Weak", 0.0, {}
        
        # Extract features
        features = self.extract_features(password)
        
        # Create DataFrame with correct column order
        feature_df = pd.DataFrame([features])
        feature_df = feature_df.reindex(columns=self.feature_columns, fill_value=0)
        
        # Scale features
        features_scaled = self.scaler.transform(feature_df)
        
        # Make prediction
        prediction_encoded = self.model.predict(features_scaled)[0]
        prediction_proba = self.model.predict_proba(features_scaled)[0]
        
        # Decode prediction
        prediction_raw = self.label_encoder.inverse_transform([prediction_encoded])[0]
        
        # Convert numeric to text labels
        prediction = self._convert_to_text_label(prediction_raw)
        confidence = max(prediction_proba)
        
        # Get all class probabilities with text labels
        class_probabilities = {}
        for i, class_name in enumerate(self.classes):
            class_probabilities[class_name] = prediction_proba[i]
        
        return prediction, confidence, class_probabilities
    
    def _convert_to_text_label(self, label):
        """Convert numeric or any label to standard text format"""
        label_str = str(label).lower().strip()
        
        # Handle numeric labels
        if label_str in ['0', '0.0']:
            return "Weak"
        elif label_str in ['1', '1.0']:
            return "Medium"
        elif label_str in ['2', '2.0']:
            return "Strong"
        
        # Handle text labels
        if 'weak' in label_str or 'low' in label_str:
            return "Weak"
        elif 'medium' in label_str or 'moderate' in label_str or 'mid' in label_str:
            return "Medium"
        elif 'strong' in label_str or 'high' in label_str:
            return "Strong"
        
        # Default fallback
        return "Weak"
    
    def get_strength_color(self, strength):
        """Get color for UI display"""
        strength_lower = str(strength).lower()
        
        if strength_lower == 'weak':
            return "#FF4444"  # Red
        elif strength_lower == 'medium':
            return "#FFB84D"  # Orange
        elif strength_lower == 'strong':
            return "#4CAF50"  # Green
        else:
            return "#FF4444"  # Default to red
    
    def analyze_password(self, password):
        """Comprehensive password analysis"""
        prediction, confidence, probabilities = self.predict(password)
        features = self.extract_features(password)
        
        analysis = {
            'password': password,
            'prediction': prediction,
            'confidence': confidence,
            'probabilities': probabilities,
            'features': features,
            'color': self.get_strength_color(prediction),
            'recommendations': self._get_recommendations(features, prediction)
        }
        
        return analysis
    
    def _get_recommendations(self, features, prediction):
        """Generate improvement recommendations"""
        recommendations = []
        
        if features['length'] < 8:
            recommendations.append("Use at least 8 characters")
        
        if features['digit_ratio'] == 0:
            recommendations.append("Add numbers")
        
        if features['upper_ratio'] == 0:
            recommendations.append("Add uppercase letters")
        
        if features['lower_ratio'] == 0:
            recommendations.append("Add lowercase letters")
        
        if features['symbol_ratio'] == 0:
            recommendations.append("Add special characters")
        
        if features['entropy'] < 3.0:
            recommendations.append("Increase character variety")
        
        if features['repetition_score'] > 0.3:
            recommendations.append("Reduce repeated characters")
        
        if features['dictionary_words'] > 0:
            recommendations.append("Avoid common words")
        
        if features['keyboard_patterns'] > 0:
            recommendations.append("Avoid keyboard patterns")
        
        return recommendations