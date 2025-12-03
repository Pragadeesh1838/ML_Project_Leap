import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import math
import re

class DataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def load_dataset(self, csv_path):
        """Phase 1: Load Dataset from CSV"""
        print("Phase 1: Loading Dataset...")
        self.df = pd.read_csv(csv_path, on_bad_lines='skip')
        print(f"Dataset loaded: {self.df.shape}")
        return self.df
    
    def preprocess_data(self):
        """Phase 2: Data Preprocessing"""
        print("Phase 2: Data Preprocessing...")
        
        # Remove duplicates and null values
        initial_shape = self.df.shape
        self.df = self.df.dropna()
        self.df = self.df.drop_duplicates()
        
        # Handle extra columns (keep only first 2 columns)
        if self.df.shape[1] > 2:
            print(f"Found {self.df.shape[1]} columns, keeping first 2 (password, strength)")
            self.df = self.df.iloc[:, :2]
        
        # Auto-detect column names
        self._detect_columns()
        
        print(f"After preprocessing: {initial_shape} -> {self.df.shape}")
        return self.df
    
    def _detect_columns(self):
        """Auto-detect password and strength columns"""
        # Find password column
        password_keywords = ['password', 'pass', 'pwd']
        password_col = None
        for col in self.df.columns:
            if any(keyword in col.lower() for keyword in password_keywords):
                password_col = col
                break
        
        if password_col and password_col != 'password':
            self.df = self.df.rename(columns={password_col: 'password'})
        
        # Find strength column
        strength_keywords = ['strength', 'label', 'class', 'category', 'target']
        strength_col = None
        for col in self.df.columns:
            if any(keyword in col.lower() for keyword in strength_keywords):
                strength_col = col
                break
        
        if strength_col and strength_col != 'strength':
            self.df = self.df.rename(columns={strength_col: 'strength'})
    
    def extract_features(self, password):
        """Phase 3: Advanced Feature Extraction"""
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
        """Detect keyboard patterns like qwerty, asdf"""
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
        """Detect year patterns (1900-2030)"""
        year_pattern = re.findall(r'(19|20)\d{2}', password)
        return len(year_pattern)
    
    def create_feature_matrix(self):
        """Phase 3: Create feature matrix for all passwords"""
        print("Phase 3: Feature Extraction...")
        
        features_list = []
        for password in self.df['password']:
            features = self.extract_features(str(password))
            features_list.append(features)
        
        self.X = pd.DataFrame(features_list)
        self.y = self.df['strength']
        
        print(f"Features extracted: {self.X.shape}")
        print(f"Feature columns: {list(self.X.columns)}")
        return self.X, self.y
    
    def normalize_features(self):
        """Phase 4: Feature Normalization"""
        print("Phase 4: Feature Normalization...")
        
        self.X_scaled = self.scaler.fit_transform(self.X)
        self.y_encoded = self.label_encoder.fit_transform(self.y)
        
        print("Features normalized using StandardScaler")
        print(f"Label mapping: {dict(zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))))}")
        return self.X_scaled, self.y_encoded
    
    def split_data(self, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        return train_test_split(
            self.X_scaled, self.y_encoded,
            test_size=test_size,
            random_state=random_state,
            stratify=self.y_encoded
        )