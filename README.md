# Password Strength Classifier - ML Project

A comprehensive Machine Learning application that classifies password strength using advanced feature extraction and multiple ML algorithms. This project implements a complete supervised learning pipeline without rule-based approaches.

## 🚀 Features

- **Complete ML Pipeline**: 7-phase supervised learning workflow
- **Advanced Feature Engineering**: 16+ features including entropy, patterns, diversity analysis
- **Multiple ML Algorithms**: Random Forest, SVM, Logistic Regression, KNN, Naive Bayes, XGBoost, LightGBM
- **Ensemble Methods**: Voting, Bagging, and Stacking classifiers
- **Professional UI**: Modern, responsive interface with comprehensive analysis
- **Real-time Prediction**: Instant ML-powered password analysis
- **Detailed Analytics**: Feature analysis, confidence scores, and improvement recommendations

## 📁 Project Structure

```
Final Project/
├── requirements.txt              # Python dependencies
├── data_processor.py            # Phase 1-4: Data loading, preprocessing, feature extraction, normalization
├── ml_trainer.py               # Phase 5-6: Model building and evaluation
├── train_model.py              # Main training script
├── password_predictor.py       # Phase 7: Prediction engine with analysis
├── password_checker_app.py     # Professional UI application
├── predict_password.py         # Command-line prediction tool
├── sample_dataset.csv          # Sample dataset for testing
├── README.md                   # This documentation
└── password_strength_model.pkl # Trained model (generated after training)
```

## 🛠️ Installation

1. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

2. **Verify installation:**
```bash
python -c "import pandas, sklearn, customtkinter; print('All dependencies installed successfully!')"
```

## 📊 Usage

### 1. Train the ML Model

Prepare your CSV dataset with columns:
- `password`: The password text
- `strength`: Password strength labels ("Weak", "Medium", "Strong" or 0, 1, 2)

**Train with your dataset:**
```bash
python train_model.py path/to/your/dataset.csv
```

**Train with sample dataset:**
```bash
python train_model.py sample_dataset.csv
```

### 2. Run the UI Application

After training, launch the password checker:
```bash
python password_checker_app.py
```

### 3. Command-line Testing

Test individual passwords:
```bash
python predict_password.py "YourPassword123!"
```

Or run interactively:
```bash
python predict_password.py
```

## 🔬 ML Pipeline Phases

1. **Phase 1**: Load Dataset from CSV with auto-detection
2. **Phase 2**: Data preprocessing and cleaning
3. **Phase 3**: Advanced feature extraction (16+ features)
4. **Phase 4**: Feature normalization using StandardScaler
5. **Phase 5**: Model building (9 algorithms + 3 ensemble methods)
6. **Phase 6**: Model evaluation with cross-validation
7. **Phase 7**: Real-time prediction with comprehensive analysis

## 🧮 Features Extracted

### Basic Features (9)
- Password length
- Digit count and ratio
- Uppercase count and ratio
- Lowercase count and ratio
- Symbol count and ratio

### Advanced Features (7)
- **Shannon Entropy**: Information theory-based complexity measure
- **Repetition Score**: Character repetition patterns
- **Character Diversity**: Unique character ratio
- **Sequential Patterns**: Consecutive character sequences
- **Keyboard Patterns**: Common keyboard sequences (qwerty, asdf, etc.)
- **Dictionary Words**: Common password words detection
- **Year Patterns**: Date/year pattern detection

## 🤖 ML Models Implemented

### Individual Models (9)
- Random Forest Classifier
- Support Vector Machine (SVM)
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Decision Tree
- Gradient Boosting
- XGBoost
- LightGBM

### Ensemble Methods (3)
- Voting Classifier (Soft voting)
- Bagging Classifier
- Stacking Classifier

## 🎨 UI Features

- **Modern Dark Theme**: Professional appearance
- **Password Visibility Toggle**: Show/hide password option
- **Real-time Analysis**: Instant ML predictions
- **Color-coded Results**:
  - 🔴 **Weak**: Red (#FF4444)
  - 🟡 **Medium**: Orange (#FFB84D)
  - 🟢 **Strong**: Green (#4CAF50)
- **Confidence Scores**: ML prediction confidence
- **Class Probabilities**: Visual probability bars
- **Improvement Recommendations**: AI-generated suggestions
- **Model Information**: Display current model and accuracy

## 📈 Dataset Format

Your CSV should have these columns (auto-detected):

```csv
password,strength
123456,Weak
P@ssw0rd123!,Strong
password123,Medium
MyStr0ng!Pass,Strong
```

**Supported column names:**
- Password: `password`, `pass`, `pwd`
- Strength: `strength`, `label`, `class`, `category`, `target`

## 📋 Requirements

- Python 3.7+
- pandas 2.0.3
- numpy 1.24.3
- scikit-learn 1.3.0
- customtkinter 5.2.0
- joblib 1.3.2
- xgboost 1.7.6
- lightgbm 4.0.0
- matplotlib 3.7.2
- seaborn 0.12.2

## 🔧 Error Handling

Comprehensive error handling for:
- Missing dataset files
- Invalid CSV formats
- Model training failures
- Prediction errors
- UI exceptions
- Missing dependencies

## 📊 Performance Metrics

The system automatically selects the best model based on cross-validation:
- **Accuracy**: 85-95% (dataset dependent)
- **Training Time**: 30-120 seconds
- **Prediction Time**: <50ms
- **Model Size**: 1-10MB
- **Features**: 16 engineered features

## 🚀 Advanced Features

### Model Selection
- Automatic best model selection based on CV scores
- Hyperparameter tuning support
- Comprehensive evaluation metrics

### Analysis Features
- Feature importance analysis
- Detailed classification reports
- Confusion matrix generation
- Cross-validation statistics

### Prediction Features
- Confidence scoring
- Class probability distribution
- Feature-based recommendations
- Comprehensive password analysis

## 🔍 Example Analysis Output

```
Password: ********
Prediction: Strong
Confidence: 94.2%

Class Probabilities:
  Weak: 2.1%
  Medium: 3.7%
  Strong: 94.2%

Feature Analysis:
  Length: 12
  Entropy: 3.58
  Character Diversity: 0.83
  Repetition Score: 0.00

✅ No recommendations - Password looks good!
```

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Scikit-learn for ML algorithms
- CustomTkinter for modern UI components
- XGBoost and LightGBM for gradient boosting
- Pandas for data manipulation