#!/usr/bin/env python3

import sys
from password_predictor import PasswordPredictor

def main():
    """Command-line password strength prediction"""
    
    if len(sys.argv) > 1:
        password = sys.argv[1]
    else:
        password = input("Enter password to analyze: ")
    
    try:
        # Initialize predictor
        predictor = PasswordPredictor()
        
        # Analyze password
        analysis = predictor.analyze_password(password)
        
        # Display results
        print("="*60)
        print("PASSWORD STRENGTH ANALYSIS")
        print("="*60)
        print(f"Password: {'*' * len(password)}")
        print(f"Prediction: {analysis['prediction']}")
        print(f"Confidence: {analysis['confidence']:.1%}")
        
        print("\nClass Probabilities:")
        for class_name, prob in analysis['probabilities'].items():
            print(f"  {class_name}: {prob:.1%}")
        
        print(f"\nFeature Analysis:")
        features = analysis['features']
        print(f"  Length: {features['length']}")
        print(f"  Entropy: {features['entropy']:.2f}")
        print(f"  Character Diversity: {features['char_diversity']:.2f}")
        print(f"  Repetition Score: {features['repetition_score']:.2f}")
        
        if analysis['recommendations']:
            print("\nRecommendations:")
            for i, rec in enumerate(analysis['recommendations'], 1):
                print(f"  {i}. {rec}")
        else:
            print("\n✅ No recommendations - Password looks good!")
        
        print("="*60)
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please train the model first: python train_model.py <dataset.csv>")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()