import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

class HeartDiseaseDetector:
    def __init__(self, filepath):
        """Initialize the detector with dataset filepath"""
        self.df = pd.read_csv(filepath)
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.best_model = None
        
    def explore_data(self):
        """Explore and understand the dataset"""
        print("=" * 80)
        print("HEART DISEASE DETECTION - DATA EXPLORATION")
        print("=" * 80)
        
        # Basic info
        print("\n1. DATASET SHAPE")
        print(f"Rows: {self.df.shape[0]}, Columns: {self.df.shape[1]}")
        
        print("\n2. COLUMN NAMES AND TYPES")
        print(self.df.dtypes)
        print(f"\nColumn names: {list(self.df.columns)}")
        
        print("\n3. FIRST FEW ROWS")
        print(self.df.head())
        
        print("\n4. STATISTICAL SUMMARY")
        print(self.df.describe())
        
        print("\n5. MISSING VALUES")
        missing = self.df.isnull().sum()
        if missing.sum() == 0:
            print("No missing values found!")
        else:
            print(missing[missing > 0])
        
        print("\n6. CLASS DISTRIBUTION")
        target_col = self.df.columns[-1]  # Last column is target
        print(f"Target column: '{target_col}'")
        print(self.df[target_col].value_counts())
        print(f"\nClass Balance: {self.df[target_col].value_counts(normalize=True)}")
        
        return self
    
    def visualize_data(self):
        """Create visualizations to understand patterns"""
        target_col = self.df.columns[-1]
        
        # 1. Target distribution
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        self.df[target_col].value_counts().plot(kind='bar', ax=axes[0, 0], color=['green', 'red'])
        axes[0, 0].set_title('Heart Disease Distribution')
        axes[0, 0].set_xlabel('Class (0=No Disease, 1=Disease)')
        axes[0, 0].set_ylabel('Count')
        
        # 2. Age distribution by target
        self.df.boxplot(column='age', by=target_col, ax=axes[0, 1])
        axes[0, 1].set_title('Age Distribution by Heart Disease')
        axes[0, 1].set_xlabel('Heart Disease')
        
        # 3. Correlation heatmap
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        corr = self.df[numeric_cols].corr()
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1, 0])
        axes[1, 0].set_title('Feature Correlation Matrix')
        
        # 4. Feature importance preview (using target correlation)
        target_corr = corr[target_col].drop(target_col).sort_values(ascending=False)
        target_corr.plot(kind='barh', ax=axes[1, 1], color='steelblue')
        axes[1, 1].set_title('Feature Correlation with Target')
        axes[1, 1].set_xlabel('Correlation Coefficient')
        
        plt.tight_layout()
        plt.savefig('heart_disease_exploration.png', dpi=300, bbox_inches='tight')
        print("\nVisualization saved as 'heart_disease_exploration.png'")
        plt.show()
        
        return self
    
    def preprocess_data(self, test_size=0.2, random_state=42):
        """Prepare data for modeling"""
        print("\n" + "=" * 80)
        print("DATA PREPROCESSING")
        print("=" * 80)
        
        # Separate features and target
        X = self.df.iloc[:, :-1]
        y = self.df.iloc[:, -1]
        
        print(f"\nFeatures shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\nTraining set: {self.X_train.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("\nFeatures scaled using StandardScaler")
        
        return self
    
    def train_models(self):
        """Train multiple models and compare performance"""
        print("\n" + "=" * 80)
        print("MODEL TRAINING")
        print("=" * 80)
        
        # Define models
        self.models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(kernel='rbf', probability=True, random_state=42)
        }
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Train
            model.fit(self.X_train_scaled, self.y_train)
            
            # Predict
            y_pred = model.predict(self.X_test_scaled)
            y_pred_proba = model.predict_proba(self.X_test_scaled)[:, 1]
            
            # Evaluate
            acc = accuracy_score(self.y_test, y_pred)
            auc = roc_auc_score(self.y_test, y_pred_proba)
            
            # Cross-validation
            cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, cv=5)
            
            results[name] = {
                'model': model,
                'accuracy': acc,
                'auc': auc,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"  Accuracy: {acc:.4f}")
            print(f"  ROC-AUC: {auc:.4f}")
            print(f"  CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        # Find best model
        best_name = max(results, key=lambda x: results[x]['auc'])
        self.best_model = results[best_name]['model']
        
        print(f"\n{'=' * 80}")
        print(f"BEST MODEL: {best_name}")
        print(f"{'=' * 80}")
        
        return results
    
    def evaluate_best_model(self, results):
        """Detailed evaluation of the best model"""
        best_name = max(results, key=lambda x: results[x]['auc'])
        best_result = results[best_name]
        
        print(f"\nDETAILED EVALUATION - {best_name}")
        print("=" * 80)
        
        print("\nClassification Report:")
        print(classification_report(self.y_test, best_result['predictions'], 
                                   target_names=['No Disease', 'Heart Disease']))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, best_result['predictions'])
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title(f'Confusion Matrix - {best_name}')
        axes[0].set_ylabel('True Label')
        axes[0].set_xlabel('Predicted Label')
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(self.y_test, best_result['probabilities'])
        auc_score = best_result['auc']
        
        axes[1].plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {auc_score:.2f})')
        axes[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        axes[1].set_xlim([0.0, 1.0])
        axes[1].set_ylim([0.0, 1.05])
        axes[1].set_xlabel('False Positive Rate')
        axes[1].set_ylabel('True Positive Rate')
        axes[1].set_title('ROC Curve')
        axes[1].legend(loc="lower right")
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
        print("\nEvaluation plots saved as 'model_evaluation.png'")
        plt.show()
        
        return self
    
    def predict_new_patient(self, patient_data):
        """Predict heart disease for a new patient"""
        if self.best_model is None:
            raise ValueError("No model trained yet. Call train_models() first.")
        
        # Verify the number of features
        expected_features = self.X_train.shape[1]
        if len(patient_data) != expected_features:
            raise ValueError(f"Expected {expected_features} features, but got {len(patient_data)}. "
                           f"Please provide values for: {list(self.X_train.columns)}")
        
        # Scale the data
        patient_scaled = self.scaler.transform([patient_data])
        
        # Predict
        prediction = self.best_model.predict(patient_scaled)[0]
        probability = self.best_model.predict_proba(patient_scaled)[0]
        
        print("\n" + "=" * 80)
        print("PREDICTION FOR NEW PATIENT")
        print("=" * 80)
        print(f"\nPrediction: {'HEART DISEASE DETECTED' if prediction == 1 else 'NO HEART DISEASE'}")
        print(f"Confidence: {probability[prediction] * 100:.2f}%")
        print(f"Probability of No Disease: {probability[0] * 100:.2f}%")
        print(f"Probability of Heart Disease: {probability[1] * 100:.2f}%")
        
        return prediction, probability
    
    def get_feature_names(self):
        """Get the list of feature names in order"""
        return list(self.X_train.columns)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Initialize detector with your CSV file
    detector = HeartDiseaseDetector('heart_disease.csv')  # Change filename as needed
    
    # Step 1: Explore data
    detector.explore_data()
    
    # Step 2: Visualize patterns
    detector.visualize_data()
    
    # Step 3: Preprocess
    detector.preprocess_data()
    
    # Step 4: Train models
    results = detector.train_models()
    
    # Step 5: Evaluate best model
    detector.evaluate_best_model(results)
    
    # Step 6: Show feature names for predictions
    print("\n" + "=" * 80)
    print("FEATURE NAMES FOR PREDICTIONS")
    print("=" * 80)
    feature_names = detector.get_feature_names()
    print(f"\nYour dataset has {len(feature_names)} features:")
    for i, name in enumerate(feature_names, 1):
        print(f"  {i}. {name}")
    
    # Step 7: Example prediction for a new patient
    # Create a sample patient with the correct number of features
    print("\n" + "=" * 80)
    print("EXAMPLE PREDICTION")
    print("=" * 80)
    
    # Use the mean values from training data as an example
    sample_patient = detector.X_train.iloc[0].values.tolist()
    print(f"\nUsing sample patient data (first patient from training set):")
    for name, value in zip(feature_names, sample_patient):
        print(f"  {name}: {value}")
    
    detector.predict_new_patient(sample_patient)
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)