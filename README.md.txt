## Voting Classifier – Titanic Survival Prediction

This project uses a Voting Classifier ensemble model to predict whether a passenger survived the Titanic disaster.

### Dataset Columns
- PassengerId  
- Pclass  
- Name  
- Sex  
- Age  
- SibSp  
- Parch  
- Ticket  
- Fare  
- Cabin  
- Embarked  
- Survived (target variable)

### Problem Statement
The goal of this project is to classify whether a passenger survived or not based on personal and travel-related features.

### Approach
- Missing values handled using mean imputation
- Categorical features encoded using LabelEncoder
- Features scaled using StandardScaler
- Individual models tuned using RandomizedSearchCV:
  - Decision Tree
  - Logistic Regression
  - Random Forest
  - Support Vector Classifier
- Soft VotingClassifier used to combine all models
- Model evaluated using accuracy score
- Final trained ensemble model saved using joblib

### Model Inference
The saved Voting Classifier model can be reused.
By providing passenger details as input, the model predicts whether the passenger survived or not.

### Saved Model
VC_CLASSIFIER_SAVED_MODEL(TITANIC_SURVIVE_CLASS).pkl
