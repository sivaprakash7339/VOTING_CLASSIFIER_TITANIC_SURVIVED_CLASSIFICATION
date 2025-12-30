import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score

# DATA:
# =======================================================
titanic_data = pd.read_csv(r"C:\Users\sivan\Desktop\ML_DATASET\VOTING\VOTING_CLASSIFIER\TITANIC_SURIVIVED_DATA.csv",sep=";")
# print("info",titanic_data.info)
# print("describe",titanic_data.describe)
# print("columns",titanic_data.columns)
# print("isnull",titanic_data.isnull().sum())
# print(titanic_data.head())
print("before_outlier_removing_shape",titanic_data.shape)

# FILLING_NULL_VALEUS & LABEL ENCODING:
# =======================================================
col = titanic_data.columns
# print(col)
for i in col:
    if titanic_data[i].dtypes == "object":
        le =LabelEncoder()
        titanic_data[i] = le.fit_transform(titanic_data[i])


titanic_data["Age"] = titanic_data["Age"].fillna(titanic_data["Age"].mean())
titanic_data["Cabin"] = titanic_data["Cabin"].fillna(titanic_data["Cabin"].mean())
titanic_data["Embarked"] = titanic_data["Embarked"].fillna(titanic_data["Embarked"].mean())
# print("isnull",titanic_data.isnull().sum())

# DATA_SPLIT & TRAIN_TEST_SPLIT
# =====================================================
x = titanic_data.drop(columns=["Survived","Name"],axis=1)
print(x.columns)
y = titanic_data["Survived"]

x_train ,x_test ,y_train ,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

# SCALING:
# =======================================
sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)


# HYPERPARAMETER_TUNNING:
# =======================================================
# DECISION_TREE_TUNNING:
# ========================================================
dt = DecisionTreeClassifier()
param_dt = {"criterion":["gini","entropy"],
         "max_depth":range(1,10),
         "min_samples_split":range(2,100),
         "min_samples_leaf":range(2,100),
         "max_leaf_nodes":range(2,100),}
rs = RandomizedSearchCV(estimator=dt, param_distributions=param_dt,n_iter=50,random_state=42)
rs.fit(x_train,y_train)
best_model_dt = rs.best_estimator_

# LOGESTIC_REGRESSSION_TUNNING:
# =============================================================
lo = LogisticRegression()
param_lo = {"C" : np.arange(0.0001,1.0,),
         "penalty":["l1","l2"],
         "solver":["liblinear"],
         "max_iter":range(1,100),}
rs = RandomizedSearchCV(estimator=lo,param_distributions=param_lo,n_iter=50,random_state=42)
rs.fit(x_train,y_train)
best_model_lo =rs.best_estimator_

# RANDOM_FOREST_TUNNING:
# ==================================================
rf = RandomForestClassifier()

param_rf = {"n_estimators":range(1,10),
         "max_depth":range(1,100),
         "max_leaf_nodes":range(2,10),
         "min_samples_split":range(2,100),
         "min_samples_leaf":range(2,100),}

rs = RandomizedSearchCV(estimator=rf,param_distributions=param_rf,n_iter=50,random_state=42)
rs.fit(x_train,y_train)
best_model_rf = rs.best_estimator_

# SVC_TUNNING:
# ===============================================
svc =SVC()

param_svc = {
    "C": [0.01, 0.1, 1, 10, 100],
    "kernel": ["linear", "rbf", "poly"],
    "gamma": ["scale", "auto"],
    "degree": [2, 3, 4],
    "probability": [True]
}

rs = RandomizedSearchCV(estimator=svc,param_distributions=param_svc,n_iter=50,random_state=42)
rs.fit(x_train,y_train)
best_model_svc = rs.best_estimator_

dt = best_model_dt
lo = best_model_lo
rf = best_model_rf
sv = best_model_svc


vc =VotingClassifier(estimators=[("dt",dt),("lo",lo),("rf",rf),("svc",sv)],voting="soft")
vc.fit(x_train,y_train)

y_pred = vc.predict(x_test)

# UNDERFITTING & OVERFITTING:
# =================================================
training_accuracy = accuracy_score(y_train , vc.predict(x_train))
print("training accuracy:",training_accuracy)
testing_accuracy = accuracy_score(y_test,y_pred)
print("testing accuracy:",testing_accuracy)


# SAVE_MODEL:
# ============================================================
import joblib
save_path = r"C:\Users\sivan\Desktop\ML_DATASET\VOTING\VOTING_CLASSIFIER\VC_CLASSIFIER_SAVED_MODEL(TITANIC_SURVIVE_CLASS).pkl"

joblib.dump(vc,save_path)

print("MODEL_HAS_SAVED")