import joblib
import numpy as np

save_path = r"C:\Users\sivan\Desktop\ML_DATASET\VOTING\VOTING_CLASSIFIER\VC_CLASSIFIER_SAVED_MODEL(TITANIC_SURVIVE_CLASS).pkl"

# MODEL:
# ===================================================================
model = joblib.load(save_path)

user_input = input("ENTER_VALUES_IN_NOS == > PassengerId', 'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Ticket','Fare', 'Cabin', 'Embarked\n  ")

# CPNVERT_STRING_TO_ARRAY:
# ======================================================================
user_input =np.array(list(map(float,user_input.split(","))))

# CONVERT_1DIA_TO_2DIA:
# ==================================================================
user_input =user_input.reshape(1,-1)

# MODEL_PREDICT:
# =================================================================
prediction = model.predict(user_input)

if prediction[0] == 1:
    print("Survived")
else:
    print("Not Survived")