import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split  # it is used to split the dataset into train data and test data
from sklearn.linear_model import LogisticRegression  # logistic regression is the combination of the linear model(y=wx+b) and sigmoid function(1/1+e^-y)
from sklearn.compose import ColumnTransformer  # to apply different transformations to different columns of your dataset
from sklearn.preprocessing import OneHotEncoder, StandardScaler,LabelEncoder  # StandardScaler to the numerical features and OneHotEncoder to the categorical ones
from sklearn.metrics import classification_report, confusion_matrix,mean_squared_error   # for evaluating the performance of classification models
from imblearn.over_sampling import SMOTE   # helps to overcome this by generating synthetic examples for the minority class to balance the dataset.
from imblearn.pipeline import Pipeline as ImbPipeline  # same as sklearn.pipeline ,designed to handle imbalanced datasets
import joblib
import warnings

warnings.filterwarnings('ignore')

# Load the dataset
data = pd.read_csv('EasyVisa.csv')

Df=pd.DataFrame(data)


# Filter and clean the data
Df.dropna(inplace=True)

# Define feature set and target
X = Df[['continent','education_of_employee','has_job_experience','requires_job_training',	'no_of_employees','yr_of_estab','region_of_employment','prevailing_wage',	'unit_of_wage','full_time_position']]

Y=Df['case_status']

# Train-test split
Train_X, Test_X, Train_Y, Test_Y = train_test_split(X, Y, test_size=0.1, random_state=2)

# Define categorical and numerical columns
categorical_cols= ['continent',	'education_of_employee','has_job_experience',	'requires_job_training','region_of_employment',	'unit_of_wage','full_time_position']
numerical_cols = ['no_of_employees','yr_of_estab','prevailing_wage']

# Define the preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
        ('num', StandardScaler(), numerical_cols)
    ])

# Build the pipeline with SMOTE and Logistic Regression
pipeline = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=2)),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=2, class_weight='balanced'))
])

# Train the pipeline
pipeline.fit(Train_X, Train_Y)

# Predict on the test data
predictions = pipeline.predict(Test_X)

# Evaluate the model
print("Classification Report:")
print(classification_report(Test_Y, predictions))

# Confusion matrix
print("Confusion Matrix:")
cm = confusion_matrix(Test_Y, predictions)

predictions_series = pd.Series(predictions)
print(predictions_series.value_counts())

l=LabelEncoder()
Test_Y=l.fit_transform(Test_Y)
predictions=l.transform(predictions)
er=mean_squared_error(Test_Y, predictions)
print("mean squared error",er)
# Save the entire pipeline
joblib.dump(pipeline, 'visa_prediction/predictor/model_pipeline2.pkl')
