import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error
import joblib  # Import joblib to save the model
import warnings

warnings.filterwarnings('ignore')

# Load and prepare the data
data = pd.read_csv('h1b_kaggle.csv')
Df = pd.DataFrame(data)

df1 = Df[['CASE_STATUS', 'EMPLOYER_NAME', 'SOC_NAME', 'JOB_TITLE', 'FULL_TIME_POSITION',
          'PREVAILING_WAGE', 'YEAR', 'WORKSITE', 'lon', 'lat']]

selected_columns = df1.loc[(df1['CASE_STATUS'] != 'WITHDRAWN') &
                           (df1['CASE_STATUS'] != 'CERTIFIED-WITHDRAWN')]

selected_columns.dropna(inplace=True)

print(selected_columns.isnull().sum())
print(selected_columns.shape)
print(selected_columns.head())
print(selected_columns['CASE_STATUS'].value_counts())

# Label encode categorical columns
columns_to_encode = ['CASE_STATUS', 'EMPLOYER_NAME', 'SOC_NAME', 'JOB_TITLE',
                     'FULL_TIME_POSITION', 'PREVAILING_WAGE', 'YEAR',
                     'WORKSITE', 'lon', 'lat']

label_encoder = LabelEncoder()

for column in columns_to_encode:
    selected_columns[column] = label_encoder.fit_transform(selected_columns[column].astype(str))

print(selected_columns.head())

# Correlation heatmap
corr = selected_columns.corr()
plt.figure(figsize=(14, 10))
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', linewidths=.5)
plt.title('Correlation Heatmap')
plt.show()

# Train-test split and model training
X = selected_columns[['EMPLOYER_NAME', 'SOC_NAME', 'JOB_TITLE', 'FULL_TIME_POSITION',
                      'PREVAILING_WAGE', 'YEAR', 'WORKSITE', 'lon', 'lat']]
Y = selected_columns['CASE_STATUS']

Train_X, Test_X, Train_Y, Test_Y = train_test_split(X, Y, test_size=0.1, random_state=2)

logic_regression = LogisticRegression()
logic_regression.fit(Train_X, Train_Y)

result_Y = logic_regression.predict(Test_X)

count_1 = np.count_nonzero(result_Y == 1)
count_0 = np.count_nonzero(result_Y == 0)

print("Certified_count:", count_0)
print("Denied:", count_1)

# Calculate error
print("Error:", mean_absolute_error(Test_Y, result_Y))

# Save the model using joblib
joblib.dump(logic_regression, "visa_prediction/predictor/model1.pkl")

print("Model saved as model1.pkl")
