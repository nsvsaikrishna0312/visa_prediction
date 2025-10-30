from django.shortcuts import render
import joblib
import numpy as np
import os
import pandas as pd  # Import pandas
from django.conf import settings

# Load the saved pipeline (model + preprocessor)
#model_path = os.path.join(settings.BASE_DIR, 'predictor', 'model_pipeline1.pkl')  # Updated model path
model_path = os.path.join(settings.BASE_DIR, 'predictor', 'model_pipeline2.pkl')  # Updated model path

pipeline = joblib.load(model_path)

def predict_status(request):
    if request.method == 'POST':
        # Get form values (actual values, no need to encode them manually)
        continent = request.POST['continent']
        education_of_employee = request.POST['education_of_employee']
        has_job_experience = request.POST['has_job_experience']
        requires_job_training = request.POST['requires_job_training']
        no_of_employees = int(request.POST['no_of_employees'])
        yr_of_estab = int(request.POST['yr_of_estab'])
        region_of_employment = request.POST['region_of_employment']
        prevailing_wage = float(request.POST['prevailing_wage'])
        unit_of_wage = request.POST['unit_of_wage']
        full_time_position = request.POST['full_time_position']

        # Create a DataFrame from the input data
        input_data = pd.DataFrame({
            'continent': [continent],
            'education_of_employee': [education_of_employee],
            'has_job_experience': [has_job_experience],
            'requires_job_training': [requires_job_training],
            'no_of_employees': [no_of_employees],
            'yr_of_estab': [yr_of_estab],
            'region_of_employment': [region_of_employment],
            'prevailing_wage': [prevailing_wage],
            'unit_of_wage': [unit_of_wage],
            'full_time_position': [full_time_position]
        })

        # Use the pipeline to make a prediction
        prediction = pipeline.predict(input_data)
        print(prediction)
        # Interpret the prediction result
        if prediction == 'Certified':
            result = "acceptable"
        else:
            result = "not-acceptable"

        print(result)

        return render(request, 'result.html', {'result': result})

    return render(request, 'index.html')
