import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

MODEL_FILE = 'model.pkl'
PIPELINE_FILE = 'pipeline.pkl'

def build_pipeline(num_attribs, cat_attribs):
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    full_pipeline = ColumnTransformer([
        ('num', num_pipeline, num_attribs),
        ('cat', cat_pipeline, cat_attribs)
    ])
    return full_pipeline

if not os.path.exists(MODEL_FILE):
    # Training model
    housing = pd.read_csv('housing.csv')
    housing['income_cat'] = pd.cut(housing['median_income'],
                                   bins=[0.0,1.5, 3.0, 4.5, 6.0, np.inf],
                                   labels=[1,2,3,4,5])
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_index, test_index in split.split(housing, housing['income_cat']):
        test_set = housing.loc[test_index].drop('income_cat', axis=1).to_csv('input.csv', index=False)
        housing = housing.loc[train_index].drop('income_cat', axis=1)

    housing_labels = housing['median_house_value'].copy()
    housing_features = housing.drop('median_house_value', axis=1)

    num_attribs = housing_features.drop('ocean_proximity', axis=1).columns.tolist()
    cat_attribs = ['ocean_proximity']

    pipeline = build_pipeline(num_attribs, cat_attribs)
    housing_prepared = pipeline.fit_transform(housing_features) 

    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, housing_labels)

    # Save madel and pipeline
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    print('Model Trained and Saved !')


else:
    # Inference Phase
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

input_data = pd.read_csv('input.csv')  # Input data for prediction
transformed_input = pipeline.transform(input_data)
predictions = model.predict(transformed_input)
input_data['median_house_value'] = predictions
input_data.to_csv('output.csv', index=False)

print('Inference Complete. Result saved as output.csv !')


print('Prediction process finished !')

# Calculating Accuracy of results
df2 = pd.read_csv('housing.csv').copy()
df3 = pd.read_csv('output.csv')
merged_df = pd.merge(df2, df3, on=['longitude','latitude','housing_median_age','total_rooms','total_bedrooms','population','households','median_income','ocean_proximity'], how='inner')
new_df = merged_df[['median_house_value_x', 'median_house_value_y']]
a = merged_df['median_house_value_x']
b = merged_df['median_house_value_y']
new_df['%age_difference'] = (np.abs(a-b)/a)*100
error_percentage = new_df['%age_difference'].mean()
accuracy = 100-(error_percentage)

print(f'Accuracy of the predictions: {accuracy:.2f}%')
# End of the code