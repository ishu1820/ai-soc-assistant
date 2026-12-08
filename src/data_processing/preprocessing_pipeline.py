# encoding, imputing and scaling
'''
This file will implement:
- Numerical imputation.
- Categorical imputation.
- One-hot encoding.
- Numerical scaling.
- ColumnTransformer.
- Reusable preprocessing pipeline.
'''


from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler

# BUILD PREPROCESSING PIPELINE

def build_preprocessor(numeric_cols,categorical_cols,scale_numeric=True):

    # 1. NUMERICAL PIPELINE

    numerical_steps = [("imputer",SimpleImputer(strategy="median"))]

    if scale_numeric:
        numerical_steps.append(("scaler",StandardScaler()))

    numerical_pipeline = Pipeline(steps=numerical_steps)

    # 2. CATEGORICAL PIPELINE
    

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer",SimpleImputer(strategy="constant",fill_value="unknown")),
            ("encoder",OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    # 3. COMBINE BOTH PIPELINES

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical",numerical_pipeline,numeric_cols),
            ("categorical",categorical_pipeline,categorical_cols)
        ],
        remainder="drop"
    )

    return preprocessor
