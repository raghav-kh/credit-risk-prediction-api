import pandas as pd
from sklearn.model_selection import train_test_split
# for separating the data
from sklearn.compose import ColumnTransformer
# used to apply different preprocessing to different columns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
# StandardScaler for numerical features and onehotencoder for categorical ones
from sklearn.impute import SimpleImputer
# for missing data management
from sklearn.pipeline import Pipeline
# for implementing imbalanced datasets and creating pipeline so that data leakage do not happen
from imblearn.over_sampling import SMOTE
# address skewed data where one class dominates , helping algo learn minority class
from config import TARGET_COLUMN, TEST_SIZE, RANDOM_STATE
def split_data(df: pd.DataFrame):
    x=df.drop(columns=[TARGET_COLUMN])
    y=df[TARGET_COLUMN]
    return train_test_split (
        x,y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
        )
def build_preprocessing_pipeline(numerical_features, categorical_features):
    numeric_pipeline =Pipeline(steps=[
        ("imputer",SimpleImputer(strategy="median")),
        ("scaler",StandardScaler())
    ])
    categorical_pipeline=Pipeline(steps=[
        ("imputer",SimpleImputer(strategy="most_frequent")),
        ("encoder",OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor =ColumnTransformer(
        transformers=[
            ("num",numeric_pipeline,numerical_features),
            ("cat",categorical_pipeline,categorical_features)
        ]
    )
    return preprocessor
# this handels missing value
# feature scaling
# categorical encoding
# no leakage
# reproducable transformer