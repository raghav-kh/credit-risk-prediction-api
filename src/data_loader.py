import pandas as pd
from pathlib import Path

def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)
if __name__=="__main__":
    data_path=Path("data/raw/credit_risk_dataset.csv")
    df=load_data(data_path)
    print(df.head())