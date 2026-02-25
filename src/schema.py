from pydantic import BaseModel
from typing import Literal

class LoanApplication(BaseModel):
    person_income: float
    person_age: int
    person_emp_length: float
    cb_person_cred_hist_length: float
    cb_person_default_on_file: Literal["Y", "N"]
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float

    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE"]
    loan_intent: Literal[
        "DEBTCONSOLIDATION",
        "EDUCATION",
        "HOMEIMPROVEMENT",
        "MEDICAL",
        "VENTURE"
    ]
    loan_grade: Literal["A", "B", "C", "D", "E"]