TARGET_COLUMN="loan_status"
TEST_SIZE=0.2
RANDOM_STATE =42

NUMERIC_FEATURES=["person_age",
                  "person_income",
                  "person_emp_length",
                  "loan_amnt",
                  "loan_int_rate",
                  "loan_status",
                  "loan_percent_income",
                  "cb_person_cred_hist_length"]
CATEGORICAL_FEATURES=["person_home_ownership",
                      "loan_intent",
                      "loan_grade",
                      "cb_person_default_on_file"]