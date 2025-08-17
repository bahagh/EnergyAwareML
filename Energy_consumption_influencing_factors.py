from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from codecarbon import EmissionsTracker
import mlflow
import mlflow.sklearn
import pandas as pd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier,StackingClassifier ,RandomForestClassifier, AdaBoostClassifier , VotingClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from lightgbm import LGBMClassifier
from codecarbon import EmissionsTracker
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import warnings # ignores pink warnings 
warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score




######################data preparation ##############################
# Load dataset
dforiginal = pd.read_csv("./dataset.csv")


# Data Preparation

########################################
column_mappings = {
    'Marital status': {
        1: 'Single', 2: 'Married', 3: 'Widower', 4: 'Divorced', 
        5: 'Facto union', 6: 'Legally separated'
    },
    'Application mode': {
        1: '1st phase—general contingent', 2: 'Ordinance No. 612/93', 
        3: '1st phase—special contingent (Azores Island)', 4: 'Holders of other higher courses',
        5: 'Ordinance No. 854-B/99', 6: 'International student (bachelor)', 
        7: '1st phase—special contingent (Madeira Island)', 8: '2nd phase—general contingent', 
        9: '3rd phase—general contingent', 10: 'Ordinance No. 533-A/99, item b2) (Different Plan)', 
        11: 'Ordinance No. 533-A/99, item b3 (Other Institution)', 12: 'Over 23 years old', 
        13: 'Transfer', 14: 'Change in course', 15: 'Technological specialization diploma holders', 
        16: 'Change in institution/course', 17: 'Short cycle diploma holders', 
        18: 'Change in institution/course (International)'
    },
    
    'Course': {
        1: 'Biofuel Production Technologies', 2: 'Animation and Multimedia Design', 
        3: 'Social Service (evening attendance)', 4: 'Agronomy', 
        5: 'Communication Design', 6: 'Veterinary Nursing', 
        7: 'Informatics Engineering', 8: 'Equiniculture', 9: 'Management', 
        10: 'Social Service', 11: 'Tourism', 12: 'Nursing', 
        13: 'Oral Hygiene', 14: 'Advertising and Marketing Management', 
        15: 'Journalism and Communication', 16: 'Basic Education', 
        17: 'Management (evening attendance)'
    },
#    'Daytime/evening attendance': {
#        1: 'daytime', 0: 'evening'
#    },
    'Previous qualification': {
        1: 'Secondary education', 2: 'Higher education—bachelor’s degree', 
        3: 'Higher education—degree', 4: 'Higher education—master’s degree', 
        5: 'Higher education—doctorate', 6: 'Frequency of higher education', 
        7: '12th year of schooling—not completed', 8: '11th year of schooling—not completed', 
        9: 'Other—11th year of schooling', 10: '10th year of schooling', 
        11: '10th year of schooling—not completed', 12: 'Basic education 3rd cycle (9th/10th/11th year) or equivalent',
        13: 'Basic education 2nd cycle (6th/7th/8th year) or equivalent', 
        14: 'Technological specialization course', 15: 'Higher education—degree (1st cycle)', 
        16: 'Professional higher technical course', 17: 'Higher education—master’s degree (2nd cycle)'
    },
    'Nacionality': {
        1: 'Portuguese', 2: 'German', 3: 'Spanish', 4: 'Italian', 5: 'Dutch', 
        6: 'English', 7: 'Lithuanian', 8: 'Angolan', 9: 'Cape Verdean', 
        10: 'Guinean', 11: 'Mozambican', 12: 'Santomean', 13: 'Turkish', 
        14: 'Brazilian', 15: 'Romanian', 16: 'Moldova (Republic of)', 
        17: 'Mexican', 18: 'Ukrainian', 19: 'Russian', 20: 'Cuban', 
        21: 'Colombian'
    },
    "Mother's qualification": {
        1: 'Secondary Education—12th Year of Schooling or Equivalent', 2: 'Higher Education—bachelor’s degree', 
        3: 'Higher Education—degree', 4: 'Higher Education—master’s degree', 5: 'Higher Education—doctorate', 
        6: 'Frequency of Higher Education', 7: '12th Year of Schooling—not completed', 
        8: '11th Year of Schooling—not completed', 9: '7th Year (Old)', 10: 'Other—11th Year of Schooling', 
        11: '2nd year complementary high school course', 12: '10th Year of Schooling', 13: 'General commerce course', 
        14: 'Basic Education 3rd Cycle (9th/10th/11th Year) or Equivalent', 
        15: 'Complementary High School Course', 16: 'Technical-professional course', 
        17: 'Complementary High School Course—not concluded', 18: '7th year of schooling', 
        19: '2nd cycle of the general high school course', 20: '9th Year of Schooling—not completed', 
        21: '8th year of schooling', 22: 'General Course of Administration and Commerce', 
        23: 'Supplementary Accounting and Administration', 24: 'Unknown', 25: 'Cannot read or write', 
        26: 'Can read without having a 4th year of schooling', 27: 'Basic education 1st cycle (4th/5th year) or equivalent', 
        28: 'Basic Education 2nd Cycle (6th/7th/8th Year) or equivalent', 29: 'Technological specialization course', 
        30: 'Higher education—degree (1st cycle)', 31: 'Specialized higher studies course', 
        32: 'Professional higher technical course', 33: 'Higher Education—master’s degree (2nd cycle)', 
        34: 'Higher Education—doctorate (3rd cycle)'
    },
    "Father's qualification": {
        1: 'Secondary Education—12th Year of Schooling or Equivalent', 2: 'Higher Education—bachelor’s degree', 
        3: 'Higher Education—degree', 4: 'Higher Education—master’s degree', 5: 'Higher Education—doctorate', 
        6: 'Frequency of Higher Education', 7: '12th Year of Schooling—not completed', 
        8: '11th Year of Schooling—not completed', 9: '7th Year (Old)', 10: 'Other—11th Year of Schooling', 
        11: '2nd year complementary high school course', 12: '10th Year of Schooling', 13: 'General commerce course', 
        14: 'Basic Education 3rd Cycle (9th/10th/11th Year) or Equivalent', 
        15: 'Complementary High School Course', 16: 'Technical-professional course', 
        17: 'Complementary High School Course—not concluded', 18: '7th year of schooling', 
        19: '2nd cycle of the general high school course', 20: '9th Year of Schooling—not completed', 
        21: '8th year of schooling', 22: 'General Course of Administration and Commerce', 
        23: 'Supplementary Accounting and Administration', 24: 'Unknown', 25: 'Cannot read or write', 
        26: 'Can read without having a 4th year of schooling', 27: 'Basic education 1st cycle (4th/5th year) or equivalent', 
        28: 'Basic Education 2nd Cycle (6th/7th/8th Year) or equivalent', 29: 'Technological specialization course', 
        30: 'Higher education—degree (1st cycle)', 31: 'Specialized higher studies course', 
        32: 'Professional higher technical course', 33: 'Higher Education—master’s degree (2nd cycle)', 
        34: 'Higher Education—doctorate (3rd cycle)'
    },
    "Mother's occupation": {
        1: 'Student',
        2: 'Representatives of the Legislative Power and Executive Bodies, Directors, Directors and Executive Managers',
        3: 'Specialists in Intellectual and Scientific Activities',
        4: 'Intermediate Level Technicians and Professions',
        5: 'Administrative staff',
        6: 'Personal Services, Security and Safety Workers, and Sellers',
        7: 'Farmers and Skilled Workers in Agriculture, Fisheries, and Forestry',
        8: 'Skilled Workers in Industry, Construction, and Craftsmen',
        9: 'Installation and Machine Operators and Assembly Workers',
        10: 'Unskilled Workers',
        11: 'Armed Forces Professions',
        12: 'Other Situation',
        13: '(blank)',
        14: 'Armed Forces Officers',
        15: 'Armed Forces Sergeants',
        16: 'Other Armed Forces personnel',
        17: 'Directors of administrative and commercial services',
        18: 'Hotel, catering, trade, and other services directors',
        19: 'Specialists in the physical sciences, mathematics, engineering, and related techniques',
        20: 'Health professionals',
        21: 'Teachers',
        22: 'Specialists in finance, accounting, administrative organization, and public and commercial relations',
        23: 'Intermediate level science and engineering technicians and professions',
        24: 'Technicians and professionals of intermediate level of health',
        25: 'Intermediate level technicians from legal, social, sports, cultural, and similar services',
        26: 'Information and communication technology technicians',
        27: 'Office workers, secretaries in general, and data processing operators',
        28: 'Data, accounting, statistical, financial services, and registry-related operators',
        29: 'Other administrative support staff',
        30: 'Personal service workers',
        31: 'Sellers',
        32: 'Personal care workers and the like',
        33: 'Protection and security services personnel',
        34: 'Market-oriented farmers and skilled agricultural and animal production workers',
        35: 'Farmers, livestock keepers, fishermen, hunters and gatherers, and subsistence',
        36: 'Skilled construction workers and the like, except electricians',
        37: 'Skilled workers in metallurgy, metalworking, and similar',
        38: 'Skilled workers in electricity and electronics',
        39: 'Workers in food processing, woodworking, and clothing and other industries and crafts',
        40: 'Fixed plant and machine operators',
        41: 'Assembly workers',
        42: 'Vehicle drivers and mobile equipment operators',
        43: 'Unskilled workers in agriculture, animal production, and fisheries and forestry',
        44: 'Unskilled workers in extractive industry, construction, manufacturing, and transport',
        45: 'Meal preparation assistants',
        46: 'Street vendors (except food) and street service providers'
    },    
    "Father's occupation": {
        1: 'Student',
        2: 'Representatives of the Legislative Power and Executive Bodies, Directors, Directors and Executive Managers',
        3: 'Specialists in Intellectual and Scientific Activities',
        4: 'Intermediate Level Technicians and Professions',
        5: 'Administrative staff',
        6: 'Personal Services, Security and Safety Workers, and Sellers',
        7: 'Farmers and Skilled Workers in Agriculture, Fisheries, and Forestry',
        8: 'Skilled Workers in Industry, Construction, and Craftsmen',
        9: 'Installation and Machine Operators and Assembly Workers',
        10: 'Unskilled Workers',
        11: 'Armed Forces Professions',
        12: 'Other Situation',
        13: '(blank)',
        14: 'Armed Forces Officers',
        15: 'Armed Forces Sergeants',
        16: 'Other Armed Forces personnel',
        17: 'Directors of administrative and commercial services',
        18: 'Hotel, catering, trade, and other services directors',
        19: 'Specialists in the physical sciences, mathematics, engineering, and related techniques',
        20: 'Health professionals',
        21: 'Teachers',
        22: 'Specialists in finance, accounting, administrative organization, and public and commercial relations',
        23: 'Intermediate level science and engineering technicians and professions',
        24: 'Technicians and professionals of intermediate level of health',
        25: 'Intermediate level technicians from legal, social, sports, cultural, and similar services',
        26: 'Information and communication technology technicians',
        27: 'Office workers, secretaries in general, and data processing operators',
        28: 'Data, accounting, statistical, financial services, and registry-related operators',
        29: 'Other administrative support staff',
        30: 'Personal service workers',
        31: 'Sellers',
        32: 'Personal care workers and the like',
        33: 'Protection and security services personnel',
        34: 'Market-oriented farmers and skilled agricultural and animal production workers',
        35: 'Farmers, livestock keepers, fishermen, hunters and gatherers, and subsistence',
        36: 'Skilled construction workers and the like, except electricians',
        37: 'Skilled workers in metallurgy, metalworking, and similar',
        38: 'Skilled workers in electricity and electronics',
        39: 'Workers in food processing, woodworking, and clothing and other industries and crafts',
        40: 'Fixed plant and machine operators',
        41: 'Assembly workers',
        42: 'Vehicle drivers and mobile equipment operators',
        43: 'Unskilled workers in agriculture, animal production, and fisheries and forestry',
        44: 'Unskilled workers in extractive industry, construction, manufacturing, and transport',
        45: 'Meal preparation assistants',
        46: 'Street vendors (except food) and street service providers'
    },  

#    'Displaced': {
#        1: 'yes', 0: 'no'
#    },
#    'Educational special needs': {
#        1: 'yes', 0: 'no'
#    },
#    'Debtor': {
#        1: 'yes', 0: 'no'
#    },
#    'Tuition fees up to date': {
#        1: 'yes', 0: 'no'
#    },
#    'Gender': {
#        1: 'male', 0: 'female'
#    },
#    'Scholarship holder': {
#        1: 'yes', 0: 'no'
#    },
#    'International': {
#        1: 'yes', 0: 'no'
#    }
}

# Assuming df is your DataFrame, apply the mapping to the columns
for column, mapping in column_mappings.items():
    dforiginal[column] = dforiginal[column].map(mapping).fillna(dforiginal[column])
########################################





# Correct typographical error for nationality
dforiginal.rename(columns={'Nacionality': 'Nationality'}, inplace=True)

# Remove rows where Target is 'Enrolled'
dff = dforiginal[dforiginal['Target'] != 'Enrolled'].reset_index(drop=True)

# Encode Target column
dff["Target"] = dff["Target"].map({"Graduate": 0, "Dropout": 1})

X = dff.drop(columns=['Target'])  # Feature columns
y = dff['Target']  # Target column

# Columns to scale
columns_to_scale = [
    "Application order", "Age at enrollment", "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)", "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)", "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)", "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)"
]
# columns to encode
tobe_ohencoded_columns = [
    "Marital status", "Application mode", "Course", "Nationality", "Mother's qualification", 
    "Father's qualification", "Mother's occupation", "Father's occupation" , "Previous qualification"
]

#One hot encoding

X[tobe_ohencoded_columns] = X[tobe_ohencoded_columns].fillna('Unknown')
# Initialize the OneHotEncoder
ohe = OneHotEncoder(drop='first' , sparse=False)
# Create a ColumnTransformer to apply the encoder only to the specified columns
preprocessor = ColumnTransformer(
    transformers=[
        ('onehot', ohe, tobe_ohencoded_columns)
    ]  # Keep the other columns as they are
)

# Fit and transform the data
df_encoded = pd.DataFrame(preprocessor.fit_transform(X), columns=preprocessor.get_feature_names())
X = X.drop(columns=tobe_ohencoded_columns)
X = X.join(df_encoded)

# Scale features
scaler = MinMaxScaler()
X[columns_to_scale] = scaler.fit_transform(X[columns_to_scale])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=10)

# Feature selection
# Variance Threshold
variance_filter = VarianceThreshold(threshold=0)
X_train_filtered = variance_filter.fit_transform(X_train)
X_test_filtered = variance_filter.transform(X_test)

# SelectKBest with ANOVA F-statistic
kbest = SelectKBest(score_func=f_classif, k=12)
X_train_selected = kbest.fit_transform(X_train_filtered, y_train)
X_test_selected = kbest.transform(X_test_filtered)

# Show scores of each feature
selected_feature_indices = kbest.get_support(indices=True)
selected_feature_names = X_train.columns[variance_filter.get_support()][selected_feature_indices]
scores = pd.DataFrame(kbest.scores_[selected_feature_indices], index=selected_feature_names, columns=["Score"])
#####################################################################
# Factor configurations for experiments
factor_configs = [
    {"name": "Complexity: Small", "hidden_layer_sizes": (50,), "max_iter": 500},
    {"name": "Complexity: Large", "hidden_layer_sizes": (100, 100), "max_iter": 500},
    {"name": "Iterations: 300", "hidden_layer_sizes": (100,), "max_iter": 300},
    {"name": "Iterations: 1000", "hidden_layer_sizes": (100,), "max_iter": 1000},
    {"name": "Early Stopping Enabled", "hidden_layer_sizes": (100,), "max_iter": 900, "early_stopping": True},
    {"name": "Pruning: Shallow Network", "hidden_layer_sizes": (25,), "max_iter": 500},
]

# MLflow experiment setup
mlflow.set_experiment("Energy Optimization Factors")


# Test size values to experiment with
test_sizes = [0.2, 0.3, 0.4]

metrics_data = []  # To store experiment results

for test_size in test_sizes:
    # Train-test split for the current test size
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=10)
    
    # Apply Variance Threshold
    X_train_filtered = variance_filter.fit_transform(X_train)
    X_test_filtered = variance_filter.transform(X_test)
    
    # Apply SelectKBest
    X_train_selected = kbest.fit_transform(X_train_filtered, y_train)
    X_test_selected = kbest.transform(X_test_filtered)
    
    for config in factor_configs:
        with mlflow.start_run(run_name=f"{config['name']} - Test Size: {test_size}"):
            # Initialize the model with the current config
            model = MLPClassifier(
                hidden_layer_sizes=config["hidden_layer_sizes"],
                max_iter=config["max_iter"],
                early_stopping=config.get("early_stopping", False),
            )
            
            # Track energy consumption
            tracker = EmissionsTracker()
            tracker.start()
            
            # Train the model
            model.fit(X_train_selected, y_train)
            
            # Stop the energy tracker
            emissions = tracker.stop()
            kwh_consumption = emissions / 0.233  # Convert emissions to kWh
            
            # Evaluate the model
            y_pred_proba = model.predict_proba(X_test_selected)[:, 1]
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            
            # Log parameters and metrics to MLflow
            mlflow.log_params({
                "hidden_layer_sizes": config["hidden_layer_sizes"],
                "max_iter": config["max_iter"],
                "early_stopping": config.get("early_stopping", False),
                "test_size": test_size,
            })
            mlflow.log_metric("ROC-AUC Score", roc_auc)
            mlflow.log_metric("Emissions kg CO2", emissions)
            mlflow.log_metric("Energy Consumption kWh", kwh_consumption)
            
            # Save metrics for further analysis
            metrics_data.append({
                "Experiment": config["name"],
                "Test Size": test_size,
                "Hidden Layer Sizes": config["hidden_layer_sizes"],
                "Max Iterations": config["max_iter"],
                "Early Stopping": config.get("early_stopping", False),
                "Emissionskg CO2": emissions,
                "Energy Consumption (kWh)": kwh_consumption,
                "ROC-AUC Score": roc_auc,
            })
            
            print(f"Test Size {test_size} - Experiment {config['name']} - "
                  f"Emissions: {emissions:.6f} kg CO2, Energy: {kwh_consumption:.6f} kWh, ROC-AUC: {roc_auc:.4f}")
