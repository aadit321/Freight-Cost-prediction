from Classification.data_preprocessing_classofication import db_connection,label,selecting_significant_features,scaling,splitting_data
from Classification.model_classification import logetic_train,decision_train,random_train,evaluetemodel
import joblib
from pathlib import Path
def main():

    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    
    print("For Classification Model")

    DRIVER_NAME = 'ODBC Driver 17 for SQL Server'
    SERVER_NAME = r'localhost\SQLEXPRESS'
    DATABASE_NAME = "vendor_invoice"

    merged_df = db_connection(DRIVER_NAME,SERVER_NAME,DATABASE_NAME)

    merged_df = label(merged_df)
    

    significant_features = selecting_significant_features(merged_df)

    x_train,x_test,y_train,y_test = splitting_data(merged_df,significant_features)

    x_train_scaled,x_test_scaled = scaling(x_train,x_test)

    model1 = logetic_train(x_train_scaled,y_train)
    model2 = decision_train(x_train_scaled,y_train)
    model3 = random_train(x_train_scaled,y_train)

    result = []

    result.append(evaluetemodel(model1,x_test_scaled,y_test,"LogesticReggression"))  
    result.append(evaluetemodel(model2,x_test_scaled,y_test,"DecisionTreeClassifier"))
    result.append(evaluetemodel(model3,x_test_scaled,y_test,"randomForestClassifier"))

    best_model_info = max(result, key=lambda x: x["accuracy_score"])
    best_model_name = best_model_info["model_name"]

    best_model = {
    "LogesticReggression": model1,
    "DecisionTreeClassifier": model2,
    "randomForestClassifier": model3
    }[best_model_name]

    model_path = model_dir / "Flag_classification.pkl"
    joblib.dump(best_model,model_path)