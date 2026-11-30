from Regression.data_preprocessing_regression_reg import db_connection_1,required_data,split
from Regression.models_regression import decision,linear_model,random,metrics

import joblib
from pathlib import Path

def main():

    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)

    df = db_connection_1(
    'ODBC Driver 17 for SQL Server',
    r'localhost\SQLEXPRESS',
    'vendor_invoice',
    'freight_dataset'
    )

    input,output = required_data(df)

    x_train,x_test,y_train,y_test = split(input,output)

    lr_model = linear_model(x_train,y_train)
    decision_model = decision(x_train,y_train)
    random_forest_model = random(x_train,y_train)

    result = []

    result.append(metrics(x_test,y_test,lr_model,"Linear_Model"))
    result.append(metrics(x_test,y_test,decision_model,"Decision_Model"))
    result.append(metrics(x_test,y_test,random_forest_model,"random_forest_Model"))


    best_model_info = min(result, key=lambda x: x["mae"])
    best_model_name = best_model_info["model_name"]

    best_model = {
    "Linear_Model": lr_model,
    "Decision_Model": decision_model,
    "random_forest_Model": random_forest_model
}[best_model_name]


    model_path = model_dir / "freight_cost_model.pkl"
    joblib.dump(best_model,model_path)

    print("Model_Name = ",best_model_name)
    print("model_path = ",model_path)


main()
