from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import pandas as pd

def decision(x_train: pd.DataFrame ,y_train: pd.DataFrame):
    model1 = DecisionTreeRegressor(random_state=42,max_depth=4)
    model1.fit(x_train,y_train)
    
    return model1


def linear_model(x_train: pd.DataFrame ,y_train: pd.DataFrame):
    model2 = LinearRegression()
    model2.fit(x_train,y_train)
    
    return model2

def random(x_train: pd.DataFrame ,y_train: pd.DataFrame):
    model3 = RandomForestRegressor(random_state=42)
    model3.fit(x_train,y_train)
    
    return model3

def metrics(x_test: pd.DataFrame,y_test: pd.DataFrame,model,model_name):

    y_pred = model.predict(x_test)

    mae = mean_absolute_error(y_pred,y_test)
    mse = mean_squared_error(y_pred,y_test)
    r2 = r2_score(y_pred,y_test)*100

    print("Model_name =",model_name)
    print("MAE_Score = ",mae)
    print("MSE_Score = ",mse)
    print("R2_Score = ",r2)

    return {"model_name":model_name,
            "mae":mae,
            "mse":mse,
            "r2":r2
            }
