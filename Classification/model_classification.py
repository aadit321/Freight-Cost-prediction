from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score


def logetic_train(x_train_scaled,y_train):
    model1 = LogisticRegression()
    model1.fit(x_train_scaled,y_train)

    return model1

def decision_train(x_train_scaled,y_train):
    model2 = DecisionTreeClassifier()
    model2.fit(x_train_scaled,y_train)

    return model2

def random_train(x_train_scaled,y_train):
    model3 = RandomForestClassifier()
    model3.fit(x_train_scaled,y_train)

    return model3

def evaluetemodel(model,x_test_scaled,y_test,model_name):

    y_pred = model.predict(x_test_scaled)

    score = accuracy_score(y_pred,y_test)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)


    print("Model name = ",model_name)
    print("Accuracy Score = ",score)
    print("Precision Score = ",precision)
    print("recall Score = ",recall)
    print("f1 Score = ",f1)

    print("")

    return {"model_name":model_name,
            "accuracy_score":score,
            "precision_score":precision,
            "f1_score":f1
            }
