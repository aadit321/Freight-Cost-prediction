import pandas as pd
import joblib

MODEL_PATH = "models/Flag_classification.pkl"
SCALE_PATH = "models/scale.pkl"

def load_model(model_path:str = MODEL_PATH):

    with open(model_path,'rb') as f:
        model = joblib.load(f)
    return model
def load_scale(scale_path:str = SCALE_PATH):

    with open(scale_path,'rb') as f:
        scale = joblib.load(f)
    return scale

def predicting_flag(input_data):

    input_data = pd.DataFrame(input_data)

    scale = load_scale()
    scaled_data = scale.transform(input_data)

    model = load_model()
    input_data['Predicted_Flag'] = model.predict(scaled_data)

    return input_data


if __name__ == '__main__':
    sample_data = {"invoice_quantity":[6,15,1935],"invoice_dollars":[214,140.55,15527.250000],"freight":[3.5,8.5,429.200012],"days_po_to_invoice":[14,16,14],"total_barand":[1,3,89],"total_item_quantity":[6,15,1935],"total_item_dollars":[214.25,140,15527.249949],"avg_receiving_delay":[12,10,8]}

    prediction = predicting_flag(sample_data)

    print(prediction)