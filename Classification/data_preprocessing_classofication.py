import pandas as pd
import pypyodbc as odbc
import joblib
from scipy.stats import ttest_ind
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,MinMaxScaler

def db_connection(DRIVER_NAME,SERVER_NAME,DATABASE_NAME):
    connection = f"""DRIVER={{{DRIVER_NAME}}};
                SERVER={SERVER_NAME};
                DATABASE={DATABASE_NAME};
                Trusted_Connection=yes;""" 
    conn = odbc.connect(connection)

    df = pd.read_sql("""
SELECT
    p.ponumber,
    COUNT(p.brand) AS total_barand,
    SUM(p.quantity) AS total_item_quantity,
    SUM(p.dollars) AS total_item_dollars,
    AVG(DATEDIFF(DAY, p.podate, p.receivingdate)) AS avg_receiving_delay
FROM purchases_dataset p
GROUP BY p.ponumber;
""",conn)
    invoice =pd.read_sql("""
SELECT
    vi.PONumber,
    vi.Quantity AS invoice_quantity,
    vi.Dollars AS invoice_dollars,
    vi.Freight,
    DATEDIFF(DAY, vi.PODate, vi.InvoiceDate) AS days_po_to_invoice,
    DATEDIFF(DAY, vi.InvoiceDate, vi.PayDate) AS days_to_pay
FROM freight_dataset vi;
""", conn)
    merged_df = pd.merge(invoice, df, on='ponumber', how='left')

    merged_df = merged_df.drop('ponumber', axis=1)


    return merged_df

def flag(row):
    if(abs(row['invoice_dollars']-row['total_item_dollars']) > 5):
        return 1
    if(row['avg_receiving_delay']>8):
        return 1
    else:
        return 0
    
def label(merged_df):
    merged_df['Flag_invoice'] = merged_df.apply(flag,axis=1)
    
    return merged_df

def selecting_significant_features(merged_df):
    metrics = ['invoice_quantity','invoice_dollars','freight','days_po_to_invoice','days_to_pay','total_barand','total_item_quantity','total_item_dollars','avg_receiving_delay']

    flagged = merged_df[merged_df['Flag_invoice']==1]
    normal = merged_df[merged_df['Flag_invoice']==0]

    significant_features = []
    non_significant_features = []
    results = []

    for metric in metrics:
        flagged_mean = flagged[metric].mean()
        normal_mean = normal[metric].mean()

        t_stat, p_value = ttest_ind(
        flagged[metric].dropna(),
        normal[metric].dropna(),
        equal_var=False
        )

        if p_value < 0.05:
            significant_features.append(metric)
            results.append({
        "metric": metric,
        "flagged_mean": round(flagged_mean, 2),
        "normal_mean": round(normal_mean, 2),
        "p_value": round(p_value, 3)
    })
        else:
            non_significant_features.append(metric)

    return significant_features


def splitting_data(merged_df,significant_features):
    x = merged_df[significant_features]
    y = merged_df[['Flag_invoice']]

    return train_test_split(x,y,test_size=0.2)

def scaling(x_train,x_test):
    scale = StandardScaler()
    x_train_scaled = scale.fit_transform(x_train)
    x_test_scaled = scale.transform(x_test)


    joblib.dump(scale,"models/scale.pkl")
    return x_train_scaled,x_test_scaled

