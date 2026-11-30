import pypyodbc as odbc
import pandas as pd
from sklearn.model_selection import train_test_split

def db_connection_1(DRIVER_NAME, SERVER_NAME, DATABASE_NAME, table_name):
    conn_str = f"""
    DRIVER={{{DRIVER_NAME}}};
    SERVER={SERVER_NAME};
    DATABASE={DATABASE_NAME};
    Trusted_Connection=yes;
    """

    conn = odbc.connect(conn_str)   
    print("Connection successful!")

    df = pd.read_sql(f"SELECT * FROM {table_name}",conn)
    return df

def required_data(df: pd.DataFrame):
    x = df[['dollars','quantity']]
    y = df[['freight']]

    return x,y

def split(input: pd.DataFrame,output: pd.DataFrame):
    return train_test_split(input,output,test_size=0.2,random_state=42)







