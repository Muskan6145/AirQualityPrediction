import pandas as pd

def load_and_clean_data(file_path):
    # Read CSV
    df = pd.read_csv(file_path, sep=";", decimal=",")
    
    # Drop empty last column if it exists
    if df.columns[-1] == '':
        df = df.iloc[:, :-1]
    
    # Convert numeric columns to float
    numeric_cols = df.columns.drop(['Date', 'Time'])
    df[numeric_cols] = df[numeric_cols].apply(lambda x: pd.to_numeric(x, errors='coerce'))
    
    # Drop rows with missing values
    df = df.dropna()
    
    # Optional: encode date/time as numeric features
    df['Year'] = pd.to_datetime(df['Date'], dayfirst=True).dt.year
    df['Month'] = pd.to_datetime(df['Date'], dayfirst=True).dt.month
    df['Day'] = pd.to_datetime(df['Date'], dayfirst=True).dt.day
    df['Hour'] = pd.to_datetime(df['Time'], format="%H.%M.%S").dt.hour
    df['Minute'] = pd.to_datetime(df['Time'], format="%H.%M.%S").dt.minute
    
    # Drop original Date and Time
    df = df.drop(columns=['Date', 'Time'])
    
    return df
