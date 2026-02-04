import pandas as pd

def load_users(path):
    return pd.read_csv(path)

def load_events(path):
    return pd.read_csv(path)
