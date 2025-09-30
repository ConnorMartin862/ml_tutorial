import pandas as pd

df = pd.read_csv('Covid Data.csv')
print(df.head())       # Shows the first 5 rows
print(df.columns)      # Lists all column names
print(df.info())       # Gives a summary of the DataFrame

# Basic Statistics
print('Column means:\n', df.mean())
print('Column medians:\n', df.median())
print('Column standard deviations:\n', df.std())