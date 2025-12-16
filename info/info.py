import pandas as pd

df = pd.read_csv("Weather Test Data.csv")
rows, columns = df.shape

print(df.describe())

print(f"{rows} rows, {columns} columns")

print(df.columns)

print(df.info())

pd.set_option('display.max_columns', None)
print(df.head(1))




