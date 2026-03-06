import pandas as pd

# Read the CSV files into DataFrames
df1 = pd.read_csv('driving_log1.csv')
df2 = pd.read_csv('driving_log2.csv')

# Concatenate the DataFrames
# ignore_index=True resets the row indices sequentially in the new DataFrame
merged_df = pd.concat([df1, df2], ignore_index=True)

# Save the result to a new CSV file
merged_df.to_csv('driving_log.csv', index=False)