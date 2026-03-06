import pandas as pd

new_headers = ['Center', 'Left', 'Right', 'Steering', 'Throttle', 'Brake', 'Speed', 'u1', 'u2', 'u3', 'u4']
df = pd.read_csv("driving_log.csv", header = None)
df.columns = new_headers
df.to_csv("driving_log.csv")

print(df.head())