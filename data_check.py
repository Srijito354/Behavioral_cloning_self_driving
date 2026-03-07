import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("driving_log.csv")
plt.hist(df["Steering"], bins=50)
plt.show()