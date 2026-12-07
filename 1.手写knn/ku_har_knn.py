import pandas as pd
import numpy as np

df = pd.read_csv("KU-HAR_v1.0_frequency_features.csv")
print("形状:", df.shape)
print("列名（前10个）:", list(df.columns)[:10])
print("列名（后5个）:", list(df.columns)[-5:])
print(df.head(3))