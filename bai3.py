import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from pandas.plotting import parallel_coordinates
from sklearn.preprocessing import MinMaxScaler


wine = load_wine()

df = pd.DataFrame(
    wine.data,
    columns=wine.feature_names
)

df["class"] = wine.target

thuoc_tinh = [
    "alcohol",
    "malic_acid",
    "ash",
    "flavanoids",
    "proline"
]

df_ve = df[thuoc_tinh + ["class"]]


scaler = MinMaxScaler()

du_lieu_chuan_hoa = scaler.fit_transform(df_ve[thuoc_tinh])

df_chuan_hoa = pd.DataFrame(
    du_lieu_chuan_hoa,
    columns=thuoc_tinh
)

df_chuan_hoa["class"] = df_ve["class"]


plt.figure(figsize=(10, 6))

parallel_coordinates(
    df_chuan_hoa,
    "class",
    colormap=plt.cm.Set1
)

plt.title("Parallel Coordinates - Wine Dataset")
plt.xlabel("Features")
plt.ylabel("Normalized Value")

plt.show()