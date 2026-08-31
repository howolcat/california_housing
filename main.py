import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import seaborn as sns

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")


# 데이터 정보 확인
print(train.columns)

print("shape")
print(train.shape)
print(test.shape)

print("describe")
print(train.describe())
print(test.describe())

print("nan")
nan_v = train.isna().sum()
nan_v = nan_v[nan_v > 0]
print(nan_v)

print("\ntest_nan")
nan_vt = test.isna().sum()
nan_vt = nan_vt[nan_vt > 0]
print(nan_vt)

# 데이터 탐색
plt.figure(figsize=(10,10))
sns.histplot(x = train["SalePrice"], bins=50)
plt.title("집값 가격 분포")
plt.show()

# 데이터 전처리


