import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import seaborn as sns
from sklearn.preprocessing import StandardScaler

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# 데이터 불러오기
data = fetch_california_housing()
x = data.data
y = data.target

df = pd.DataFrame(x, columns=data.feature_names)
df["Price"] = y

# 데이터 저장
df.to_csv("california_housing.csv", index=False)

# 데이터 정보 확인
print(df.columns)
print(df.info())

print("\nshape")
print(df.shape)

print("\ndescribe")
print(df.describe())

print("\nNAN")
print(df.isna().sum())

cor = df.corr()
print("\nCORR\n",cor)


# 데이터 전처리
# 캘리포니아 사회복지부 시스템상 최대 가족원수 15명 제한...? 침실 1 = 최대3명
df = df[
    (df["AveRooms"] < 15) &
    (df["AveBedrms"] < 5) &
    (df["AveOccup"] < 15)
]


# 데이터 탐색
plt.figure(figsize=(10, 10))
sns.histplot(df.Price, bins=50)
plt.title("캘리포니아 집값 분포")
plt.show()

# 데이터 학습준비
X = df.drop(columns=["Price"])
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
#  StandardScaler 적용
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# 모델생성 및 학습
m = LinearRegression()
m.fit(X_train_scaled, y_train)

y_pred = m.predict(X_test_scaled)

# 결과
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)


print("\n평가 결과")
print("MAE" , mae)
print("RMSE", rmse)
print("R2", r2)
