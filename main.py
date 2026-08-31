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

# 데이터 탐색
plt.figure(figsize=(10, 10))
sns.histplot(df.Price, bins=50)
plt.title("캘리포니아 집값 분포")
# plt.show()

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

m = LinearRegression()
m.fit(X_train_scaled, y_train)

y_pred = m.predict(X_test_scaled)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)


print("평과 결과")
print("MAE" , mae)
print("RMSE", rmse)
print("R2", r2)



# - DataFrame 으로 만들어서 현재 경로에 `california_housing.csv` 이름의 파일로 저장
# - 데이터 정보 확인 : 다음 2개 반드시 포함
#     - shape
#     - describe()
# - 결측치 확인
#     - 칼럼별 결측치 갯수 파악할 것
# - 데이터 탐색
#     - 가격의 분포를 히스토그램으로 확인
# - 데이터 학습 준비
#     - 학습용,시험용 분리할 것
#     - `random_state` 는 42 로 고정
#     - `StandardScaler` 적용할 것
# - 모델 학습 예측
#     - `LinearRegression` 모델 만들기
#     - 학습 데이터로 학습 시키기
#     - 결과 예측해보기
# - 평가
#     - 아래 3개 지표 출력
#         - R2
#         - MAE(Mean Absolute Error)
#         - RMSE(Root Mean Squared Error)