import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


data = pd.read_csv("store_sales.csv")

print("\n Columns in dataset:", data.columns)


data.columns = data.columns.str.lower()


rename_map = {}
if 'sales' not in data.columns:
    for col in data.columns:
        if 'sale' in col:
            rename_map[col] = 'sales'

if 'date' not in data.columns:
    for col in data.columns:
        if 'date' in col:
            rename_map[col] = 'date'

data = data.rename(columns=rename_map)


if 'date' in data.columns:
    data['date'] = pd.to_datetime(data['date'], errors='coerce')
    data['year'] = data['date'].dt.year
    data['month'] = data['date'].dt.month
    data['day'] = data['date'].dt.day
    data = data.drop('date', axis=1)


data = data.dropna()

data = pd.get_dummies(data, drop_first=True)


if 'sales' not in data.columns:
    raise Exception(" 'Sales' column not found. Check your dataset.")

X = data.drop('sales', axis=1)
y = data['sales']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print("\n Sample Predictions vs Actual:\n")
result = pd.DataFrame({
    "Actual Sales": y_test.values[:10],
    "Predicted Sales": y_pred[:10]
})
print(result)


mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n Model Performance:")
print("Mean Absolute Error (MAE):", round(mae, 2))
print("R² Score:", round(r2, 2))


plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()      