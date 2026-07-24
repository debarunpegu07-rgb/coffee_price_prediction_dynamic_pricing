
# Dynamic Pricing Engine using Random Forest


import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import matplotlib.pyplot as plt


# At first we load dataset




data = pd.read_csv("coffee_dynamic_pricing_dataset_720_rows.csv")

print("First Five Rows")
print(data.head())

print("\nDataset Shape")
print(data.shape)


# Then we Encode categorical columns


encoder = LabelEncoder()

categorical_columns = data.select_dtypes(include=['object']).columns

for column in categorical_columns:
    data[column] = encoder.fit_transform(data[column])


# Then we Select Features


X = data.drop("RecommendedPrice", axis=1)

y = data["RecommendedPrice"]


# TRAIN TEST SPLIT


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# We build random Forest Model

model = RandomForestRegressor(

    n_estimators=200,

    max_depth=10,

    random_state=42
)

model.fit(X_train, y_train)


# PREDICTION


predictions = model.predict(X_test)


# EVALUATION

mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, predictions)

print("\nModel Performance")

print("--------------------------")

print("MAE :", mae)

print("RMSE :", rmse)

print("R2 Score :", r2)


# FEATURE IMPORTANCE


importance = model.feature_importances_

feature_names = X.columns

importance_df = pd.DataFrame({

    "Feature": feature_names,

    "Importance": importance

})

importance_df = importance_df.sort_values(

    by="Importance",

    ascending=False

)

print("\nFeature Importance")

print(importance_df)


# VISUALIZATION


plt.figure(figsize=(8,5))

plt.bar(importance_df["Feature"], importance_df["Importance"])

plt.xticks(rotation=45)

plt.title("Feature Importance")

plt.tight_layout()

plt.show()


# Take input from User


print("\nPredict Coffee Price")

hour = int(input("Hour (0-23): "))

demand = input("Demand (Low/Medium/High): ")

temperature = float(input("Temperature: "))

weekend = int(input("Weekend (0/1): "))

holiday = int(input("Holiday (0/1): "))

competitor_price = float(input("Competitor Price: "))

current_price = float(input("Current Price: "))

units_sold = int(input("Units Sold: "))

# Encode demand

if demand.lower() == "low":
    demand = 1

elif demand.lower() == "medium":
    demand = 2

else:
    demand = 0

sample = pd.DataFrame({

    "Hour":[hour],

    "Demand":[demand],

    "Temperature":[temperature],

    "Weekend":[weekend],

    "Holiday":[holiday],

    "CompetitorPrice":[competitor_price],

    "CurrentPrice":[current_price],

    "UnitsSold":[units_sold]

})

predicted_price = model.predict(sample)

print("\nRecommended Coffee Price")

print("₹", round(predicted_price[0],2))