#crop yield prediction model training

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

data = pd.read_csv(r'C:\Users\SAMSUNG\Desktop\GreenHarvest\data\Crop Yiled with Soil and Weather.csv')
data = data.dropna()

X = data[['Fertilizer', 'temp', 'N', 'P', 'K']]
Y = data['yeild']
X_train , X_test , Y_train , Y_test = train_test_split(X,Y,test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train,Y_train)
joblib.dump(model , "Crop_yield_prediction_model.pkl")
print("model trained and saved" )