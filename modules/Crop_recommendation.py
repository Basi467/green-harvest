import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import joblib

def crop_rec():
    data = pd.read_csv(r'C:\Users\SAMSUNG\Desktop\GreenHarvest\data\Crop_recommendation.csv')

    x = data[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
    y = data['label']

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


    model = DecisionTreeClassifier()
    model.fit(x_train, y_train)

    joblib.dump(model , "Crop_recommendation_model.pkl")
    print("model trained and saved" )



