import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import joblib

# Load dataset
data = pd.read_csv(r'C:\Users\SAMSUNG\Desktop\GreenHarvest\data\fertilizer_recommendation_dataset.csv')

# Train LabelEncoders
le_soil = LabelEncoder()
le_crop = LabelEncoder()
le_fert = LabelEncoder()

data['Soil_encoded'] = le_soil.fit_transform(data['Soil'])
data['Crop_encoded'] = le_crop.fit_transform(data['Crop'])
data['Fertilizer_encoded'] = le_fert.fit_transform(data['Fertilizer'])

# Features and target
feature_cols = ['Temperature','Moisture','Rainfall','PH','Nitrogen','Phosphorous','Potassium', 'Carbon','Soil_encoded','Crop_encoded']
X = data[feature_cols]
Y = data['Fertilizer_encoded']

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Train model
model = KNeighborsClassifier()
model.fit(X_train, Y_train)

# Save model and encoders
joblib.dump(model, "fertilizer_recommendation_model.pkl")
joblib.dump(le_soil, "soil_label_encoder.pkl")
joblib.dump(le_crop, "crop_label_encoder.pkl")
joblib.dump(le_fert, "fertilizer_label_encoder.pkl")

print("✅ Model and encoders trained and saved")
