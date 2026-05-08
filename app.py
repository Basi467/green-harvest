from flask import Flask, render_template, request
import joblib
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

app = Flask(__name__)

# -----------------------------
# Load Models
# -----------------------------
crop_model = joblib.load('Crop_recommendation_model.pkl')
fertilizer_model = joblib.load('fertilizer_recommendation_model.pkl')
yield_model = joblib.load('Crop_yield_prediction_model.pkl')
soil_encoder = joblib.load('soil_label_encoder.pkl')
crop_encoder = joblib.load('crop_label_encoder.pkl')
fert_encoder = joblib.load('fertilizer_label_encoder.pkl')
disease_model = load_model('crop_disease_model.h5')

# Optional: Map disease classes to names
disease_classes = ['Apple Scab', 'Apple Black Rot', 'Cedar Apple Rust', 'Healthy']  # update as per your model

# -----------------------------
# Routes
# -----------------------------

@app.route('/')
def home():
    return render_template('index.html')

# Crop Recommendation
@app.route('/crop', methods=['GET', 'POST'])
def crop():
    prediction = None
    if request.method == 'POST':
        N = float(request.form['N'])
        P = float(request.form['P'])
        K = float(request.form['K'])
        temp = float(request.form['temp'])
        humidity = float(request.form['humidity'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])

        features = np.array([[N, P, K, temp, humidity, ph, rainfall]])
        prediction = crop_model.predict(features)[0]

    return render_template('crop.html', prediction=prediction)

# Crop Yield Prediction
@app.route('/yield', methods=['GET', 'POST'])
def crop_yield():
    prediction = None
    if request.method == 'POST':
        fert = float(request.form['fert'])
        temp = float(request.form['temp'])
        N = float(request.form['N'])
        P = float(request.form['P'])
        K = float(request.form['K'])

        features = np.array([[fert, temp, N, P, K]])
        prediction = round(yield_model.predict(features)[0], 2)

    return render_template('yield.html', prediction=prediction)

@app.route('/fertilizer', methods=['GET', 'POST'])
def fertilizer():
    prediction = None

    # Get encoder classes for dynamic dropdowns
    crops = list(crop_encoder.classes_)
    soils = list(soil_encoder.classes_)

    if request.method == 'POST':
        temp = float(request.form['temp'])
        moisture = float(request.form['moisture'])
        rainfall = float(request.form['rainfall'])
        ph = float(request.form['ph'])
        N = float(request.form['N'])
        P = float(request.form['P'])
        K = float(request.form['K'])
        C = float(request.form['C'])
        soil_type = request.form['soil_type']
        crop_type = request.form['crop_type']

        # Encode using LabelEncoders
        soil_encoded = soil_encoder.transform([soil_type])[0]
        crop_encoded = crop_encoder.transform([crop_type])[0]

        features = np.array([[temp, moisture, rainfall, ph, N, P, K, C, soil_encoded, crop_encoded]])
        pred_encoded = fertilizer_model.predict(features)[0]

        # Decode to actual fertilizer name
        prediction = fert_encoder.inverse_transform([pred_encoded])[0]

    return render_template('fertilizer.html', prediction=prediction, crops=crops, soils=soils)


# Plant Disease Prediction
@app.route('/disease', methods=['GET', 'POST'])
def disease():
    prediction = None
    uploaded_image = None

    if request.method == 'POST':
        img_file = request.files.get('image')
        if not img_file:
            return render_template('disease.html', prediction="No image uploaded", image_file=None)

        uploaded_image = f'static/{img_file.filename}'
        img_file.save(uploaded_image)

        # Preprocess image
        img = image.load_img(uploaded_image, target_size=(128, 128))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict disease
        pred = disease_model.predict(img_array)  # shape: (1, num_classes)
        predicted_class = int(np.argmax(pred[0]))  # get index for single image

        # DEBUG: print prediction info
        print("Prediction array:", pred)
        print("Predicted class index:", predicted_class)
        print("Number of classes in list:", len(disease_classes))

        # Map predicted index to class safely
        if 0 <= predicted_class < len(disease_classes):
            prediction = disease_classes[predicted_class]
        else:
            prediction = f"Unknown disease (predicted index: {predicted_class})"

    return render_template('disease.html', prediction=prediction, image_file=uploaded_image)


if __name__ == '__main__':
    # Create static folder if not exists
    os.makedirs('static', exist_ok=True)
    app.run(debug=True)
