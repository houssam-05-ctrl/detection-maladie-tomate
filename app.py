from flask import Flask, render_template, request, url_for
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image

app = Flask(__name__)

# Configuration du dossier d'upload
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# 1. Charger le modèle UNE SEULE FOIS au démarrage du serveur
print("Chargement du modèle en cours...")
MODEL_PATH = 'models/best_model_ft.keras'
model = tf.keras.models.load_model(MODEL_PATH)

# Liste des classes (même ordre alphabétique que l'entraînement)
CLASS_NAMES = [
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

def predict_image(image_path):
    """Fonction pour prédire la maladie d'une image"""
    img = Image.open(image_path).convert('RGB')
    img_resized = img.resize((224, 224))
    img_array = np.array(img_resized)
    
    # Preprocessing MobileNetV2
    img_preprocessed = preprocess_input(img_array)
    img_batch = np.expand_dims(img_preprocessed, axis=0)
    
    # Prédiction
    predictions = model.predict(img_batch)
    predicted_index = np.argmax(predictions[0])
    confidence = np.max(predictions[0]) * 100
    predicted_class = CLASS_NAMES[predicted_index].replace('Tomato___', '')
    
    return predicted_class, confidence

# --- LES ROUTES FLASK ---

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Vérifier si un fichier a été envoyé
        if 'file' not in request.files:
            return "Aucun fichier envoyé", 400
            
        file = request.files['file']
        if file.filename == '':
            return "Aucun fichier sélectionné", 400
            
        if file:
            # Sauvegarder l'image
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            
            # Faire la prédiction
            predicted_class, confidence = predict_image(filepath)
            
            # Générer l'URL de l'image pour l'affichage
            image_url = url_for('static', filename='uploads/' + file.filename)
            
            # Afficher la page de résultat
            return render_template('result.html', 
                                   prediction=predicted_class, 
                                   confidence=round(confidence, 2), 
                                   image_url=image_url)

    return render_template('index.html')

if __name__ == '__main__':
    # Lancer le serveur
    app.run(debug=True)