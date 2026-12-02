from flask import Flask, render_template, request, url_for
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

print("Chargement du modèle en cours...")
model = tf.keras.models.load_model('models/best_model_ft.keras')

CLASS_NAMES = [
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

# --- BASE DE CONNAISSANCES ÉDUCATIVE ---
DISEASE_INFO = {
    "Bacterial_spot": {
        "description": "Maladie bactérienne causée par Xanthomonas. Provoque des taches noires et huileuses sur les feuilles.",
        "symptoms": "Petites taches sombres et humides qui deviennent brunes et sèches.",
        "treatment": "Éviter l'arrosage par aspersion. Utiliser des traitements à base de cuivre."
    },
    "Early_blight": {
        "description": "Champignon (Alternaria solani). Très courante, elle affecte d'abord les feuilles âgées.",
        "symptoms": "Taches brunes avec des anneaux concentriques (comme une cible), entourées de jaune.",
        "treatment": "Retirer les feuilles infectées. Appliquer un fongicide à base de chlorothalonil."
    },
    "Late_blight": {
        "description": "Oomycète (Phytophthora infestans). Extrêmement destructrice, elle peut tuer la plante en quelques jours.",
        "symptoms": "Grandes taches vert foncé/noires, aspect humide. Un duvet blanc apparaît sous les feuilles.",
        "treatment": "Isoler immédiatement la plante. Traitement fongicide d'urgence."
    },
    "healthy": {
        "description": "La feuille est en pleine santé. Aucun signe de maladie ou de ravageur détecté.",
        "symptoms": "Feuille verte uniforme, sans taches ni déformations.",
        "treatment": "Continuer l'entretien normal : arrosage régulier et bonne exposition au soleil."
    },
    "Septoria_leaf_spot": {
        "description": "Champignon (Septoria lycopersici). Provoque des taches circulaires caractéristiques.",
        "symptoms": "Petites taches grises/blanches avec un bord sombre et un point noir au centre.",
        "treatment": "Éliminer les débris végétaux. Utiliser un fongicide adapté."
    }
    # Tu peux ajouter les autres classes ici si tu le souhaites
}

def predict_image(image_path):
    img = Image.open(image_path).convert('RGB')
    img_resized = img.resize((224, 224))
    img_array = np.array(img_resized)
    img_preprocessed = preprocess_input(img_array)
    img_batch = np.expand_dims(img_preprocessed, axis=0)
    
    predictions = model.predict(img_batch)
    predicted_index = np.argmax(predictions[0])
    confidence = np.max(predictions[0]) * 100
    predicted_class = CLASS_NAMES[predicted_index].replace('Tomato___', '')
    
    # Récupérer les infos éducatives (ou un texte par défaut si non trouvé)
    info = DISEASE_INFO.get(predicted_class, {
        "description": "Information non disponible pour cette maladie spécifique.",
        "symptoms": "Consulter un expert agricole.",
        "treatment": "Consulter un expert agricole."
    })
    
    return predicted_class, confidence, info

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return "Aucun fichier envoyé", 400
        file = request.files['file']
        if file.filename == '':
            return "Aucun fichier sélectionné", 400
            
        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            
            predicted_class, confidence, info = predict_image(filepath)
            image_url = url_for('static', filename='uploads/' + file.filename)
            
            return render_template('result.html', 
                                   prediction=predicted_class, 
                                   confidence=round(confidence, 2), 
                                   image_url=image_url,
                                   info=info)

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)