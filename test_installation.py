# %% [markdown]
# # Test d'installation de l'environnement

# %%
import tensorflow as tf
import sys

print(f"Python version: {sys.version}")
print(f"TensorFlow version: {tf.__version__}")

# Vérifier si le GPU est disponible
gpus = tf.config.list_physical_devices('GPU')
print(f"GPU devices: {gpus}")

if gpus:
    print("✅ GPU Apple Silicon (Metal) détecté et prêt à être utilisé !")
else:
    print("⚠️ Aucun GPU détecté. L'entraînement se fera sur le CPU.")

# Test simple avec un petit tenseur
x = tf.constant([[1.0, 2.0], [3.0, 4.0]])
print(f"Test de calcul : {tf.reduce_sum(x).numpy()}")
