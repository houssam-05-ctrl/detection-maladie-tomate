# %% [markdown]
# # Phase 2 : Exploration du Dataset PlantVillage (Tomate)
# 
# **Objectif** : Comprendre la structure de nos données avant de construire le CNN.
# 
# ---

# %% [markdown]
# ## Cellule 1 : Imports et configuration des chemins
# 
# **A. Objectif** : Importer les bibliothèques nécessaires et définir le chemin vers nos données.
# 
# **B. Théorie** : 
# - `os` : Permet d'interagir avec le système de fichiers (lister les dossiers).
# - `matplotlib` : Bibliothèque pour créer des graphiques.
# - `PIL` (Pillow) : Pour ouvrir et manipuler les images.
# 
# **C. Code** :

# %%
import os
import matplotlib.pyplot as plt
from PIL import Image
from collections import Counter

# Chemin vers notre dataset (attention à bien être à la racine du projet)
dataset_path = "dataset/PlantVillage"

print("Bibliothèques importées avec succès.")

# %% [markdown]
# ## Cellule 2 : Lister les classes disponibles
# 
# **A. Objectif** : Vérifier que Python voit bien nos 10 dossiers de tomates.
# 
# **B. Théorie** : `os.listdir()` liste tout ce qu'il y a dans un dossier. Sur Mac, il faut faire attention aux fichiers cachés comme `.DS_Store`. Nous allons filtrer pour ne garder que les dossiers.
# 
# **C. Code** :

# %%
# Lister les éléments du dossier et ne garder que les dossiers
classes = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]

# Trier par ordre alphabétique pour s'y retrouver
classes = sorted(classes)

print(f"Nombre de classes trouvées : {len(classes)}")
for i, cls in enumerate(classes, 1):
    print(f"{i}. {cls}")

# %% [markdown]
# ## Cellule 3 : Compter les images par classe
# 
# **A. Objectif** : Savoir combien d'images nous avons pour chaque maladie. C'est crucial pour détecter un éventuel déséquilibre (par exemple, si on a 2000 images de feuilles saines et seulement 50 de feuilles malades).
# 
# **B. Théorie** : On parcourt chaque dossier de classe, et on compte les fichiers qui se terminent par `.jpg`, `.jpeg` ou `.png`. On utilise un dictionnaire (`dict`) pour stocker ces comptes.
# 
# **C. Code** :

# %%
class_counts = {}

for cls in classes:
    cls_path = os.path.join(dataset_path, cls)
    # Lister tous les fichiers qui sont des images
    images = [f for f in os.listdir(cls_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    class_counts[cls] = len(images)

print("Nombre d'images par classe :")
for cls, count in class_counts.items():
    print(f"- {cls} : {count} images")

total_images = sum(class_counts.values())
print(f"\nTotal d'images dans le dataset : {total_images}")

# %% [markdown]
# ## Cellule 4 : Visualiser la distribution
# 
# **A. Objectif** : Créer un graphique pour voir d'un coup d'œil si notre dataset est équilibré.
# 
# **B. Théorie** : Un diagramme en barres (bar chart) est idéal pour comparer des catégories.
# 
# **C. Code** :

# %%
plt.figure(figsize=(12, 6))
plt.bar(class_counts.keys(), class_counts.values(), color='#4caf50', edgecolor='black')
plt.xticks(rotation=90, fontsize=9)
plt.title("Distribution des images par classe de Tomate", fontsize=14)
plt.ylabel("Nombre d'images")
plt.xlabel("Classes")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Cellule 5 : Afficher des exemples d'images
# 
# **A. Objectif** : Voir à quoi ressemblent les maladies. Le CNN va apprendre de ces motifs visuels (taches, couleurs).
# 
# **B. Théorie** : On utilise `matplotlib.pyplot.subplots` pour créer une grille d'images. On ouvre chaque image avec `PIL.Image.open()`.
# 
# **C. Code** :

# %%
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
axes = axes.flatten()

for i, cls in enumerate(classes):
    cls_path = os.path.join(dataset_path, cls)
    # Prendre la première image du dossier comme exemple
    img_name = os.listdir(cls_path)[0]
    img_path = os.path.join(cls_path, img_name)
    
    # Ouvrir l'image
    img = Image.open(img_path)
    
    # Afficher
    axes[i].imshow(img)
    axes[i].set_title(cls.replace("Tomato___", ""), fontsize=10) # Nettoyer le titre
    axes[i].axis('off')

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Cellule 6 : Vérifier les dimensions des images
# 
# **A. Objectif** : Les réseaux de neurones ont besoin que toutes les images aient la même taille. On vérifie si les images sont déjà uniformes.
# 
# **B. Théorie** : On ouvre la première image de chaque classe et on affiche sa taille (largeur, hauteur) et son mode de couleur (RGB).
# 
# **C. Code** :

# %%
print("Dimensions des premières images de chaque classe :")
for cls in classes:
    cls_path = os.path.join(dataset_path, cls)
    img_name = os.listdir(cls_path)[0]
    img_path = os.path.join(cls_path, img_name)
    
    img = Image.open(img_path)
    print(f"- {cls.replace('Tomato___', '')} : {img.size} (Largeur, Hauteur), Mode: {img.mode}")