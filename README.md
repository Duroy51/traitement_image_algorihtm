
# TP Traitement d'Images et Vision par Ordinateur

**Auteur :** [TON NOM ICI]  
**Langage :** Python 3  
**Format :** Jupyter Notebook

## 📋 Description du Projet

Ce projet implémente l'ensemble des algorithmes de traitement d'images et de vision par ordinateur abordés dans les supports de cours. 

L'objectif principal est de démontrer la compréhension mathématique des opérations. Par conséquent, **tous les algorithmes de traitement (convolution, segmentation, morphologie, etc.) ont été implémentés "from scratch"** (à la main) en utilisant `NumPy`. La librairie `OpenCV` n'est utilisée que pour le chargement et l'affichage des images.

## 🛠️ Installation

1. Assurez-vous d'avoir **Python 3.x** installé.
2. Placez-vous dans le dossier racine du projet via le terminal.
3. Installez les dépendances nécessaires :

```bash
pip install -r requirements.txt
```

*Les dépendances principales sont : `numpy`, `matplotlib`, `opencv-python`, `ipywidgets`.*

## 🚀 Guide de Test 

Le projet est conçu pour être testé via un unique point d'entrée : le fichier **`main.ipynb`**.

### Procédure d'exécution :

1. **Lancement :** Ouvrez le fichier `main.ipynb` dans Jupyter Notebook, JupyterLab ou VS Code.
2. **Exécution :** Cliquez sur **"Run All"** (ou "Exécuter tout") pour lancer toutes les cellules.
3. **Lecture du rapport :** Le notebook est structuré de manière pédagogique (Phase 1 à Phase 7), alternant explications théoriques et démonstrations visuelles sur l'image de référence (*Lena*).

### 🎛️ Interface Interactive 

À la toute fin du notebook (Dernière section), une **interface graphique interactive** a été mise en place. Elle permet de :
*   Sélectionner un algorithme dans un menu déroulant.
*   Voir instantanément le résultat du traitement appliqué à l'image source.
*   Vérifier la robustesse des implémentations sans modifier le code.

---

## 📂 Architecture du Code

Afin de garantir un code propre et maintenable, les implémentations mathématiques ont été séparées du notebook de présentation. Elles se trouvent dans le dossier `src/` :

| Fichier | Contenu / Algorithmes implémentés |
| :--- | :--- |
| **`src/basic_ops.py`** | **Pré-traitement :** Histogrammes, Étirement de contraste, Égalisation, Opérations arithmétiques (+, -, *, inv). |
| **`src/filters_spatial.py`** | **Filtrage Spatial :** Moteur de convolution 2D, Filtres Moyenneur, Gaussien, Médian (non-linéaire), Laplacien. |
| **`src/edges.py`** | **Contours :** Filtres de gradient (Sobel, Prewitt, Roberts), Algorithme de **Canny** complet, Transformée de **Hough**. |
| **`src/segmentation.py`** | **Segmentation :** Seuillage automatique (**Otsu**), Classification (**K-Means**), Croissance de régions, Division-Fusion (Split & Merge). |
| **`src/morphology.py`** | **Morphologie :** Érosion, Dilatation, Ouverture, Fermeture, Gradient morphologique (sur images binaires). |
| **`src/filters_freq.py`** | **Fréquentiel :** Transformée de Fourier (FFT), Filtres Passe-Bas et Passe-Haut fréquentiels. |

## ✅ Liste des Algorithmes Couverts

Ce TP couvre l'intégralité des concepts demandés :

*   **Histogrammes :** Calcul, Normalisation, Égalisation.
*   **Filtrage :** Convolution manuelle, Gaussien, Médian (débruitage).
*   **Contours :** Gradients, Canny (avec hystérésis), Hough (détection de lignes).
*   **Segmentation :** Otsu (Variance intra-classe), K-Means (Clustering), Region Growing, Quadtree.
*   **Morphologie :** Opérateurs binaires fondamentaux et composés.
*   **Fourier :** Manipulation du spectre et filtrage fréquentiel.

---
*Ce projet a été réalisé dans le cadre du cours de Traitement d'Images.*
```