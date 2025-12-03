# 🕵️‍♂️ Détection de Fraude par Carte Bancaire via CNN (Tabular-to-Image)

Ce projet de recherche explore l'application de **Réseaux de Neurones Convolutifs (CNN)** pour la détection de fraude bancaire sur des données tabulaires. 

L'approche innovante consiste à transformer chaque transaction (vecteur de 30 features) en une **image de pixels $5 \times 6$** pour exploiter la capacité des CNNs à capturer des corrélations locales entre les variables.

## Structure du Projet

L'organisation du code suit une logique modulaire pour garantir la reproductibilité des expériences.

```text
CNN_FRAUD_DETECTION/
├── data/
│   ├── raw/                # Placez le fichier creditcard.csv ici
│   └── processed/          # Fichiers .npy générés (Train/Test splits)
├── models/                 # Sauvegarde des meilleurs modèles (.keras)
├── reports/                # Rapports d'expérimentation
│   ├── figures/            # Courbes (Loss, ROC, PR, Confusion Matrix)
│   └── *.xlsx              # Tableaux comparatifs des métriques
│   └── *.pdf               # Report 
├── src/
│   ├── data/               # Scripts de chargement et split
│   ├── evaluation/         # Scripts de prédiction et métriques
│   ├── features/           # Prétraitement et transformation en pixels
│   └── models/             # Architectures CNN (Baseline, Deep, etc.)
└── main.py                 # Point d'entrée unique (CLI)
```

-----------------------------------------------------------
## Installation:
-----------------------------------------------------------

Prérequis : Python 3.8+
Installation des dépendances :
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow
Données : Téléchargez le dataset Kaggle Credit Card Fraud Detection et placez le fichier creditcard.csv dans le dossier data/raw/.

-----------------------------------------------------------
## Utilisation (Workflow)
-----------------------------------------------------------

Le projet utilise un système d'arguments CLI pour exécuter les différentes étapes de l'expérience de manière isolée.

Étape 0 : Préparation des Données
À lancer une seule fois au début. Cette étape lit le CSV, applique le split (Stratified), transforme les données (Log sur Amount, Time à 0) et sauvegarde les fichiers .npy pour accélérer les entraînements suivants.
python main.py --step 0

Étape 1 : Impact de la Standardisation
Compare la performance d'un modèle CNN sur des données brutes (Original) vs des données traitées (Standard).

python main.py --step 1 --data_mode original
python main.py --step 1 --data_mode standard

Étape 2 : Recherche d'Architecture (Architecture Search)
Compare trois profondeurs de réseaux pour trouver le meilleur compromis capacité/généralisation.
Simple (1 couche Conv)
Baseline (2 couches Conv - Modèle de référence)
Deep (3 couches Conv)

python main.py --step 2 --data_mode standard

Étape 3 : Analyse de la Régularisation (Dropout)
Évalue si l'ajout de Dropout améliore la généralisation ou nuit à la précision sur le meilleur modèle (Baseline).

python main.py --step 3 --data_mode standard

Étape 4 : Comparaison des Optimiseurs
Teste l'efficacité de l'optimiseur AdamW (avec Weight Decay) par rapport à l'Adam standard.

python main.py --step 4 --data_mode standard

Étape 5 : Comparaison Adamw et Adamw dropout = 0.3
Teste la combinaison de AdamW avec le Dropout.

python main.py --step 5 --data_mode standard


-----------------------------------------------------------
## Méthodologie & Résultats:
-----------------------------------------------------------

PrétraitementTransformation 2D : Les 30 features (V1 \dots V28, Time, Amount) sont reshape en matrice (5, 6, 1).
Amount : Transformation Logarithmique np.log1p pour réduire la variance.
Time : Remplacé par 0 (feature jugée non pertinente pour ce modèle statique).

Métriques Clés
Le dataset étant fortement déséquilibré (0.17% de fraudes), nous privilégions :
Recall (Rappel) : Capacité à détecter toutes les fraudes.
Precision : Capacité à éviter les fausses alertes.
PR-AUC : Aire sous la courbe Précision-Rappel.

