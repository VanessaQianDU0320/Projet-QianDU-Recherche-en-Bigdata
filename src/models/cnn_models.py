import numpy as np
import random
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
import tensorflow as tf

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.layers import Conv1D, MaxPooling1D
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.metrics import Recall

#Gerer inequility of data 
def compute_weights(y_train):
    #Focus on fraude
    classes = np.unique(y_train)
    class_weights_arr = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=y_train
    )
    class_weights = {int(c): float(w) for c, w in zip(classes, class_weights_arr)}
    return class_weights

#save best model
def get_callbacks(model_path):
    
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True
        ),
        #Save model
        ModelCheckpoint(
            model_path,
            monitor='val_loss',
            save_best_only=True
        )
    ]
    return callbacks


#Model Baseline 2 couche
def cnn_baseline(input_shape=(5,6,1),dropout=0):
    model = Sequential([
        #1 Couche
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2, 2), padding='same'),

        #2 Couche
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2), padding='same'),

        #Flqtten
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(dropout),
        Dense(1, activation='sigmoid')
    ])

    #Compiler le model
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=[Recall(name='recall')]
    )
    return model

#Model Simple 1 couche
def cnn_simple(input_shape=(5,6,1)):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2,2), padding='same'),

        Flatten(),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer="adam",
        loss="binary_crossentropy",
        metrics=[Recall(name='recall')]
    )
    return model

#Model 3 couche plus profond
def cnn_deep(input_shape=(5,6,1), dropout=0):

    model = Sequential([
        Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2,2), padding='same'),

        Conv2D(64, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2,2), padding='same'),

        Conv2D(128, (3,3), activation='relu', padding='same'),
        BatchNormalization(),

        Flatten(),
        Dense(128, activation='relu'),
        Dropout(dropout),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer="adam",
        loss="binary_crossentropy",
        metrics=[Recall(name='recall')]
    )
    return model

#Model Bseline + dropout
def cnn_dropout(input_shape=(5,6,1), dropout=0.3):

    model = Sequential([
        Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2,2), padding='same'),

        Conv2D(64, (3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2,2), padding='same'),

        Flatten(),
        Dense(64, activation='relu'),
        Dropout(dropout),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer="adam",
        loss="binary_crossentropy",
        metrics=[Recall(name='recall')]
    )

    return model

def train_model(model, X_train, Y_train, X_test, Y_test, epochs=50, batch_size=256, model_path="best_model.keras"):
    #Focus on fraude
    class_weights = compute_weights(Y_train)
    #Callback rules for not surapprentissge
    callbacks = get_callbacks(model_path)

    #Entrianement
    history = model.fit(
        X_train, Y_train,
        validation_data=(X_test, Y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )

    return history

#Adding 2couche+0.5dropout model 

def cnn_dropout_adamw(input_shape=(5,6,1), dropout=0.2):

    model = Sequential([
        #1 Couche
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2, 2), padding='same'),

        #2 Couche
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2), padding='same'),

        Flatten(),
        Dense(64, activation='relu'),
        Dropout(dropout),
        Dense(1, activation='sigmoid')
    ])

    optimizer = AdamW(
        learning_rate=1e-4,
        weight_decay=1e-5
    )

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[Recall(name='recall')]
    )
    return model

def cnn_adamw(input_shape=(5,6,1)):

    model = Sequential([
        #1 Couche
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2, 2), padding='same'),

        #2 Couche
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2), padding='same'),

        #Flqtten
        Flatten(),
        Dense(64, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    optimizer = AdamW(
        learning_rate=1e-4,
        weight_decay=1e-5
    )

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[Recall(name='recall')]
    )
    return model



def set_global_seed(seed=42):
    # Fixer les graines pour numpy, python random et tensorflow => make the model more stable for compare
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)