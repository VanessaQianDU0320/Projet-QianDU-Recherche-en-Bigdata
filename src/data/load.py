import numpy as np
import sys
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import os
warnings.filterwarnings('ignore')
import tensorflow as tf

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

#Read Data sheet csv 
#Seperate data and label
def Read(input_file):
    
    df = pd.read_csv(input_file, sep=',')
    X = df.drop("Class", axis=1)
    Y = df["Class"]

    return X,Y


#Apres Observation les colonnes TIME et AMOUNT s'eloginer au V1-V28 les composant deja standarlisee traiter les amounts avec Log Transform pour une convergente plus vite
#change time to 0 to avoid the influence des entrainement CNN
def prepare_data(df):

    df_new = df.copy()
    #time to 0
    df_new['Time'] = 0.0

    #Log Transform pour amount y = ln(x + 1) eviter ln(0)= -inf
    df_new['Amount'] = np.log1p(df_new['Amount'])

    return df_new.values

#Split to 15% test and 85% apprentissage both for X and Y
from sklearn.model_selection import train_test_split
def split_data(x, y, processed_dir="data/processed"):
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.15, random_state=42, stratify=y)
    x_train_std = prepare_data(x_train)
    x_test_std = prepare_data(x_test)
    x_train_orig = x_train.values
    x_test_orig  = x_test.values
    y_train = y_train.values
    y_test  = y_test.values
    #Save to processed
    #Save the arrays
    np.save(os.path.join(processed_dir, "X_train_orig.npy"), x_train_orig)
    np.save(os.path.join(processed_dir, "X_test_orig.npy"),  x_test_orig)
    np.save(os.path.join(processed_dir, "Y_train.npy"), y_train)
    np.save(os.path.join(processed_dir, "Y_test.npy"),  y_test)
    np.save(os.path.join(processed_dir, "X_train_std.npy"), x_train_std)
    np.save(os.path.join(processed_dir, "X_test_std.npy"),  x_test_std)
    return 0


def load_processed_data(data_mode):

    suffix = "_std" if data_mode == 'standard' else "_orig"
    dir_path = "data/processed"
    
    paths = {
        'X_train': os.path.join(dir_path, f"X_train{suffix}.npy"),
        'X_test':  os.path.join(dir_path, f"X_test{suffix}.npy"),
        'Y_train': os.path.join(dir_path, f"Y_train.npy"),
        'Y_test':  os.path.join(dir_path, f"Y_test.npy")
    }
    
    X_train = np.load(paths['X_train'])
    X_test  = np.load(paths['X_test'])
    Y_train = np.load(paths['Y_train'])
    Y_test  = np.load(paths['Y_test'])

    return X_train, X_test, Y_train, Y_test