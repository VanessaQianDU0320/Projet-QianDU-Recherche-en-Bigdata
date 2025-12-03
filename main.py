import numpy as np
import sys
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import os
warnings.filterwarnings('ignore')
import tensorflow as tf
import argparse

from src.data.load import Read, split_data, load_processed_data
from src.features.preprocess import turn_to_pixel
from src.models.cnn_models import (cnn_baseline, cnn_simple, cnn_deep, cnn_dropout, train_model,cnn_dropout_adamw, cnn_adamw,set_global_seed)
from src.evaluation.evaluation import (predict,evaluate_performance, save_learning_curves,figures)

from tensorflow.keras.models import load_model

#Global set 
CONFIG = {
    'input_file': "data/raw/creditcard.csv", #doc source path
    'processed_dir': "data/processed", #data used path
    'input_shape': (5, 6, 1), 
    'seed': 42
}


def run_experiment(model_name, model_fn, X_train, Y_train, X_test, Y_test, step_name,data_mode):

    print(f"\n Training: {model_name} [{step_name} - {data_mode}] ---")
    set_global_seed(42)

    model = model_fn(input_shape=CONFIG['input_shape'])
    model_path = f"models/best_{model_name}_{step_name}_{data_mode}.keras"
    filename = f"{model_name}_{step_name}_{data_mode}"

    # Train
    history = train_model(model, X_train, Y_train, X_test, Y_test, model_path = model_path)

    # Evaluate
    best_model = load_model(model_path)
    Y_pred, Y_pred_classes = predict(best_model, X_test)
    
    # Save results
    result = evaluate_performance(Y_test, Y_pred, Y_pred_classes, model_name=filename)
    figures(Y_test, Y_pred, Y_pred_classes, model_name=filename)
    save_learning_curves(history, model_name=filename)
    
    return result


def main(args):

    #Step 0 prepare data split
    if args.step == 0:
        print("STEP 0 : Data Preparation Initiated, Read csv")

        X,Y = Read(CONFIG['input_file'])

        split_data(X,Y)

        print("STEP 0: DATA Split finish")

        return

    #Step training 1-4

    Xtrain, Xtest, Ytrain, Ytest = load_processed_data(args.data_mode)

    Xmatric_train = turn_to_pixel(Xtrain)
    Xmatric_test  = turn_to_pixel(Xtest)

    Xmatric_train = Xmatric_train[..., np.newaxis].astype(np.float32)
    Xmatric_test  = Xmatric_test[..., np.newaxis].astype(np.float32)

    results = []
    models_to_run = {}

    #Step 1 compare data original and data standard
    if args.step == 1:
        print("STEP 1 : Data Impact Analysis")
        models_to_run = {"baseline": cnn_baseline}


    #Step 2 compare different architeture cnn 
    elif args.step == 2:
        print("STEP 2 : Architecture Impact Analysis")
        models_to_run = {"baseline": cnn_baseline, "simple": cnn_simple, "deep": cnn_deep}

    #Step 3 compare Impact dropout 
    elif args.step == 3:
        print("STEP 3 : Dropout Impact Analysis")
        models_to_run = {"baseline": cnn_baseline, "dropout": cnn_dropout}

    #Step 4 compare Adam and Adamw
    elif args.step == 4:
        print("STEP 4 : Optimizer Adam/Adamw Comparison")
        models_to_run = {"baseline": cnn_baseline, "adamw": cnn_adamw}

    #Step 5 compare adamw et adamw dropout
    elif args.step == 5:
        print("STEP 5 : Optimizer Adamw/Adamw dropout 0.2 Comparison")
        models_to_run = {"adamw": cnn_adamw, "adamw_dropout": cnn_dropout_adamw}


    #Run Model
    for name, func in models_to_run.items():
        res = run_experiment(name, func, Xmatric_train, Ytrain, Xmatric_test, Ytest, step_name=f"step{args.step}",data_mode=args.data_mode)
        results.append(res)

    #Save Report
    if results:
        df = pd.DataFrame(results)
        path = f"reports/results_step{args.step}_{args.data_mode}.xlsx"
        df.to_excel(path, index=False)
        print("Save report Succes")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--step', type=int, required=True, choices=[0, 1, 2, 3, 4, 5], 
                        help="0: Prepare Data, 1: Data Impact, 2: Architecture Impact, 3: Dropout Impact, 4: AdamW Impact, 5: AdamW dropout Impact")
    
    parser.add_argument('--data_mode', type=str, default='standard', choices=['original', 'standard'],
                        help="Choisir le type de données à charger (pour Step 1-5)")
    
    args = parser.parse_args()
    main(args)




