import numpy as np
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import os
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay
import seaborn as sns
from sklearn.metrics import precision_recall_curve, accuracy_score, average_precision_score




#prediction
def predict(model, Xtest):
    Y_pred = model.predict(Xtest)
    Y_pred_classes = (Y_pred > 0.5).astype("int")
    return Y_pred, Y_pred_classes

def evaluate_performance(Ytest, Y_pred, Y_pred_classes, model_name="baseline"):
    report_dict = classification_report(Ytest, Y_pred_classes, output_dict=True)

    accuracy = accuracy_score(Ytest, Y_pred_classes)
    precision_class1 = report_dict["1"]["precision"]
    recall_class1 = report_dict["1"]["recall"]
    f1_class1 = report_dict["1"]["f1-score"]

    roc_auc = roc_auc_score(Ytest, Y_pred)
    pr_auc = average_precision_score(Ytest, Y_pred)

    return {
        "model": model_name,
        "accuracy": accuracy,
        "precision_class1": precision_class1,
        "recall_class1": recall_class1,
        "f1_class1": f1_class1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    }


def figures(Ytest, Y_pred, Y_pred_classes, model_name="baseline"):
    #Confusion matric
    save_path_cm = f"reports/figures/{model_name}_confusion_matrix.png"
    cm = confusion_matrix(Ytest, Y_pred_classes)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(save_path_cm)
    plt.close()

    #Save ROC Courbe
    save_path_roc = f"reports/figures/{model_name}_roc_curve.png"
    plt.figure()
    RocCurveDisplay.from_predictions(Ytest, Y_pred)
    plt.title(f"ROC Curve - {model_name}")
    plt.savefig(save_path_roc)
    plt.close()

    #Save Precision-Recall (PR) Curve
    save_path_pr = f"reports/figures/{model_name}_pr_curve.png"
    precision, recall, _ = precision_recall_curve(Ytest, Y_pred)

    plt.figure()
    plt.plot(recall, precision)
    plt.title(f"Precision-Recall Curve - {model_name}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.tight_layout()
    plt.savefig(save_path_pr)
    plt.close()


def save_learning_curves(history, model_name="baseline"):
    save_dir = "reports/figures"
    # Loss
    save_path_loss = os.path.join(save_dir, f"{model_name}_loss_curve.png")
    plt.figure()
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title(f"Loss Evolution - {model_name}")
    plt.xlabel("Epoch")
    plt.legend(["Train", "Validation"])
    plt.savefig(save_path_loss)
    plt.close()