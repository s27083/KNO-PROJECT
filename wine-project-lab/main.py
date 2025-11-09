import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import argparse
import os

# ============================================
# Stałe
# ============================================

MODEL_PATH = "best_wine_model.h5"
MEAN_PATH = "X_mean.npy"
STD_PATH = "X_std.npy"

columns = [
    "Class", "Alcohol", "Malic_acid", "Ash", "Alcalinity_of_ash", "Magnesium",
    "Total_phenols", "Flavanoids", "Nonflavanoid_phenols", "Proanthocyanins",
    "Color_intensity", "Hue", "OD280_OD315", "Proline"
]

# ============================================
# Funkcje pomocnicze
# ============================================

def load_and_prepare_data():
    df = pd.read_csv("wine.data", header=None, names=columns)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # potasuj dane

    X = df.drop(columns=["Class"]).values
    y = df["Class"].values - 1  # klasy 0–2
    y = to_categorical(y, num_classes=3)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_mean = X_train.mean(axis=0)
    X_std = X_train.std(axis=0)

    X_train = (X_train - X_mean) / X_std
    X_test = (X_test - X_mean) / X_std

    return X_train, X_test, y_train, y_test, X_mean, X_std


def build_model_1(lr):
    model = Sequential(name="Model_1")
    model.add(Input(shape=(13,), name="Input"))
    model.add(Dense(16, activation="relu", kernel_initializer="he_normal", name="Hidden_1"))
    model.add(Dense(8, activation="relu", kernel_initializer="he_normal", name="Hidden_2"))
    model.add(Dense(3, activation="softmax", name="Output"))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def build_model_2(lr):
    model = Sequential(name="Model_2")
    model.add(Input(shape=(13,), name="Input"))
    model.add(Dense(32, activation="tanh", kernel_initializer="glorot_uniform", name="Hidden_1"))
    model.add(Dense(16, activation="elu", kernel_initializer="lecun_normal", name="Hidden_2"))
    model.add(Dense(3, activation="softmax", name="Output"))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def plot_history(history, title):
    """Wyświetla wykres strat i dokładności."""
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.title(f'{title} - Loss')
    plt.xlabel('Epoka')
    plt.ylabel('Strata')
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(history.history['accuracy'], label='train_acc')
    plt.plot(history.history['val_accuracy'], label='val_acc')
    plt.title(f'{title} - Accuracy')
    plt.xlabel('Epoka')
    plt.ylabel('Dokładność')
    plt.legend()

    plt.tight_layout()
    plt.show()

# ============================================
# Tryb trenowania
# ============================================

def train_models(show_plots=True):
    print("\nRozpoczynam trenowanie modeli...\n")
    X_train, X_test, y_train, y_test, X_mean, X_std = load_and_prepare_data()

    learning_rate = 0.001
    epochs = 100
    batch_size = 16

    model1 = build_model_1(learning_rate)
    model2 = build_model_2(learning_rate)

    print("Trenowanie Modelu 1...")
    history1 = model1.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0
    )

    print("Trenowanie Modelu 2...")
    history2 = model2.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0
    )

    # Ocena modeli
    loss1, acc1 = model1.evaluate(X_test, y_test, verbose=0)
    loss2, acc2 = model2.evaluate(X_test, y_test, verbose=0)

    print("\n=== WYNIKI ===")
    print(f"Model 1: acc={acc1:.4f}, loss={loss1:.4f}")
    print(f"Model 2: acc={acc2:.4f}, loss={loss2:.4f}")

    if show_plots:
        plot_history(history1, "Model 1")
        plot_history(history2, "Model 2")

    better_model = model1 if acc1 >= acc2 else model2
    better_model.save(MODEL_PATH)
    np.save(MEAN_PATH, X_mean)
    np.save(STD_PATH, X_std)

    print(f"\nZapisano najlepszy model: {better_model.name}")
    print(f"Użyte parametry: epochs={epochs}, lr={learning_rate}, batch_size={batch_size}")

# ============================================
# Tryb predykcji
# ============================================

def predict_wine(args):
    # Jeśli model nie istnieje – automatycznie trenowanie
    if not os.path.exists(MODEL_PATH):
        print(" Model nie istnieje – automatyczne trenowanie...")
        train_models(show_plots=True)

    model = load_model(MODEL_PATH)
    X_mean = np.load(MEAN_PATH)
    X_std = np.load(STD_PATH)

    features = [getattr(args, c) for c in columns[1:]]
    if not all(f is not None for f in features):
        print("Podaj wszystkie 13 cech (--Alcohol ... --Proline ...).")
        return

    X_input = np.array(features).reshape(1, -1)
    X_input = (X_input - X_mean) / X_std
    pred = model.predict(X_input)
    predicted_class = np.argmax(pred) + 1

    print("\n=== PREDYKCJA WINA ===")
    for i, p in enumerate(pred[0]):
        print(f"Klasa {i+1}: {p:.3f}")
    print(f"\n Wino należy prawdopodobnie do klasy: {predicted_class}")

# ============================================
# Główna część programu
# ============================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Klasyfikacja win - trening i predykcja.")
    parser.add_argument("--train", action="store_true", help="Wytrenuj modele.")
    parser.add_argument("--predict", action="store_true", help="Użyj wytrenowanego modelu do predykcji.")

    # cechy wina (dla trybu predict)
    for col in columns[1:]:
        parser.add_argument(f"--{col}", type=float, required=False, help=f"Wartość cechy {col}")

    args = parser.parse_args()

    if args.train:
        train_models(show_plots=True)
    elif args.predict:
        predict_wine(args)
    else:
        # brak flag — jeśli nie ma modelu, ucz
        if not os.path.exists(MODEL_PATH):
            print("ℹ️  Brak modelu – automatyczne trenowanie (bez podania flag).")
            train_models(show_plots=True)
        else:
            print("Użycie:\n"
                  "  python wine_classifier.py --train\n"
                  "  python wine_classifier.py --predict --Alcohol ... --Malic_acid ... itd.")
