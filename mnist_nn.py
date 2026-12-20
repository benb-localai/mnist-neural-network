#!/usr/bin/env python3
"""
MNIST Neural Network — MLP (hand-built, numpy)

Port von LukasKuppers/MNIST-neural-network (Processing → Python)
Architektur: 784 → 300 → 50 → 10, Sigmoid, Backpropagation
Gewichte speichern/laden: .npz-Datei

Benutzung:
    python mnist_nn.py train              # trainiert und speichert weights.npz
    python mnist_nn.py test               # lädt Gewichte und testet
    python mnist_nn.py predict [--index N] # vorhersage eines Testbildes
"""

import sys
import os
import struct
import numpy as np
from pathlib import Path

# =====================================================================
# Matrix-Klasse (Port von Matrix.pde)
# =====================================================================

class Matrix:
    def __init__(self, rows: int, cols: int):
        self.rows = rows
        self.cols = cols
        self.data = np.zeros((rows, cols), dtype=np.float64)

    # --- Getter/Setter ---
    def get(self, i: int, j: int) -> float:
        if 0 <= i < self.rows and 0 <= j < self.cols:
            return self.data[i, j]
        return 0.0

    def set(self, i: int, j: int, val: float):
        if 0 <= i < self.rows and 0 <= j < self.cols:
            self.data[i, j] = val

    # --- Konstruktoren ---
    @staticmethod
    def from_array(arr: np.ndarray) -> 'Matrix':
        m = Matrix(arr.shape[0], arr.shape[1])
        m.data = arr.astype(np.float64).copy()
        return m

    @staticmethod
    def to_col_vector(arr: np.ndarray) -> 'Matrix':
        m = Matrix(len(arr), 1)
        m.data = arr.reshape(-1, 1).astype(np.float64)
        return m

    @staticmethod
    def to_row_vector(arr: np.ndarray) -> 'Matrix':
        m = Matrix(1, len(arr))
        m.data = arr.reshape(1, -1).astype(np.float64)
        return m

    @staticmethod
    def to_array(m: 'Matrix') -> np.ndarray:
        return m.data.copy()

    # --- Transpose ---
    @staticmethod
    def transpose(m: 'Matrix') -> 'Matrix':
        out = Matrix(m.cols, m.rows)
        out.data = m.data.T.copy()
        return out

    # --- memset ---
    def memset(self, val: float):
        self.data.fill(val)

    # --- Skalar-Operationen ---
    def scalar_add(self, val: float):
        self.data += val

    @staticmethod
    def scalar_add_static(m: 'Matrix', val: float) -> 'Matrix':
        out = Matrix(m.rows, m.cols)
        out.data = m.data + val
        return out

    def scalar_multiply(self, val: float):
        self.data *= val

    @staticmethod
    def scalar_multiply_static(m: 'Matrix', val: float) -> 'Matrix':
        out = Matrix(m.rows, m.cols)
        out.data = m.data * val
        return out

    # --- Elementweise Operationen ---
    def element_add(self, m: 'Matrix'):
        self.data += m.data

    def element_subtract(self, m: 'Matrix'):
        self.data -= m.data

    @staticmethod
    def element_add_static(a: 'Matrix', b: 'Matrix') -> 'Matrix':
        out = Matrix(a.rows, a.cols)
        out.data = a.data + b.data
        return out

    @staticmethod
    def element_subtract_static(a: 'Matrix', b: 'Matrix') -> 'Matrix':
        out = Matrix(a.rows, a.cols)
        if isinstance(a.data, np.ndarray) and isinstance(b.data, np.ndarray):
            out.data = a.data - b.data
        else:
            out.data = a.data - b.data[0]
        return out

    def element_multiply(self, m: 'Matrix'):
        self.data *= m.data

    @staticmethod
    def element_multiply_static(a: 'Matrix', b: 'Matrix') -> 'Matrix':
        out = Matrix(a.rows, a.cols)
        out.data = a.data * b.data
        return out

    # --- Matrix-Multiplikation ---
    def matrix_multiply(self, m: 'Matrix') -> 'Matrix':
        out = Matrix(self.rows, m.cols)
        out.data = self.data @ m.data
        return out

    @staticmethod
    def matrix_multiply_static(a: 'Matrix', b: 'Matrix') -> 'Matrix':
        out = Matrix(a.rows, b.cols)
        out.data = a.data @ b.data
        return out

    # --- Debug ---
    def printm(self):
        print()
        for i in range(self.rows):
            print(f"row[{i}]: ", end="")
            for j in range(self.cols):
                print(f"{self.data[i, j]:.4f} ", end="")
            print()
        print()


# =====================================================================
# NeuralNetwork-Klasse (Port von NeuralNetwork.pde)
# =====================================================================

class NeuralNetwork:
    def __init__(self, num_input_nodes: int, num_layers: int, hidden_nodes: list[int]):
        self.num_of_input_nodes = num_input_nodes
        self.num_of_layers = num_layers
        self.num_of_hidden_nodes = list(hidden_nodes)
        self.learning_rate = 0.1

        self.weights: list[Matrix] = []
        self.biases: list[Matrix] = []

        rng = np.random.default_rng()

        # Erste Schicht
        w = Matrix(self.num_of_hidden_nodes[0], self.num_of_input_nodes)
        b = Matrix(self.num_of_hidden_nodes[0], 1)
        w.data = rng.uniform(-1, 1, (w.rows, w.cols))
        b.data = rng.uniform(-1, 1, (b.rows, b.cols))
        self.weights.append(w)
        self.biases.append(b)

        # Versteckte + Ausgabeschicht
        for x in range(1, num_layers):
            w = Matrix(self.num_of_hidden_nodes[x], self.num_of_hidden_nodes[x - 1])
            b = Matrix(self.num_of_hidden_nodes[x], 1)
            w.data = rng.uniform(-1, 1, (w.rows, w.cols))
            b.data = rng.uniform(-1, 1, (b.rows, b.cols))
            self.weights.append(w)
            self.biases.append(b)

    # --- Sigmoid ---
    @staticmethod
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    def set_learning_rate(self, rate: float):
        if rate < 0:
            print("NeuralNetwork: warning: learning rate should probably be greater than 0")
        self.learning_rate = rate

    # --- Feed-Forward ---
    def calc_layer_output(self, inputs: Matrix, weights: Matrix, biases: Matrix) -> Matrix:
        output = Matrix.matrix_multiply_static(weights, inputs)
        output.element_add(biases)
        output.data = self.sigmoid(output.data)
        return output

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        if len(inputs) != self.num_of_input_nodes:
            print("NeuralNetwork: predict: inputs out of range")
            return np.array([0.0])

        inp = Matrix.to_col_vector(inputs)
        for i in range(self.num_of_layers):
            inp = self.calc_layer_output(inp, self.weights[i], self.biases[i])

        out = Matrix.to_array(inp)
        return out.flatten()

    # --- Backpropagation ---
    def train(self, inputs: np.ndarray, targets: np.ndarray):
        if len(inputs) != self.num_of_input_nodes or len(targets) != self.num_of_hidden_nodes[-1]:
            print("NeuralNetwork: train: inputs or targets out of range")
            return

        # Forward: Aktivierungen speichern
        inp = Matrix.to_col_vector(inputs)
        activations: list[Matrix] = [inp]
        for i in range(self.num_of_layers):
            activations.append(self.calc_layer_output(inp, self.weights[i], self.biases[i]))
            inp = activations[-1]

        # --- Letzte Schicht ---
        target = Matrix.to_col_vector(targets)
        last_idx = len(activations) - 1

        gradient_last = Matrix.element_subtract_static(activations[last_idx], target)

        # Sigmoid-Ableitung multiplizieren
        sig_out = activations[last_idx].data
        sigmoid_prime = sig_out * (1.0 - sig_out)
        gradient_last.data *= sigmoid_prime

        # Delta + Learning Rate
        activations_last_T = Matrix.transpose(activations[last_idx - 1])
        delta_weights_last = Matrix.matrix_multiply_static(gradient_last, activations_last_T)
        delta_weights_last.scalar_multiply(self.learning_rate)
        gradient_last.scalar_multiply(self.learning_rate)

        # Gewichte/Biases anpassen
        self.weights[-1].element_subtract(delta_weights_last)
        self.biases[-1].element_subtract(gradient_last)

        # Learning Rate wieder entfernen
        gradient_last.scalar_multiply(1.0 / self.learning_rate)

        # --- Restliche Schichten rückwärts ---
        gradient_l1 = gradient_last
        for i in range(self.num_of_layers - 2, -1, -1):
            weights_l1_T = Matrix.transpose(self.weights[i + 1])
            gradient_l = Matrix.matrix_multiply_static(weights_l1_T, gradient_l1)

            # Sigmoid-Ableitung
            sig_out = activations[i + 1].data
            sigmoid_prime = sig_out * (1.0 - sig_out)
            gradient_l.data *= sigmoid_prime

            # Delta
            activations_l0_T = Matrix.transpose(activations[i])
            delta_weights = Matrix.matrix_multiply_static(gradient_l, activations_l0_T)
            delta_weights.scalar_multiply(self.learning_rate)
            gradient_l.scalar_multiply(self.learning_rate)

            # Anpassen
            self.weights[i].element_subtract(delta_weights)
            self.biases[i].element_subtract(gradient_l)

            # Learning Rate entfernen, weiterschleifen
            gradient_l.scalar_multiply(1.0 / self.learning_rate)
            gradient_l1 = gradient_l

    # --- Gewichte speichern/laden ---
    def save(self, path: str):
        """Speichert alle Gewichte und Biases in einer .npz-Datei."""
        data = {}
        for i in range(self.num_of_layers):
            data[f"w{i}"] = self.weights[i].data
            data[f"b{i}"] = self.biases[i].data
        data["meta"] = np.array([self.num_of_input_nodes, self.num_of_layers] + self.num_of_hidden_nodes)
        np.savez(path, **data)
        print(f"Gewichte gespeichert: {path}")

    @staticmethod
    def load(path: str) -> 'NeuralNetwork':
        """Lädt Gewichte und Biases aus einer .npz-Datei."""
        d = np.load(path)
        meta = d["meta"]
        num_input = int(meta[0])
        num_layers = int(meta[1])
        hidden = [int(meta[i + 2]) for i in range(num_layers)]

        nn = NeuralNetwork.__new__(NeuralNetwork)
        nn.num_of_input_nodes = num_input
        nn.num_of_layers = num_layers
        nn.num_of_hidden_nodes = hidden
        nn.learning_rate = 0.1
        nn.weights = []
        nn.biases = []

        for i in range(num_layers):
            w = Matrix(hidden[i], num_input if i == 0 else hidden[i - 1])
            w.data = d[f"w{i}"].astype(np.float64)
            b = Matrix(hidden[i], 1)
            b.data = d[f"b{i}"].astype(np.float64)
            nn.weights.append(w)
            nn.biases.append(b)

        print(f"Gewichte geladen: {path}")
        return nn

    def display(self):
        for i in range(self.num_of_layers):
            print(f"layer {i} " + "-" * 50)
            print("weights:")
            self.weights[i].printm()
            print("biases:")
            self.biases[i].printm()


# =====================================================================
# DataElement (Port von DataElement.pde)
# =====================================================================

class DataElement:
    def __init__(self, image: np.ndarray | None = None, label: int = 0):
        if image is not None:
            self.image = image.astype(np.float64).flatten() / 255.0
        else:
            self.image = np.zeros(784, dtype=np.float64)
        self.label = label

    def display_image(self, width: int = 280):
        """Einfache ASCII-Darstellung im Terminal."""
        pix_w = width // 28
        for y in range(28):
            line = ""
            for x in range(28):
                val = self.image[x + y * 28]
                if val > 0.5:
                    line += "█" * pix_w
                elif val > 0.2:
                    line += "▒" * pix_w
                else:
                    line += " " * pix_w
            print(line)


# =====================================================================
# MNIST-Daten laden (IDX-Format, wie DataManager.pde)
# =====================================================================

def load_mnist_images(path: str) -> np.ndarray:
    """Lädt MNIST-Bilder (IDX-Format). Gibt (N, 784)-Array zurück."""
    with open(path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"Kein IDX-Image-File (magic={magic})"
        raw = f.read()
    images = np.frombuffer(raw, dtype=np.uint8).reshape(num, rows * cols)
    return images.astype(np.float64)


def load_mnist_labels(path: str) -> np.ndarray:
    """Lädt MNIST-Labels (IDX-Format). Gibt (N,)-Array zurück."""
    with open(path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"Kein IDX-Label-File (magic={magic})"
        raw = f.read()
    labels = np.frombuffer(raw, dtype=np.uint8)
    return labels.astype(int)


# =====================================================================
# Hilfsfunktionen (wie arrToNum / numToArr in MNIST_NeuralNet.pde)
# =====================================================================

def arr_to_num(arr: np.ndarray) -> int:
    out = 0
    greatest = arr[0]
    for i in range(1, 10):
        if arr[i] > greatest:
            greatest = arr[i]
            out = i
    return out


def num_to_arr(n: int) -> np.ndarray:
    out = np.zeros(10)
    out[n] = 1.0
    return out


# =====================================================================
# Main — Training, Test, Predict
# =====================================================================

WEIGHTS_FILE = "weights.npz"
DATA_DIR = "mnist_data"


def cmd_train(data_dir: str = DATA_DIR):
    """Trainiert das Netz und speichert die Gewichte."""
    print("Lade MNIST-Daten ...")
    train_images = load_mnist_images(os.path.join(data_dir, "train-images.idx3-ubyte"))
    train_labels = load_mnist_labels(os.path.join(data_dir, "train-labels.idx1-ubyte"))
    test_images = load_mnist_images(os.path.join(data_dir, "t10k-images.idx3-ubyte"))
    test_labels = load_mnist_labels(os.path.join(data_dir, "t10k-labels.idx1-ubyte"))

    # Auf 10000 Trainingsbilder + 500 Testbilder begrenzen (wie im Original)
    n_train = min(10000, len(train_images))
    n_test = min(500, len(test_images))
    train_images = train_images[:n_train]
    train_labels = train_labels[:n_train]
    test_images = test_images[:n_test]
    test_labels = test_labels[:n_test]

    print(f"  Trainingsbilder: {n_train}")
    print(f"  Testbilder:      {n_test}")

    # Netz: 784 → 300 → 50 → 10
    nn = NeuralNetwork(784, 3, [300, 50, 10])

    print("\nTraining...")
    for i in range(n_train):
        img = train_images[i] / 255.0
        target = num_to_arr(train_labels[i])
        nn.train(img, target)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{n_train} Bilder trainiert")

    print("\nTraining abgeschlossen!")

    # Test
    correct = 0
    for i in range(n_test):
        img = test_images[i] / 255.0
        guess = arr_to_num(nn.predict(img))
        if guess == test_labels[i]:
            correct += 1
    percent = (correct / n_test) * 100
    print(f"Testgenauigkeit: {correct}/{n_test} = {percent:.1f}%")

    # Speichern
    nn.save(WEIGHTS_FILE)


def cmd_test(data_dir: str = DATA_DIR):
    """Lädt gespeicherte Gewichte und testet."""
    print("Lade Gewichte ...")
    nn = NeuralNetwork.load(WEIGHTS_FILE)

    print("Lade Testdaten ...")
    test_images = load_mnist_images(os.path.join(data_dir, "t10k-images.idx3-ubyte"))
    test_labels = load_mnist_labels(os.path.join(data_dir, "t10k-labels.idx1-ubyte"))
    n_test = min(500, len(test_images))

    correct = 0
    for i in range(n_test):
        img = test_images[i] / 255.0
        guess = arr_to_num(nn.predict(img))
        if guess == test_labels[i]:
            correct += 1
    percent = (correct / n_test) * 100
    print(f"Testgenauigkeit: {correct}/{n_test} = {percent:.1f}%")


def cmd_predict(data_dir: str = DATA_DIR):
    """Lädt Gewichte und sagt die Ziffer eines Testbildes voraus."""
    nn = NeuralNetwork.load(WEIGHTS_FILE)

    test_images = load_mnist_images(os.path.join(data_dir, "t10k-images.idx3-ubyte"))
    test_labels = load_mnist_labels(os.path.join(data_dir, "t10k-labels.idx1-ubyte"))

    idx = 0
    if len(sys.argv) >= 4 and sys.argv[2] == "--index":
        idx = int(sys.argv[3])

    de = DataElement(test_images[idx], test_labels[idx])
    de.display_image()
    guess = arr_to_num(nn.predict(de.image))
    print(f"\nVorhergesagt: {guess}  |  Tatsächlich: {test_labels[idx]}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)

    cmd = sys.argv[1]
    data_dir = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else DATA_DIR

    if cmd == "train":
        cmd_train(data_dir)
    elif cmd == "test":
        cmd_test(data_dir)
    elif cmd == "predict":
        cmd_predict(data_dir)
    else:
        print(f"Unbekannter Befehl: {cmd}")
        print(__doc__)
