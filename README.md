# MNIST Neural Network

Digit recognition on the MNIST dataset — **two approaches**, both with weight saving/loading.

| Approach | File | Accuracy | Dependencies |
|---|---|---|---|
| **MLP** (hand-built) | `mnist_nn.py` | ~85–92 % | numpy only |
| **CNN** (Keras) | `keras_cnn.py` | ~99 % | tensorflow |

## Quick Start

```bash
# 1. MNIST-Daten herunterladen (~11 MB)
python download_mnist.py

# 2a. MLP trainieren + Gewichte speichern
python mnist_nn.py train

# 2b. CNN trainieren + Modell speichern
python keras_cnn.py train

# Testen
python mnist_nn.py test
python keras_cnn.py test

# Einzelnes Bild vorhersagen
python mnist_nn.py predict --index 42
python keras_cnn.py predict --index 42
```

## MLP — `mnist_nn.py`

Port von [LukasKuppers/MNIST-neural-network](https://github.com/LukasKuppers/MNIST-neural-network) (Processing → Python).

- Architektur: **784 → 300 → 50 → 10**, Sigmoid, Backpropagation
- Gewichte speichern/laden als `.npz`
- Lädt MNIST im IDX-Format (selbst gelesen, kein torchvision)
- Nur numpy nötig

## CNN — `keras_cnn.py`

Convolutional Neural Network mit TensorFlow/Keras.

- Architektur: **Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(64) → Dense(10)**
- Trainiert auf 60.000 Bildern, 5 Epochen
- Modell speichern/laden als `.keras`
- MNIST wird automatisch via `tf.keras.datasets.mnist` geladen

## Daten

`download_mnist.py` lädt die vier IDX-Dateien in `mnist_data/`:

```
mnist_data/
├── train-images.idx3-ubyte   (~10 MB)
├── train-labels.idx1-ubyte   (~1 MB)
├── t10k-images.idx3-ubyte    (~1.7 MB)
└── t10k-labels.idx1-ubyte    (~65 KB)
```

## Lizenz

MIT (Code), MNIST-Daten gehören [Yann LeCun / CVDF](http://yann.lecun.com/exdb/mnist/).
