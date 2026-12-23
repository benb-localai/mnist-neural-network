# MNIST Neural Network

Digit recognition on the MNIST dataset — **two approaches**, both with weight saving/loading, plus **interaktive Zeichen-Erkennung** und **Training-Visualisierung**.

| Approach | File | Accuracy | Dependencies |
|---|---|---|---|
| **MLP** (hand-built) | `mnist_nn.py` | ~85 % | numpy only |
| **CNN** (Keras) | `keras_cnn.py` | ~99 % | tensorflow |
| **Zeichnen + Vorhersage** | `draw_predict.py` | — | matplotlib, tensorflow |

## Quick Start

```bash
# 1. MNIST-Daten herunterladen (~11 MB)
python3 download_mnist.py

# 2a. MLP trainieren + Gewichte speichern
python3 mnist_nn.py train

# 2b. CNN trainieren + Modell speichern
python3 keras_cnn.py train

# Testen
python3 mnist_nn.py test
python3 keras_cnn.py test

# Einzelnes Bild vorhersagen
python3 mnist_nn.py predict --index 42
python3 keras_cnn.py predict --index 42
```

## ✏️ Interaktive Zeichen-Erkennung

Zahl mit der Maus zeichnen und live vorhersagen lassen:

```bash
# CNN-Vorhersage (schneller, genauer)
python3 draw_predict.py draw

# MLP-Vorhersage (handgebautes Netz)
python3 draw_predict.py draw --mlp
```

- **Links ziehen** = malen
- **Enter** oder **"Vorhersage"** = Zahl erraten
- **"Löschen"** = Canvas leeren

### Zeichnen und Training im Browser (ohne Tkinter)

`draw_web.py` startet einen lokalen Server; Zeichnen und Training laufen in einer Webseite
(funktioniert auch, wenn das Tkinter-Fenster leer bleibt).

```bash
python3 draw_web.py          # CNN: Tabs "Zeichnen" und "Training"
python3 draw_web.py --mlp    # MLP: nur Zeichnen
```

- **Zeichnen:** Eine oder mehrere Ziffern frei nebeneinander zeichnen (mit etwas Abstand). Jede wird einzeln
  wie bei MNIST ausgeschnitten, auf 20x20 skaliert und über den Schwerpunkt zentriert; die Vorhersage kommt live.
  Die Seite kennt die einzelnen Striche: Wer zwischen zwei Zeichen absetzt, darf sie berühren. Striche, die sich waagerecht stark überdecken und nah beieinander liegen (i-Punkt, T-Balken, Kreuz), gehören zu einem Zeichen. Ein in einem Zug geschriebenes Wort (Schreibschrift) wird nur grob geteilt. Die Kopfzeile zeigt, welche Modelldatei (mit Datum) geladen ist.
- **Training:** Lernkurven live (Loss und Genauigkeit, Training vs. Test), danach Verwechslungsmatrix
  und Beispiele für falsch erkannte Bilder. Ein vorhandenes Modell wird vor dem Überschreiben als
  `*_alt_<datum>.keras` gesichert; bei "Stopp" wird nichts gespeichert.
- **Eigene Beispiele:** Falsch erkannt? Kachel wählen, richtiges Zeichen einstellen, "Als Beispiel speichern" (landet in `own_samples/`).
  Im Tab Training passt "Mit eigenen Beispielen nachtrainieren" das Modell an deine Schrift an und zeigt Vorher/Nachher
  (auf zurückgehaltenen eigenen Beispielen, sobald es mindestens 30 gibt, und auf dem Originaltest).
- **EMNIST balanced** (Ziffern + Buchstaben, 47 Klassen): Datensatz oben wählen und trainieren. Beim ersten Mal lädt das Programm
  ca. 536 MB von NIST nach `emnist_data/`. Klappt der Download nicht, die Datei `gzip.zip` von Hand dorthin legen.
- **Neue Datensätze:** einen Eintrag in `DATASETS` (oben in `draw_web.py`) ergänzen: Titel, Klassennamen, Loader, Modelldatei.

## 🎨 Training visualisieren

Zeigt das CNN-Training live: Loss/Accuracy-Charts, Beispielbilder und die Netzwerk-Architektur mit Gewichten:

```bash
python3 draw_predict.py visualize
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