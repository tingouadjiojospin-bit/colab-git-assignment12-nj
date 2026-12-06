# Image Classification with a Feedforward Neural Network (Assignment 12)

**Student:** NGOUADJIO Jospin

This project builds, trains and evaluates a simple **feedforward neural network** (TensorFlow/Keras) to classify clothing images from the **Fashion MNIST** dataset. It compares the network with a traditional machine learning model (logistic regression), tests several improvements, and shows a practical application.

## Files

| File | Description |
|------|-------------|
| `Assignment_12_Neural_Network_Image_Classification_NGOUADJIO_Jospin.ipynb` | Colab notebook with all the code, outputs and plots |
| `README.md` | This file |

## What the notebook does

1. **Dataset:** loads Fashion MNIST with Keras (70,000 grayscale images of 28x28 pixels, 10 classes such as T-shirt, trouser, sneaker or bag), shows sample images of each class and the class distribution.
2. **Preprocessing:** pixel values scaled to 0-1, labels one-hot encoded, 50,000 images for training, 10,000 for validation and 10,000 for testing.
3. **Baseline:** logistic regression on the flattened pixels (traditional machine learning).
4. **Neural network:** Flatten, Dense(128, ReLU), Dense(10, Softmax), compiled with Adam and categorical cross-entropy, trained for 15 epochs with batch size 64.
5. **Evaluation:** training and validation curves, accuracy, precision, recall, F1-score, classification report and confusion matrix.
6. **Improvements:** different numbers of layers, layer sizes, dropout and optimizers (Adam, SGD, RMSprop), and the effect of data augmentation (rotation, translation, zoom, horizontal flip).
7. **Application:** automatic tagging of product photos for an online fashion store, with a speed test for real-time use.

## How to run

1. Open the notebook in Google Colab.
2. Click **Runtime > Run all**. The dataset is downloaded automatically by Keras. A GPU is not required (the full notebook runs in a few minutes on CPU).

To run it on your computer:

```bash
git clone https://github.com/tingouadjiojospin-bit/colab-git-assignment12-nj.git
cd colab-git-assignment12-nj
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn jupyter
jupyter notebook
```

## Dataset

Fashion MNIST by Zalando Research: https://github.com/zalandoresearch/fashion-mnist
