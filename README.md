# Vanilla CNN and Fine-Tune VGG16 for Dogs and Cats Classification

Carlos Gutierrez

This project classifies photos as cat or dog. It compares a convolutional neural network built from scratch with VGG16 pre-trained on ImageNet, first with a frozen base and then with its last convolution block fine-tuned.

## Data

[Dogs vs. Cats](https://www.kaggle.com/datasets/biaiscience/dogs-vs-cats) from Kaggle. Only 5,000 images are used:

| Split | Indices per class | Total images |
|---|---|---|
| train | 0 to 999 | 2,000 |
| validation | 1000 to 1499 | 1,000 |
| test | 1500 to 2499 | 2,000 |

## Results on the test set

| Model | Accuracy | F1-score | Average precision | Loss |
|---|---|---|---|---|
| Custom CNN | 0.789 | 0.788 | 0.871 | 0.481 |
| VGG16 frozen (selected) | 0.978 | 0.978 | 0.989 | 0.516 |
| VGG16 fine-tuned | 0.980 | 0.980 | 0.992 | 0.831 |

The selected VGG16 model was chosen by validation loss. Fine-tuning did not clearly improve on it.

## Contents

- `notebooks/dogs_vs_cats.ipynb`: data preparation, EDA, training, evaluation, error analysis and conclusions
- `requirements.txt`: library versions

## How to run

The project was run with Python 3.11 on a Mac with Apple Silicon.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/dogs_vs_cats.ipynb
```

Run all cells in order. The images are downloaded on the first run, and Kaggle may ask for credentials.

The dataset and the trained models are not stored in the repository. Without saved models, the notebook trains them again, which took about half an hour on the machine above. New results can differ slightly from the ones reported here.
