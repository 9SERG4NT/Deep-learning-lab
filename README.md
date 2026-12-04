# Deep-Learning-Lab

Lab experiments for **Deep Learning and Its Applications**, completed through Practical 12.

| | |
|---|---|
| **Name** | Sumukh Chourasia |
| **PRN** | 23070521155 |
| **Batch** | B2 |
| **Semester** | VII |

## Environment

```bash
pip install -r requirements.txt
```

Requires Python 3.10+ and TensorFlow/Keras. Scripts run on CPU or GPU.

## Practicals

| # | File | Topic |
|---|------|--------|
| 1 | `practicals/01_intro_to_dl_frameworks.py` | TensorFlow/Keras intro — tensors, layers, activations, optimizers |
| 2 | `practicals/02_housing_price_prediction.py` | Housing price prediction with a Deep Feed Forward Network |
| 3 | `practicals/03_classification_dffn.py` | Breast Cancer classification + confusion matrix |
| 4 | `practicals/04_regularization_techniques.py` | L1/L2 + Dropout on housing regression |
| 5 | `practicals/05_hyperparameter_tuning.py` | Optimizer & hyperparameter grid search |
| 6 | `practicals/06_mnist_cnn.py` | MNIST handwritten digit recognition with CNN |
| 7 | `practicals/07_dog_breed_transfer_learning.py` | Dog breed classification with MobileNetV2 (ImageWoof) |
| 8 | `practicals/08_stock_prediction_lstm.py` | NASDAQ/QQQ stock prediction with LSTM |
| 9 | `practicals/09_slot_filling_rnn.py` | Slot filling (SLU) with BiLSTM sequence labeling |
| 10 | `practicals/10_credit_card_fraud_detection.py` | Credit card fraud detection (imbalance, P/R/F1) |
| 11 | `practicals/11_conv_autoencoder_mnist.py` | Convolutional autoencoder on MNIST |
| 12 | `practicals/12_gan_mnist.py` | GAN generating synthetic MNIST digits |

Plots are saved under `outputs/`. Datasets download into `data/` on first run.

## Run

```bash
python practicals/01_intro_to_dl_frameworks.py
python practicals/02_housing_price_prediction.py
python practicals/03_classification_dffn.py
python practicals/04_regularization_techniques.py
python practicals/05_hyperparameter_tuning.py
python practicals/06_mnist_cnn.py
python practicals/07_dog_breed_transfer_learning.py
python practicals/08_stock_prediction_lstm.py
python practicals/09_slot_filling_rnn.py
python practicals/10_credit_card_fraud_detection.py
python practicals/11_conv_autoencoder_mnist.py
python practicals/12_gan_mnist.py
```

Or run all:

```bash
python run_all.py
```

Run only practicals 7–12:

```bash
python run_all.py --from 7
```

## Colab notebook

[`notebooks/deep_learning_practical.ipynb`](notebooks/deep_learning_practical.ipynb) contains all 12 practicals executed on Google Colab (T4 GPU), with their console outputs saved.
