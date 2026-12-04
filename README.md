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

## Colab notebooks

All 12 practicals were executed on Google Colab (T4 GPU). Each practical has its own notebook, split into one cell per step, with the Colab outputs saved under the cell that produced them.

| # | Notebook |
|---|---|
| 1 | [`notebooks/01_intro_to_dl_frameworks.ipynb`](notebooks/01_intro_to_dl_frameworks.ipynb) |
| 2 | [`notebooks/02_housing_price_prediction.ipynb`](notebooks/02_housing_price_prediction.ipynb) |
| 3 | [`notebooks/03_classification_dffn.ipynb`](notebooks/03_classification_dffn.ipynb) |
| 4 | [`notebooks/04_regularization_techniques.ipynb`](notebooks/04_regularization_techniques.ipynb) |
| 5 | [`notebooks/05_hyperparameter_tuning.ipynb`](notebooks/05_hyperparameter_tuning.ipynb) |
| 6 | [`notebooks/06_mnist_cnn.ipynb`](notebooks/06_mnist_cnn.ipynb) |
| 7 | [`notebooks/07_dog_breed_transfer_learning.ipynb`](notebooks/07_dog_breed_transfer_learning.ipynb) |
| 8 | [`notebooks/08_stock_prediction_lstm.ipynb`](notebooks/08_stock_prediction_lstm.ipynb) |
| 9 | [`notebooks/09_slot_filling_rnn.ipynb`](notebooks/09_slot_filling_rnn.ipynb) |
| 10 | [`notebooks/10_credit_card_fraud_detection.ipynb`](notebooks/10_credit_card_fraud_detection.ipynb) |
| 11 | [`notebooks/11_conv_autoencoder_mnist.ipynb`](notebooks/11_conv_autoencoder_mnist.ipynb) |
| 12 | [`notebooks/12_gan_mnist.ipynb`](notebooks/12_gan_mnist.ipynb) |

The original combined run is in [`notebooks/deep_learning_practical.ipynb`](notebooks/deep_learning_practical.ipynb).
