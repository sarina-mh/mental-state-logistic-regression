# Mental State Classification from Study Habits

Multiclass classification of student mental state (Healthy / Tired / Burned out) using multinomial logistic regression. The core softmax classifier is implemented from scratch with batch gradient descent on the cross-entropy loss, then benchmarked against scikit-learn's `LogisticRegression` with attention to class imbalance.

## Mathematical Framework

The classifier maps input features $\mathbf{x} \in \mathbb{R}^d$ to $K$ class probabilities via the softmax function:

$$P(y = k \mid \mathbf{x}) = \frac{e^{\mathbf{w}_k^\top \mathbf{x} + b_k}}{\sum_{j=1}^{K} e^{\mathbf{w}_j^\top \mathbf{x} + b_j}}$$

Training minimizes the categorical cross-entropy loss over $N$ samples:

$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} y_{ik} \log \hat{y}_{ik}$$

Parameters are updated via batch gradient descent:

$$\mathbf{W} \leftarrow \mathbf{W} - \eta \, \nabla_{\mathbf{W}} \mathcal{L}$$

where $\eta$ is the learning rate and gradients are computed analytically from the softmax output.

## Dataset

The dataset (`data/student_burnout.csv`) contains 1000 student records with five features:

| Feature | Description |
|---|---|
| `sleep_hours_avg` | Average nightly sleep duration |
| `news_read_count` | Daily news articles read |
| `vpn_connection_attempts` | VPN connection attempts (proxy for online activity) |
| `pending_hw` | Number of pending homework assignments |
| `screen_time_hours` | Daily screen time in hours |

The target variable `mental_state` encodes three classes: 0 (Healthy), 1 (Tired), 2 (Burned out). The training set exhibits class imbalance, which motivates using macro and weighted F1 scores alongside accuracy for model evaluation.

### Class Distribution

The training set is imbalanced across the three classes:

![Class Distribution](outputs/class_distribution.png)

## Installation and Setup

Clone the repository and set up the environment:

```bash
git clone https://github.com/sarina-mh/mental-state-logistic-regression.git
cd mental-state-logistic-regression
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Launch the notebook:

```bash
jupyter notebook notebooks/mental_state_logistic_regression.ipynb
```

## Results

The scratch implementation achieves comparable performance to scikit-learn's optimized L-BFGS solver:

| Metric | Scratch | scikit-learn |
|---|---|---|
| Accuracy | 0.7711 | 0.7960 |
| Macro F1 | 0.5306 | 0.7717 |
| Weighted F1 | 0.7432 | 0.7942 |
| Training Time | 0.085s | 0.009s |

The gap reflects scikit-learn's use of L-BFGS (a quasi-Newton method) versus plain batch gradient descent. On imbalanced datasets, macro F1 provides a more honest picture of per-class performance than accuracy alone.

### Confusion Matrix

The scratch model achieves 77.1% validation accuracy, with the class imbalance causing it to fail entirely on the minority class (Burned out):

![Confusion Matrix](outputs/confusion_matrix.png)

## Project Structure

```
mental-state-logistic-regression/
├── data/
│   └── student_burnout.csv          # Dataset (1000 samples, 5 features)
├── src/
│   └── mental_state/
│       ├── __init__.py
│       ├── model.py                 # SoftmaxRegressionScratch class
│       └── utils.py                 # train_val_split function
├── notebooks/
│   └── mental_state_logistic_regression.ipynb
├── outputs/
│   ├── class_distribution.png
│   └── confusion_matrix.png
├── requirements.txt
├── LICENSE
└── README.md
```

## Citation

```bibtex
@software{mh2026mentalstate,
  author       = {sarina-mh},
  title        = {Mental State Classification from Study Habits},
  year         = {2026},
  url          = {https://github.com/sarina-mh/mental-state-logistic-regression}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
