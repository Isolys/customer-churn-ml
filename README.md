# Customer Churn Prediction

End-to-end machine learning project for predicting whether a customer is likely to leave a subscription service.

This project is built as a clean GitHub portfolio example: it includes data generation, feature preprocessing, model training, evaluation, model export, and a small command-line prediction tool.

## Why this project is useful

Customer churn prediction is a common real-world data science task. Companies use it to find customers who may cancel a subscription and target them with retention offers.

The project demonstrates:

- data generation and validation
- feature engineering with numeric and categorical columns
- train/test split
- scikit-learn preprocessing pipeline
- model training with Random Forest
- evaluation with accuracy, F1 score, ROC AUC, and confusion matrix
- saved model artifact for reuse
- CLI predictions for new customers

## Project Structure

```text
customer-churn-ml/
├── data/
│   └── README.md
├── examples/
│   └── sample_customers.csv
├── models/
│   └── .gitkeep
├── reports/
│   └── .gitkeep
├── src/
│   └── churn_prediction/
│       ├── __init__.py
│       ├── data.py
│       ├── features.py
│       ├── predict.py
│       └── train.py
├── tests/
│   └── test_features.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

```bash
cd customer-churn-ml
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

## Run in VS Code

1. Open the `customer-churn-ml` folder in VS Code.
2. Open a terminal: `Terminal` -> `New Terminal`.
3. Make sure the terminal is inside the project folder.

Create and activate a virtual environment on Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate data, train the model, and run predictions:

```bash
python -m src.churn_prediction.data --output data/customer_churn.csv --rows 3000
python -m src.churn_prediction.train
python -m src.churn_prediction.predict --input examples/sample_customers.csv
```

You can also run the project with VS Code buttons:

1. Open `Run and Debug`.
2. Choose one of the configurations:
   - `Generate dataset`
   - `Train churn model`
   - `Predict sample customers`
3. Press the green run button.

## Generate Dataset

```bash
python -m src.churn_prediction.data --output data/customer_churn.csv --rows 3000
```

## Train Model

```bash
python -m src.churn_prediction.train --data data/customer_churn.csv --model models/churn_model.joblib
```

The script prints model metrics and saves a JSON report to `reports/metrics.json`.

## Predict New Customers

```bash
python -m src.churn_prediction.predict --model models/churn_model.joblib --input examples/sample_customers.csv
```

Example output:

```text
customer_id  churn_probability  prediction
CUST-9001    0.72               churn
CUST-9002    0.18               stay
```

## Model

The model uses a scikit-learn pipeline:

- `StandardScaler` for numeric features
- `OneHotEncoder` for categorical features
- `RandomForestClassifier` for prediction

Target column:

- `churn`: `1` means the customer left, `0` means the customer stayed.

---

# Прогнозирование Оттока Клиентов

Это end-to-end ML-проект для прогнозирования того, уйдет ли клиент из подписочного сервиса.

Проект сделан как аккуратный пример для GitHub-портфолио: здесь есть генерация данных, preprocessing признаков, обучение модели, оценка качества, сохранение модели и небольшой CLI-инструмент для предсказаний.

## Зачем нужен этот проект

Прогнозирование оттока клиентов — частая реальная задача в Data Science. Компании используют такие модели, чтобы заранее находить клиентов, которые могут отменить подписку, и предлагать им удерживающие акции или персональные условия.

Проект показывает:

- генерацию и проверку данных
- работу с числовыми и категориальными признаками
- разделение данных на train/test
- preprocessing pipeline в scikit-learn
- обучение Random Forest модели
- оценку качества через accuracy, F1 score, ROC AUC и confusion matrix
- сохранение обученной модели
- CLI-предсказания для новых клиентов

## Структура Проекта

```text
customer-churn-ml/
├── data/
│   └── README.md
├── examples/
│   └── sample_customers.csv
├── models/
│   └── .gitkeep
├── reports/
│   └── .gitkeep
├── src/
│   └── churn_prediction/
│       ├── __init__.py
│       ├── data.py
│       ├── features.py
│       ├── predict.py
│       └── train.py
├── tests/
│   └── test_features.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Установка

```bash
cd customer-churn-ml
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Для macOS/Linux:

```bash
source .venv/bin/activate
```

## Запуск В VS Code

1. Открой папку `customer-churn-ml` в VS Code.
2. Открой терминал: `Terminal` -> `New Terminal`.
3. Убедись, что терминал находится внутри папки проекта.

Создать и активировать виртуальное окружение на Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Установить зависимости:

```bash
pip install -r requirements.txt
```

Сгенерировать данные, обучить модель и сделать предсказание:

```bash
python -m src.churn_prediction.data --output data/customer_churn.csv --rows 3000
python -m src.churn_prediction.train
python -m src.churn_prediction.predict --input examples/sample_customers.csv
```

Также проект можно запускать кнопкой в VS Code:

1. Открой `Run and Debug`.
2. Выбери один из запусков:
   - `Generate dataset`
   - `Train churn model`
   - `Predict sample customers`
3. Нажми зеленую кнопку запуска.

## Генерация Датасета

```bash
python -m src.churn_prediction.data --output data/customer_churn.csv --rows 3000
```

## Обучение Модели

```bash
python -m src.churn_prediction.train --data data/customer_churn.csv --model models/churn_model.joblib
```

Скрипт выводит метрики модели в терминал и сохраняет JSON-отчет в `reports/metrics.json`.

## Предсказание Для Новых Клиентов

```bash
python -m src.churn_prediction.predict --model models/churn_model.joblib --input examples/sample_customers.csv
```

Пример вывода:

```text
customer_id  churn_probability  prediction
CUST-9001    0.72               churn
CUST-9002    0.18               stay
```

## Модель

Модель использует scikit-learn pipeline:

- `StandardScaler` для числовых признаков
- `OneHotEncoder` для категориальных признаков
- `RandomForestClassifier` для предсказания

Целевая колонка:

- `churn`: `1` означает, что клиент ушел, `0` означает, что клиент остался.
