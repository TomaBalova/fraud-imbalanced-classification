# 🚨 Credit Card Fraud Detection: классификация при экстремальном дисбалансе классов

Обнаружение мошеннических транзакций (0.17% фрода) с честной оценкой качества: баланс precision/recall, осознанный выбор порога классификации под цену ошибок.

---

## 📌 Задача

Бинарная классификация: транзакция — фрод или нет. Метрика бизнес-успеха — не accuracy, а баланс precision/recall при осознанном выборе порога классификации.

## 📊 Данные

**Credit Card Fraud Detection** (Kaggle, mlg-ulb): 284 807 транзакций, 492 фродовых (0.17%), 28 PCA-признаков + `Time` + `Amount`.

Скачать: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud → положить `creditcard.csv` в папку `data/` (папка в .gitignore - файл слишком большой и не является частью кода).

## 🛠 Стек

Python, pandas, scikit-learn, imblearn, LightGBM/CatBoost

## 🔬 Подходы (заполняется по мере выполнения)

| # | Подход | Валидация | Precision | Recall | F1 | PR-AUC | Комментарий |
|---|---|---|---|---|---|---|---|
| M1 | Baseline «всегда не-фрод» | -- | -- | 0 | 0 | 0.0017 | демонстрация accuracy-ловушки |
| M2 | Логистическая регрессия | stratified split 80/20 | 0.83 | 0.64 | 0.72 | 0.74 | |
| M3 | + class weights | stratified split 80/20 | 0.06 | 0.92 | 0.11 | 0.72 | recall 0.89 @ порог 0.9, 3.1 FP/фрод |
| M4 | + undersampling | stratified split 80/20 | 0.04 | 0.92 | 0.07 | 0.68 | PR-AUC просел (0.74 → 0.68) - потеря информации |
| M5 | + SMOTE | stratified split 80/20 | 0.16 | 0.90 | 0.27 | 0.73 | Не улучшил логрегрессию |
| M6 | Градиентный бустинг | stratified split 80/20 | 0.92 | 0.82 | 0.86 | 0.88 | финальный кандидат |
| M7 | Градиентный бустинг + scale_pos_weight | stratified split 80/20 | 0.81 | 0.77 | 0.79 | 0.61 |  |

## 📁 Структура

```
├── README.md
├── notebooks/
│   ├── 01_eda_and_baselines.ipynb
│   ├── 02_class_weights_undersampling.ipynb
│   ├── 03_smote_boosting.ipynb
│   └── 04_temporal_validation.ipynb
└── data/            # не в git (см. выше)
```

## 🚀 Как воспроизвести

```bash
pip install pandas scikit-learn matplotlib imbalanced-learn lightgbm
# положить creditcard.csv в data/
# запустить ноутбуки по порядку
```

## ✅ Выводы

