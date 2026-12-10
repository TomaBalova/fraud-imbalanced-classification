# 🚨 Credit Card Fraud Detection: классификация при экстремальном дисбалансе классов

Обнаружение мошеннических транзакций (0.17% фрода) с честной оценкой качества: баланс precision/recall, осознанный выбор порога классификации под цену ошибок.

---

## 📌 Задача

Бинарная классификация: транзакция — фрод или нет. Метрика бизнес-успеха — не accuracy, а баланс precision/recall при осознанном выборе порога классификации.

## 📊 Данные

**Credit Card Fraud Detection** (Kaggle, mlg-ulb): 284 807 транзакций, 492 фродовых (0.17%), 28 PCA-признаков + `Time` + `Amount`.

Скачать: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud → положить `creditcard.csv` в папку `data/` (папка в .gitignore - файл слишком большой и не является частью кода).

## 🛠 Стек

Python, pandas, scikit-learn, (dalше: imblearn, LightGBM/CatBoost)

## 🔬 Подходы (заполняется по мере выполнения)

| # | Подход | Валидация | Precision | Recall | F1 | PR-AUC | Комментарий |
|---|---|---|---|---|---|---|---|
| 0 | Baseline «всегда не-фрод» | -- | -- | -- | -- | -- | демонстрация accuracy-ловушки |
| 1 | Логистическая регрессия | KFold | | | | | |
| 2 | + class weights | KFold | | | | | |
| 3 | + undersampling | KFold | | | | | |
| 4 | + SMOTE | KFold | | | | | |
| 5 | Градиентный бустинг | temporal | | | | | финальный кандидат |

## 📁 Структура

```
├── README.md
├── notebooks/
│   ├── 01_eda_and_baselines.ipynb
│   ├── 02_class_weights_undersampling.ipynb
│   ├── 03_smote_boosting.ipynb
│   └── 04_temporal_validation.ipynb
├── data/            # не в git (см. выше)
└── report.md        # итоговый отчёт
```

## 🚀 Как воспроизвести

```bash
pip install pandas scikit-learn matplotlib imbalanced-learn
# положить creditcard.csv в data/
# запустить ноутбуки по порядку
```

## ✅ Выводы

*Финальный раздел: winner-подход, обоснование через бизнес-метрики, финальная схема валидации.*
