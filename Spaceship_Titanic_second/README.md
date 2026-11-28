# Spaceship Titanic — завершённый проект

## Содержимое
- `Spaceship_Titanic_Champion.ipynb` — пошаговый Kaggle notebook на русском с анализом, кодом, графиками и пояснениями.
- `solution.py` — воспроизводимый скрипт обучения и генерации submission.
- `data/` — оригинальные три CSV, загруженные пользователем.
- `results/submission.csv` — готовый файл отправки (4277 строк).
- `results/metrics.txt` — результаты 5-fold CV.
- `results/cv_scores.csv` — accuracy по фолдам.
- `results/feature_importance.csv` — важности признаков.
- `results/oof_predictions.csv` — прогнозы вне обучающего фолда.
- `results/test_probabilities.csv` — вероятности для теста.
- `teacher_original.ipynb` — исходный ноутбук преподавателя.
- `DEFENSE_GUIDE.md` — объяснения для защиты.

## Результат локальной проверки
OOF accuracy = **0.81606 (81.61%)**; порог **0.5**; 5 стратифицированных фолдов. Это НЕ Kaggle leaderboard score. По скрытой разметке результат неизвестен.

## Как запускать
В Kaggle открой `Spaceship_Titanic_Champion.ipynb`, добавь input Spaceship Titanic, запусти Run All. Требуются pandas, numpy, seaborn, matplotlib, scikit-learn, catboost. Для локального запуска из корня архива: `python solution.py --data data --out results`.

## Методология
Не использовать Kaggle `test.csv` как проверочную выборку: у неё отсутствует `Transported`. Для локальной проверки используем StratifiedKFold. Не путать training accuracy с OOF accuracy. В CatBoost есть early stopping на каждом фолде; обучение не использует целевую переменную validation в качестве признака. Размеры групп вычисляются по объединённым train/test без меток (трансдуктивные признаки).

## Ограничения
Это сильная воспроизводимая базовая модель, но гарантировать победу невозможно. Можно экспериментировать с другими seed, depth, градиентными ансамблями, но сравнивать их по одинаковым CV-фолдам.
