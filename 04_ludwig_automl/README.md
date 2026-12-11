# Домашняя работа 4 — CatBoost, Ludwig и LightAutoML

Сравнение **CatBoost / Ludwig / LightAutoML** подготовлено в этой же папке.
Команды установки, запуска и описание результатов: [BENCHMARK.md](BENCHMARK.md).
Теперь `dvc repro` запускает все три решения и собирает `results/benchmark/comparison.csv`.
Чтобы воспроизвести только исходный CatBoost: `dvc repro evaluate`.

Отдельная переработанная версия `../02_spaceship_titanic_improved`. Оригинальные папки не меняются.
Исходные ноутбуки, скрипт и результаты (OOF accuracy 0.81606) находятся в `reference/`.
Это исторический результат исходной модели, а не результат нового запуска.

## Установка и запуск

Рекомендуется Python 3.11–3.13: для слишком новой версии Python может не быть wheel CatBoost.
Все команды ниже выполняются из этой папки. Репозиторий Git/DVC уже инициализирован уровнем выше.

```bash
cd 04_ludwig_automl
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
dvc repro
```

`dvc repro` последовательно запускает пять стадий и создаёт `dvc.lock` с хешами данных,
кода, параметров и выходов. Повторный запуск пропускает неизменившиеся стадии.
Без DVC тот же код запускается через `python solution.py` или `python pipeline.py all`.
Отдельная стадия: `python pipeline.py sanitize` (требуемые предыдущие стадии должны быть выполнены).

## Стадии

| Стадия | Действие | Выход |
|---|---|---|
| `sanitize` | Проверка схемы, ID, boolean, диапазонов чисел; удаление пробелов | `artifacts/sanitized/`, отчёт о пропусках |
| `prepare` | Целевая переменная и фиксированные StratifiedKFold-разбиения | `artifacts/prepared.pkl` |
| `featurize` | Исходные признаки групп, кают, возраста и расходов; заполнение пропусков | `artifacts/features.pkl` |
| `train` | CatBoost по фолдам, early stopping, OOF и усреднение test-прогнозов | `models/fold_*.cbm`, `artifacts/training/`, `dvclive/` |
| `evaluate` | Метрики OOF, выбор порога, confusion matrix и submission | `results/` |

`params.yaml` содержит seed, число фолдов, параметры CatBoost, настройку feature engineering,
частоту логирования и параметры выбора порога. `featurize.enabled: false` отключает
производные признаки для сравнительного эксперимента.

## DVC-эксперименты

Для сохранения экспериментов DVC нужны код и конфигурация в Git. После проверки изменений
добавьте **только новую папку** и создайте базовый коммит (это команды для самостоятельного выполнения):

```bash
git add .
git commit -m "Add Spaceship Titanic 2 DVC experiment"
dvc exp run --name catboost-baseline
dvc exp run --name depth8 -S train.depth=8
dvc exp show
dvc metrics diff
dvc plots diff
```

Не запускайте `dvc init` повторно: используется существующий `.dvc` в родительской папке.
Эксперименты запускаются с теми же исходными данными и seed. `dvc.lock` следует хранить в Git.
Исходные CSV входят в новую папку и указаны как зависимости sanitize; копии и модели
промежуточных стадий сохраняются в локальном кэше DVC. Удалённое хранилище не требуется.
`requirements.txt` задаёт совместимые диапазоны; `environment.lock.txt` фиксирует версии
зависимостей проверенного окружения (Python 3.9.6, macOS arm64).

## Графики во время обучения

В CatBoost подключён CPU callback: на первой итерации, каждые `tracking.log_every`
итераций (по умолчанию 25) и после последней итерации фолда он записывает train/validation
`Logloss` и `Accuracy` через библиотеку **DVCLive**. Также записываются номер итерации,
accuracy фолдов и их текущее среднее. Фолды имеют отдельные серии `fold_1`, …, `fold_5`.
Общая ось `step` — последовательный шаг логирования; номер итерации CatBoost записан отдельно.

Во время запуска откройте `dvclive/report.html` в браузере и обновляйте страницу,
чтобы видеть новые точки. Файл отчёта обновляется библиотекой по мере обучения;
постоянное push-соединение с браузером здесь не используется.

```bash
open dvclive/report.html  # macOS; после появления файла во время обучения
# Сравнение сохранённых результатов через DVC:
dvc plots show
```

`dvclive/metrics.json` и TSV-кривые подключены к DVC в `dvc.yaml`.
DVCLive не перезаписывает этот файл и не создаёт самостоятельные Git-коммиты.
Внешний сервис трекинга, учётная запись и токен для локальной работы не требуются.
Подробнее: [DVCLive Live](https://doc.dvc.org/dvclive/live),
[CatBoost callbacks](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier_fit#callbacks).

## Результаты и интерпретация

- `results/metrics.json`, `metrics.txt`: accuracy при 0.5 и выбранном пороге, ROC AUC,
  log loss, среднее и стандартное отклонение accuracy по фолдам.
- `results/submission.csv`: PassengerId и boolean Transported для Kaggle.
- `results/oof_predictions.csv`, `test_probabilities.csv`: вероятности.
- `results/cv_scores.csv`, `feature_importance.csv`: фолды и средние важности.
- `results/threshold_scores.csv`, `confusion_matrix.csv`: данные графиков DVC.

`test.csv` не содержит меток и не используется для оценки качества. Групповые признаки
считаются по объединённым train/test без target, как в исходной версии (трансдуктивный подход).
Порог подбирается по OOF; accuracy при этом пороге измеряется на тех же метках и может быть
оптимистичной. Для сопоставления экспериментов используйте прежде всего `oof_accuracy_05`.
StratifiedKFold допускает попадание членов одной группы в разные фолды; оценка относится
к этой схеме, а не к переносу на полностью новые группы. Это не Kaggle leaderboard score.

## Выполненная проверка

Полный `dvc exp run` выполнен с параметрами по умолчанию: 5 фолдов, до 650 итераций.
OOF accuracy при пороге 0.5: **0.8160589 (81.61%)**, ROC AUC: **0.9011482**,
log loss: **0.3912728**. Выбранный порог: **0.5**. Результаты этого запуска находятся
в `results/`, модели — в `models/`, кривые — в `dvclive/`.

Проверено: повторный `dvc repro` пропускает все пять стадий; изменение
`evaluate.optimize_threshold` запускает только `evaluate`; пять загруженных `.cbm`
воспроизводят сохранённое усреднение test-прогнозов; submission содержит 4277 boolean-ответов.
Сформированы 28 непустых TSV-серий DVCLive, HTML-отчёт и графики `dvc plots show`.

Проверка экспериментов проводилась в отдельном временном Git/DVC-репозитории.
В рабочую папку перенесены артефакты и `dvc.lock` базового запуска; Git-история
основного проекта не изменялась. Для появления экспериментов в локальном `dvc exp show`
выполните команды из раздела «DVC-эксперименты».
