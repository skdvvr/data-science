# Сравнение CatBoost, Ludwig и LightAutoML

Все команды выполняются в терминале. Установку выполняет пользователь;
подготовка проекта сама ничего не устанавливает и не удаляет.

## 1. Удалить Ludwig из base

```bash
conda activate base
python -m pip uninstall ludwig
```

На вопрос об удалении ответить `y`. Команда удаляет сам Ludwig.
Общие зависимости, например PyTorch, остаются: они могут использоваться другими проектами.

## 2. Установить обе библиотеки в окружение проекта

```bash
cd /Users/vskd/Desktop/3курс/data-science/04_ludwig_automl
conda activate titanic-dvc
python --version
python -m pip install -r requirements-benchmark.txt
python -m pip check
python -c "import sys; from importlib.metadata import version; from ludwig.api import LudwigModel; from lightautoml.automl.presets.tabular_presets import TabularAutoML; print(sys.executable); print('Ludwig:', version('ludwig')); print('LightAutoML:', version('lightautoml'))"
```

Ожидается Python 3.12 и путь с `envs/titanic-dvc`. Не использовать здесь `pip3`
или `python3`: на этом компьютере они могут указывать на другой Python.
Файл фиксирует Ludwig 0.17.10, LightAutoML 0.4.2, scikit-learn 1.6.1 и
ограничивает NumPy/SciPy для совместимости со старым statsmodels из LightAutoML.
PyArrow закреплён на 25.0.1: PyArrow 26 требует NumPy 2 при импорте,
но это ограничение отсутствует в его метаданных, поэтому `pip check` его не обнаруживает.
Это изменит версии части пакетов внутри `titanic-dvc`.
Разрешение зависимостей проверено через `pip install --dry-run` на Python 3.12/macOS arm64;
это не заменяет проверку импорта и обучения после установки.
Некоторые зависимости поставляются исходниками, поэтому установка может занять время.

На этом Mac уже обнаружен Homebrew `libomp`. Если LightGBM всё же сообщит, что
не может загрузить `libomp.dylib`, установить его через `brew install libomp`.

## 3. Запустить сравнение через DVC

```bash
dvc repro
```

Этот запуск обновит подготовку и CatBoost, обучит Ludwig и LightAutoML,
оценит все три решения и создаст общую таблицу. Первый запуск заново обучает
CatBoost: старый результат не содержит сведений о времени и контрольных сумм для сравнения.
Не закрывать терминал до окончания. Обучение идёт на CPU.
У Ludwig до 40 эпох на каждый из пяти фолдов с ранней остановкой;
у LightAutoML ориентир 120 секунд на фолд. Это мягкий бюджет, а не строгий предел:
отдельное обучение может его превысить. Полное время заранее не гарантируется.

Если нужен поэтапный запуск:

```bash
dvc repro benchmark_catboost
dvc repro benchmark_ludwig
dvc repro benchmark_lightautoml
dvc repro compare
```

У каждой стадии автоматически выполняются необходимые предыдущие этапы.
Повторные запуски пропускают неизменившиеся результаты.
Исходный запуск `python solution.py` по-прежнему обучает только CatBoost;
для трёх решений использовать DVC.

## 4. Посмотреть результаты

```bash
cat results/benchmark/comparison.csv
dvc metrics show
```

`results/benchmark/comparison.csv` — общая таблица, отсортированная по убыванию
`oof_accuracy_05`. Выше accuracy и ROC AUC — лучше; ниже log loss — лучше.
`fit_predict_seconds` включает обучение и предсказание всех фолдов, сохранение
моделей и служебную работу; это приблизительное сравнение времени на одном компьютере.
Импорт библиотек и набор операций у разных решений отличаются.

Для каждого решения в `results/benchmark/{catboost,ludwig,lightautoml}/`:

- `metrics.json` — одинаковые метрики при фиксированном пороге 0.5;
- `oof_predictions.csv` — прогноз каждой обучающей строки моделью её фолда;
- `cv_scores.csv` — accuracy отдельных фолдов;
- `test_probabilities.csv`, `submission.csv` — прогноз Kaggle test;
- `run.json` — параметры, версии пакетов, время и контрольные суммы данных/признаков.

Модели Ludwig и LightAutoML лежат в `benchmark_models/`, модели CatBoost — в `models/`.
Новые результаты не перезаписывают прежние файлы `results/submission.csv` и `results/metrics.json`.
CatBoost в общей таблице тоже использует порог 0.5, независимо от настройки подбора
порога в исходном `evaluate`.

## Что делает сравнение сопоставимым

Все используют один `artifacts/prepared.pkl` с исходными строками, метками,
пятью StratifiedKFold-разбиениями и seed=42, а также один `artifacts/features.pkl`.
Ludwig и LightAutoML не создают собственные внешние фолды.
Проверяются ID, метки, вероятности, accuracy фолдов и контрольные суммы артефактов.
Подготовка признаков остаётся исходной: групповые агрегаты считаются без целевой
переменной по объединённым train/test; это трансдуктивная оценка. Члены одной
группы могут попасть в разные фолды.

Валидационный фолд используется также для ранней остановки/выбора моделей,
как у исходного CatBoost. Поэтому это практическое сравнение при одной схеме,
а не независимый финальный тест или nested CV. Kaggle test не имеет меток и
не используется для расчёта accuracy.

LightAutoML начинает с ограниченного CPU-пресета `linear_l2` + `cb` (CatBoost).
На этом Mac стадия LightAutoML ограничена одним потоком, включая OpenMP/BLAS
через переменные окружения в `dvc.yaml`: с четырьмя потоками наблюдалось
зависание внутри LightGBM, который используется также для отбора признаков.
Фолды, исходные признаки и метрики при этом остаются прежними.
То есть сравнивается ручной CatBoost с автоматизированным решением, которое
тоже может включать CatBoost, и нейросетью Ludwig. Это не сравнение трёх
полностью разных семейств алгоритмов. Изменять настройки можно в
`params.yaml → benchmark`; равенство времени обучения не обеспечивается.

## Сохранять эксперименты

Стадии трёх решений уже включены в DVC. Для именованных экспериментов, когда
новый код и конфигурация сохранены в Git, можно выполнить:

```bash
dvc exp run --name three-models
dvc exp run --name ludwig-60epochs -S benchmark.ludwig.epochs=60
dvc exp show
```

Создание Git-коммита и запуск обучения не выполнялись при подготовке папки.

Источники: [Ludwig на PyPI](https://pypi.org/project/ludwig/0.17.10/),
[LightAutoML на PyPI](https://pypi.org/project/lightautoml/0.4.2/),
[TabularAutoML API](https://lightautoml.readthedocs.io/en/latest/pages/modules/generated/lightautoml.automl.presets.tabular_presets.TabularAutoML.html).
