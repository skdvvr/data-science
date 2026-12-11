# Домашние работы по Data Science

| № | Папка | Содержание |
|---|---|---|
| 1 | [01_spaceship_titanic](01_spaceship_titanic/) | Первая работа Spaceship Titanic: ноутбук и прогнозы |
| 2 | [02_spaceship_titanic_improved](02_spaceship_titanic_improved/README.md) | Улучшенная модель Titanic, исходники и объяснение решения |
| 3 | [03_dvc](03_dvc/README.md) | CatBoost, воспроизводимый пайплайн DVC, эксперименты и DVCLive |
| 4 | [04_ludwig_automl](04_ludwig_automl/BENCHMARK.md) | Сравнение CatBoost, Ludwig и LightAutoML на общих фолдах |
| 5 | [05_embeddings_qdrant](05_embeddings_qdrant/README.md) | Fine-tune эмбеддингов и семантический поиск товаров в Qdrant |

Команды каждой работы запускаются из её папки. Для работ 3 и 4 используется
общий корневой `.dvc/`, но собственные `dvc.yaml`, параметры, данные и результаты.
Работа 3 содержит только пять стадий CatBoost; работа 4 добавляет Ludwig/AutoML.
Это самостоятельные учебные версии, поэтому часть кода и данных повторяется.
Зависимости новой работы с эмбеддингами устанавливайте в отдельное окружение.

Материалы доклада Phi-3 и статья находятся в [materials](materials/).
Скачанный воркшоп сохранён в `05_embeddings_qdrant/reference/highload_2025/`.
Его архивы, Docker-образы, кеш моделей, изображения и старая база исключены из Git.
Исходный каталог из 1000 товаров включён в новую работу отдельно.

Соответствие прежних путей:

| Было | Стало |
|---|---|
| `space_ship_first` | `01_spaceship_titanic` |
| `Spaceship_Titanic_second` | `02_spaceship_titanic_improved` |
| `Spaceship_Titanic_second_reworked` | `04_ludwig_automl`; версия только с DVC выделена в `03_dvc` |
| `HighLoad 2025 Embeddings Workshop` | `05_embeddings_qdrant/reference/highload_2025` |
| `doc` | `materials/phi3_report` |

Git-история не переписывалась. После проверки можно сохранить перенос и новую
работу одним коммитом; `git add -A` позволит Git распознать перемещения файлов.
