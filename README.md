# MachineSound AI

Учебное приложение сравнивает звук двигателя с образцами корпуса IDMT-ISA-ELECTRIC-ENGINE. Три независимые модели выдают классы `good`, `broken` и `heavyload`. Результат показывает сходство с корпусом, не определяет причину неисправности и не является разрешением на эксплуатацию. При расхождении моделей общий диагноз не формируется.

В корпусе каждому классу соответствует только один двигатель, а официальный test уже использовался при предварительном выборе спектрального метода. Поэтому результаты не подтверждают качество на новых двигателях. Подробные результаты и ограничения приведены в [исследовании](reports/audio.md), ход работы — в [журнале](PROGRESS.md).

## Подготовка данных и обучение

Нужны Python 3.12 и `uv`, Go, Node.js и Docker Compose. Данные и веса не входят в репозиторий. Используется [IDMT-ISA-ELECTRIC-ENGINE v1](https://zenodo.org/records/7551261), авторы Sascha Grollmisch, Jakob Abeßer, Judith Liebetrau и Hanna Lukashevich; лицензия CC BY-SA 4.0 согласно описанию архива. Для ZIP и фрагментов требуется около 4 ГБ.

Скачайте архив в `data/raw/IDMT-ISA-ELECTRIC-ENGINE.zip` и выполните:

```bash
uv sync --group dev
uv run python -m machine_sound.data
uv run python -m machine_sound.svm
uv run python -m machine_sound.cnn
uv run python -m machine_sound.evaluate
```

Скрипт подготовки проверяет MD5 `88e30729a12090b5df38198795518ea5` до извлечения, заголовки WAV, исходные записи, числа классов и пересечения ID и SHA-256 между train и test. Обучение использует только train. Прогнозы и графики исследования создаются локально в `reports/`; веса — в `artifacts/`.

## Запуск приложения

```bash
docker compose up -d --build
bash scripts/smoke.sh data/audio/train_cut/engine1_good/pure_0.wav
```

Откройте `http://localhost:8080`. Выберите WAV длительностью от 1 до 30 секунд и размером не более 16 МиБ. Данные и веса не включаются в образы: три артефакта и манифест подключаются к сервису анализа только для чтения, SQLite хранит лишь сводку без аудио и имени файла. Для остановки используйте `docker compose down`.

Для проверки компонентов:

```bash
uv run pytest -q
(cd api && go test ./... && go vet ./...)
(cd web && npm ci && npm test -- --run && npm run build)
docker compose config -q
```

## Локальная модель пояснений

Go API по умолчанию обращается к Ollama за `machinesound-qwen:v1`. Проверялась Qwen3.5-9B-Q8_0.gguf; можно использовать уже имеющийся локальный файл, создав `Modelfile` с доступным абсолютным путём:

```text
FROM /path/to/Qwen3.5-9B-Q8_0.gguf
```

Зарегистрируйте модель командой `ollama create machinesound-qwen:v1 -f Modelfile`. Файл GGUF и `Modelfile` с личным путём не публикуются. `OLLAMA_MODEL` и `OLLAMA_URL` настраиваются через окружение или `.env`; для Docker на macOS адрес по умолчанию — `http://host.docker.internal:11434`. В Ollama передаются только метки и предупреждения, а пользователю показываются проверенные фразы. Без Ollama или при тайм-ауте все три метки сохраняются, а пояснение помечается `fallback`. Первая загрузка большой модели может занять больше пяти секунд; после прогрева доступен источник `ollama`.

## Примеры для защиты

Следующие примеры можно найти в локальном `reports/predictions.csv` по источнику и номеру фрагмента; записи относятся к уже использованному test. Здесь перечислены результаты CNN на исходных трёхсекундных фрагментах:

| Источник | Номер | Истина | Ответ CNN |
|---|---:|---|---|
| engine1_good / atmo_high | 24 | good | good |
| engine2_broken / atmo_low | 0 | broken | broken |
| engine3_heavyload / atmo_high | 0 | heavyload | heavyload |
| engine1_good / atmo_high | 0 | good | heavyload — ошибка |

Для обсуждения устойчивости используйте созданный локально `reports/length.png` и соответствующие строки `length_1s`, `length_2s`, `clean_3s` в `reports/metrics.csv`. Матрицы ошибок, шум и ограничения описаны в [отчёте](reports/audio.md).
