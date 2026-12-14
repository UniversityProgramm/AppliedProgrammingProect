# MachineSound AI

Учебное приложение сравнивает звук двигателя с образцами корпуса IDMT-ISA-ELECTRIC-ENGINE. Три отдельно обученные модели выдают классы: `good` — норма, `broken` — неисправность, `heavyload` — высокая нагрузка. Результат показывает сходство с корпусом, не определяет причину неисправности и не является разрешением на эксплуатацию. При расхождении моделей общий диагноз не формируется.

В корпусе каждому классу соответствует только один двигатель, а официальный test уже использовался при предварительном выборе спектрального метода. Поэтому результаты не подтверждают качество на новых двигателях. Подробные результаты и ограничения приведены в [исследовании](reports/audio.md), ход работы — в [журнале](PROGRESS.md).

## Как работает приложение

1. Пользователь выбирает WAV в браузере. Страница на React отправляет файл через Go API во внутренний сервис Python.
2. Сервис проверяет WAV, переводит моно- или стереозапись в моно 44 100 Гц, делит её на окна по три секунды и нормализует сигнал. Последнее короткое окно дополняется нулями.
3. Три модели независимо классифицируют каждое окно: SVM с RBF-ядром использует MFCC, линейная SVM — спектральные пики, CNN — log-Mel-спектрограмму. Для всей записи каждая модель выбирает класс большинством голосов; результатом остаются три отдельных ответа.
4. Go запрашивает пояснение у локальной Qwen через Ollama и сохраняет в SQLite только сводку. Модель получает метки и предупреждения, выбирает коды разрешённых фраз; API проверяет их и формирует текст. При недоступной LLM используется локальный шаблон.

## Технологии

- **Аудио и модели:** Python 3.12, `uv`, NumPy, SciPy, soundfile, scikit-learn, PyTorch; FastAPI и Uvicorn для внутреннего сервиса.
- **Сервер:** Go 1.27.4, Gin и SQLite; Ollama и Qwen — необязательны для классификации.
- **Интерфейс и сборка:** React, TypeScript, Vite, Nginx и Docker Compose. Тесты: pytest, Go test и Vitest.

## Подготовка данных и обучение

Для подготовки данных и обучения нужны Python 3.12 через `uv`; для запуска приложения — Docker с Compose. Для локальных тестов Go и интерфейса также нужны Go 1.27.4 и Node.js 24 с npm; внутри Docker они устанавливаются в образы. Данные и веса не входят в репозиторий. Используется [IDMT-ISA-ELECTRIC-ENGINE v1](https://zenodo.org/records/7551261), авторы Sascha Grollmisch, Jakob Abeßer, Judith Liebetrau и Hanna Lukashevich; лицензия CC BY-SA 4.0 согласно описанию архива. Для ZIP и фрагментов требуется около 4 ГБ.

Из чистой копии загрузите архив и обучите модели:

```bash
git clone https://github.com/UniversityProgramm/AppliedProgrammingProect.git
cd AppliedProgrammingProect
mkdir -p data/raw
curl -L --fail -o data/raw/IDMT-ISA-ELECTRIC-ENGINE.zip 'https://zenodo.org/api/records/7551261/files/IDMT-ISA-ELECTRIC-ENGINE.zip/content'
uv python install 3.12
uv sync --group dev
uv run python -m machine_sound.data
uv run python -m machine_sound.svm
uv run python -m machine_sound.cnn
uv run python -m machine_sound.evaluate
```

Скрипт подготовки проверяет MD5 `88e30729a12090b5df38198795518ea5` до извлечения, заголовки WAV, исходные записи, числа классов и пересечения ID и SHA-256 между train и test. Обучение использует только train. Прогнозы и графики исследования создаются локально в `reports/`; веса — в `artifacts/`. Команда исследования необязательна для запуска интерфейса. Проверка одного файла через CLI:

```bash
uv run python -m machine_sound.predict data/audio/train_cut/engine1_good/pure_0.wav --model all
```

## Запуск приложения

```bash
docker compose up -d --build --wait
bash scripts/smoke.sh data/audio/train_cut/engine1_good/pure_0.wav
```

Откройте `http://localhost:8080`. Выберите WAV длительностью от 1 до 30 секунд и размером не более 16 МиБ. Данные и веса не включаются в образы: три артефакта и манифест подключаются к сервису анализа только для чтения, SQLite хранит лишь сводку без аудио и имени файла. Первый образ ML может занять около 19,6 ГБ: Linux-версия PyTorch в lock-файле включает CUDA-библиотеки, хотя приложение использует CPU; для образов и кэша требуется дополнительное место. Для остановки используйте `docker compose down`.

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

Установите Ollama или используйте уже установленный. Запустите локальный сервер `ollama serve`, затем зарегистрируйте модель командой `ollama create machinesound-qwen:v1 -f Modelfile`. Файл GGUF и `Modelfile` с личным путём не публикуются. `OLLAMA_MODEL` и `OLLAMA_URL` настраиваются через окружение или `.env`; для Docker на macOS адрес по умолчанию — `http://host.docker.internal:11434`. Обратите внимание: `OLLAMA_URL=http://127.0.0.1:11434` из `.env.example` подходит для Go на хосте, но не для Go в контейнере. Для Compose на macOS укажите `OLLAMA_URL=http://host.docker.internal:11434` или не задавайте переменную и используйте значение Compose по умолчанию. В Ollama передаются только метки и предупреждения, а пользователю показываются проверенные фразы. Без Ollama или при тайм-ауте все три метки сохраняются, а пояснение помечается `fallback`. Первая загрузка большой модели может занять больше пяти секунд; после прогрева доступен источник `ollama`.

## Примеры для защиты

Следующие примеры можно найти в локальном `reports/predictions.csv` по источнику и номеру фрагмента; записи относятся к уже использованному test. Здесь перечислены результаты CNN на исходных трёхсекундных фрагментах:

| Источник | Номер | Истина | Ответ CNN |
|---|---:|---|---|
| engine1_good / atmo_high | 24 | good | good |
| engine2_broken / atmo_low | 0 | broken | broken |
| engine3_heavyload / atmo_high | 0 | heavyload | heavyload |
| engine1_good / atmo_high | 0 | good | heavyload — ошибка |

Для обсуждения устойчивости используйте созданный локально `reports/length.png` и соответствующие строки `length_1s`, `length_2s`, `clean_3s` в `reports/metrics.csv`. Матрицы ошибок, шум и ограничения описаны в [отчёте](reports/audio.md).
