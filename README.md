# WorkTrack AI Assistant

CrewAI-ассистент для проекта WorkTrack — системы управления техническими
заданиями и этапами клиентских работ.

Ассистент проверяет готовность постановки задачи до передачи исполнителю:
находит пропущенные обязательные поля, неоднозначные формулировки и риски
приёмки. Решение использует именно GigaChat API; Ollama оставлен только как
локальный резервный провайдер, переключаемый через `.env`.

## Что проверяет Tool

`assess_work_item` принимает задачу в JSON и проверяет:

- название и описание ожидаемого результата;
- проверяемые критерии приёмки;
- приоритет из словаря WorkTrack;
- исполнителя и срок;
- формат зависимостей;
- субъективные слова вроде «нормально», «удобно» и «как-нибудь».

Tool не обращается к WorkTrack API и ничего не записывает в основной проект.
Его можно подключить к CRUD задач, когда соответствующий endpoint появится.

## Запуск

Требуется Python 3.12 или 3.13. На Intel macOS `crewai==1.15.22` нельзя
установить нативно из-за отсутствующего wheel одной из транзитивных
зависимостей; используйте Linux-контейнер или CI.

```bash
cp .env.example .env
# заполнить GIGACHAT_CREDENTIALS в .env
uv sync --all-groups
uv run python -m ai.run_agent
```

HTTP API реализован на Litestar и запускается через ASGI-сервер Granian:

```bash
APP_HOST=0.0.0.0 APP_PORT=8000 uv run python -m ai.server
```

- `GET /health` — состояние процесса, выбранный провайдер и модель;
- `POST /assess` — запуск проверки, тело: `{"request": "текст постановки"}`.
- `GET /schema/swagger` — интерактивная OpenAPI-документация Litestar.

`0.0.0.0` открывает порт на всех сетевых интерфейсах. В текущей реализации у
API нет аутентификации, поэтому такой режим предназначен только для доверенной
локальной сети или контейнерного окружения.

Переключение на локальную модель не требует правки кода:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5-coder:7b
OLLAMA_BASE_URL=http://localhost:11434
```

## Агенты и оркестрация

Crew из двух агентов, паттерн **sequential** (ADR 004):

| Агент | Роль | Инструменты |
|---|---|---|
| Аналитик качества постановок | находит неполноту, неоднозначность и непроверяемые критерии | `assess_work_item`, `search_docs`, `read_file`, `search_codebase`, `run_linter` |
| Ревьюер результата | проверяет, что каждое замечание подтверждено доказательством, и возвращает JSON по контракту | `read_file` |

Итог валидируется моделью `CrewResult` (`verdict`, `score`, `summary`,
`findings`, `recommendations`, `changed_files`, `sources`) — ADR 005.

## Инструменты

| Tool | Что делает | Ошибки |
|---|---|---|
| `assess_work_item` | проверка готовности постановки WorkTrack | возвращает JSON `status=error` |
| `read_file` | чтение текстового файла бэкенда по пути от `AI_REPO_ROOT` | deny-list, выход за корень, бинарный файл, размер |
| `search_codebase` | поиск подстроки по коду и документации | нет совпадений — пустой список |
| `run_linter` | `ruff check` в бэкенде с таймаутом | нет ruff, таймаут |
| `search_docs` | семантический поиск по документации (RAG, ChromaDB) | индекс недоступен |
| `get_openapi_schema` | сводка OpenAPI учебного стенда: только GET `/openapi.json`, без описаний | ошибки подключения и 5xx повторяются один раз; остальные возвращаются без повтора |

Бэкенд только читается. Изменения в него попадают исключительно Pull Request'ом
человека; помощник не пишет в репозиторий бэкенда.

## RAG

Индекс строится из README, ADR, CONTRIBUTING, docstrings и документации
помощника. Файлы из deny-list (`.env*`, ключи, `secrets/`, `.git/`) и фрагменты,
похожие на токены, не индексируются. Эмбеддинги — Ollama (`nomic-embed-text`),
хранилище — ChromaDB (`ai/rag-index`, в Git не попадает). При перестроении
устаревшие чанки удаляются после успешной записи новых. Неизменённые чанки
переиспользуются по хешу текста и идентификатору модели эмбеддингов; запись и
удаление не являются атомарной транзакцией. Подробности — ADR 003.

```bash
ollama pull nomic-embed-text
uv run python -m ai rag "как применяются миграции в бэкенде"
```

## Запуск сценариев

```bash
# проверка одной постановки одним агентом (практика 1)
uv run python -m ai assess "Название: ... Описание: ... Критерии: ..."

# полный Crew: аналитик + ревьюер, JSON по контракту
uv run python -m ai crew

# семантический поиск по документации бэкенда
uv run python -m ai rag "как устроен health-check"
```

Ожидаемый результат `crew`: JSON с `verdict`, `score`, `summary`, списком
`findings` и путём к трассе в `ai/traces/`. Код возврата 2 — контракт нарушен,
результат помечен `blocked`.

## Переменные окружения

| Переменная | Назначение |
|---|---|
| `LLM_PROVIDER` | `gigachat` (облако) или `ollama` (локально) — переключение без правки кода |
| `GIGACHAT_CREDENTIALS`, `GIGACHAT_MODEL`, `GIGACHAT_SCOPE` | облачный провайдер |
| `OLLAMA_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_EMBEDDING_MODEL` | локальный провайдер и эмбеддинги |
| `AI_REPO_ROOT` | путь к репозиторию бэкенда WorkTrack |
| `AI_BACKEND_URL` | базовый адрес схемы: для Litestar WorkTrack `http://127.0.0.1:8000/schema`, для учебного стенда — `http://127.0.0.1:8000`; Tool добавляет `/openapi.json` |
| `AI_LLM_MAX_RETRIES`, `AI_LLM_TIMEOUT_SECONDS` | повторы и таймаут вызова модели |
| `AI_AGENT_MAX_ITER`, `AI_CREW_TIMEOUT_SECONDS` | границы выполнения Crew |
| `AI_RAG_INDEX_PATH`, `AI_RAG_TOP_K` | индекс и размер выборки RAG |

Если локальная модель недоступна, помощник после повторов завершается понятной
ошибкой; переключение на облако — смена `LLM_PROVIDER`. Подробности —
`docs/reliability.md`.

## Проверки

```bash
uv run ruff check .
uv run pytest tests tests_course  # быстрые тесты и обязательные тесты курса
uv run pytest tests_crew   # Crew и Tools настоящие, LLM фальшивая
# При запущенном локальном бэкенде — отдельная интеграционная проверка:
WORKTRACK_SCHEMA_BASE=http://127.0.0.1:8000/schema uv run pytest tests_integration
```

CI (`.github/workflows/ci.yml`) запускает два отдельных шага на каждый Pull
Request: `tests/` и `tests_crew/`. Реальные вызовы моделей в CI запрещены.

Трассы реальных запусков сохраняются в `ai/traces/*.jsonl`. В Git попадают
только явно отобранные учебные трассы без секретов и персональных данных.

## Документация

- `docs/adr-001-agent-tool-design.md` — дизайн первого Tool и GigaChat.
- `docs/adr-002-code-tools.md` — инструменты чтения кода и deny-list.
- `docs/adr-003-rag.md` — RAG и векторное хранилище.
- `docs/adr-004-crew.md` — два агента и sequential-оркестрация.
- `docs/adr-005-result-contract.md` — контракт `CrewResult`.
- `docs/adr-006-reliability.md` — повторы, таймауты, тесты без модели.
- `docs/reliability.md` — фактические лимиты и поведение при сбоях.
- `docs/tool-contract.md`, `docs/tools-spec-cycle2.md` — контракты инструментов.
