# Document Q&A Agent

Сервис RAG для вопросов и ответов по загруженным документам (PDF/TXT/MD/PNG/JPG).

## Что делает

- Отвечает только по проиндексированному содержимому документов.
- Возвращает ответ и ссылки (`quote`, `source`, `page`).
- Явно сообщает, если ответа в документе нет.
- Поддерживает OCR для изображений и сканов (Tesseract).

## Стек

- FastAPI (`/ingest`, `/query`, `/health`)
- LLM через OpenRouter-совместимый API
- Локальные эмбеддинги `sentence-transformers` (BGE)
- Векторное хранилище FAISS

## Быстрый старт

1. Установка

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Конфигурация

```bash
copy .env.example .env
```

Минимально задайте:
- `OPENROUTER_API_KEY`
- `OPENROUTER_URL`

3. Запуск

```bash
python run.py
```

Swagger: `http://localhost:8000/docs`

## API

| Метод | Путь | Описание |
|---|---|---|
| GET | `/health` | Проверка доступности |
| POST | `/ingest` | Загрузка файлов для индексации |
| POST | `/query` | Вопрос к документам |

## Оценка качества

### 1) Прогон кейсов через curl

Основной раннер: `test_curl.sh`.

Он:
- проверяет `/health`;
- опционально делает `/ingest`;
- выполняет `/query` по всем кейсам из `tests/eval_cases.json`;
- сохраняет:
  - `eval_results_curl.json`
  - `eval_summary_curl.json`

Запуск без ingest:

```bash
bash test_curl.sh
```

Запуск с ingest:

```bash
INGEST_DOC=doc.pdf bash test_curl.sh
```

### 2) Пост-метрики

Скрипт `scripts/compute_metrics.py` считает метрики по `eval_results*.json`:
- ROUGE-L
- BLEU
- METEOR (если доступен `wordnet`)
- опционально LLM-as-a-judge

```bash
python scripts/compute_metrics.py \
  --results eval_results_curl.json \
  --test-set tests/eval_cases.json \
  --output eval_metrics.json
```

LLM-as-a-judge:

```bash
python scripts/compute_metrics.py \
  --results eval_results_curl.json \
  --test-set tests/eval_cases.json \
  --output eval_metrics_judge.json \
  --llm-judge \
  --max-judge-cases 18
```

## Структура

- `src/api/main.py` — API
- `src/agent/pipeline.py` — retrieval + generation + цитирование
- `src/documents/` — загрузка, OCR, чанкинг
- `src/retrieval/store.py` — FAISS и эмбеддинги
- `scripts/compute_metrics.py` — расчёт метрик и judge
- `test_curl.sh` — прогон кейсов через curl
- `tests/eval_cases.json` — тест-кейсы
