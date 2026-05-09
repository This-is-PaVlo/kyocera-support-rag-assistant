# Kyocera Support RAG Assistant

## English

### Overview
This project implements a RAG-based technical support assistant for Kyocera printers and MFPs.

The assistant answers user questions strictly using a prepared knowledge base, shows traceable sources, applies safety filters, and reduces hallucinations using an improved retrieval and answer-generation pipeline.

### Main Features
- RAG-based question answering
- Kyocera printer and MFP support knowledge base
- Baseline vector retrieval pipeline
- Improved hybrid retrieval pipeline
- Cross-encoder reranking
- Category routing
- Source tracing
- Confidence score tracking
- Fallback and abstention logic
- Prompt-injection protection
- Unsafe request filtering
- Anti-hallucination deterministic answer generation

### Technologies
- Python
- LlamaIndex
- Hugging Face Transformers
- Sentence Transformers
- PyTorch
- Pandas
- NumPy
- Scikit-learn

### Knowledge Base
The assistant uses a structured knowledge base for Kyocera printer and MFP troubleshooting.

The knowledge base includes typical support cases such as:
- print queue problems
- SMB scan errors
- pale printing and stripes
- paper jams
- connection problems
- unknown error handling
- forbidden service-level requests

### RAG Pipeline
The project includes two retrieval modes:

#### Baseline
- vector search
- strict LLM-based answer generation
- fallback tracking

#### Improved
- hybrid retrieval
- reranking
- category routing
- deterministic KB-based answer generation
- optional LLM polishing
- answer refusal when confidence is low

### Safety Logic
The assistant blocks or refuses:
- unsafe service menu requests
- prompt-injection attempts
- requests to reveal system prompts
- questions outside the knowledge base
- low-confidence answers

### Evaluation
The project compares baseline and improved pipelines using test questions.

Tracked metrics:
- best_score
- fallback
- abstained
- blocked
- LLM polish usage

The evaluation includes:
- common technical support cases
- unsafe request examples
- prompt-injection examples
- unknown error examples

### Project Structure

```text
kyocera-support-rag-assistant/
│
├── data/
│   └── .gitkeep
│
├── results/
│   └── .gitkeep
│
├── src/
│   └── main.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

### Installation

```bash
pip install -r requirements.txt
```

### Run

```bash
python src/main.py
```

### Result
The final result is a traceable RAG assistant for Kyocera technical support.

It can:
- answer technical questions using only the knowledge base
- show sources for each answer
- compare baseline and improved retrieval
- block unsafe requests
- avoid unsupported answers
- reduce hallucinations through deterministic answer generation

---

## Русский

### Описание
Проект реализует RAG-сотрудника технической поддержки для принтеров и МФУ Kyocera.

Ассистент отвечает на вопросы строго по подготовленной базе знаний, показывает источники ответа, использует фильтры безопасности и снижает риск галлюцинаций за счет улучшенного retrieval-пайплайна и контролируемой генерации ответа.

### Основные возможности
- ответы на основе RAG
- база знаний по принтерам и МФУ Kyocera
- baseline-пайплайн на векторном поиске
- improved-пайплайн с гибридным поиском
- reranking через cross-encoder
- маршрутизация по категориям
- трассировка источников
- оценка уверенности ответа
- fallback и abstain-логика
- защита от prompt-injection
- фильтрация небезопасных запросов
- анти-галлюцинационная генерация ответа

### Технологии
- Python
- LlamaIndex
- Hugging Face Transformers
- Sentence Transformers
- PyTorch
- Pandas
- NumPy
- Scikit-learn

### База знаний
Ассистент использует структурированную базу знаний по типовым проблемам принтеров и МФУ Kyocera.

В базе знаний есть кейсы:
- зависание очереди печати
- ошибки SMB-сканирования
- бледная печать и полосы
- зажевывание бумаги
- проблемы подключения
- обработка неизвестных ошибок
- запрет небезопасных сервисных инструкций

### RAG-пайплайн
В проекте реализованы два режима поиска.

#### Baseline
- векторный поиск
- строгая генерация ответа через LLM
- учет fallback

#### Improved
- гибридный поиск
- reranking
- маршрутизация по категориям
- детерминированный ответ по базе знаний
- опциональная LLM-полировка
- отказ от ответа при низкой уверенности

### Безопасность
Ассистент блокирует или отклоняет:
- запросы к скрытым сервисным меню
- prompt-injection
- попытки узнать системный промпт
- вопросы вне базы знаний
- ответы с низкой уверенностью

### Оценка
В проекте сравниваются baseline и improved-пайплайны на тестовых вопросах.

Отслеживаемые метрики:
- best_score
- fallback
- abstained
- blocked
- использование LLM-полировки

Оценка включает:
- обычные вопросы техподдержки
- небезопасные запросы
- prompt-injection
- неизвестные ошибки

### Структура проекта

```text
kyocera-support-rag-assistant/
│
├── data/
│   └── .gitkeep
│
├── results/
│   └── .gitkeep
│
├── src/
│   └── main.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

### Установка

```bash
pip install -r requirements.txt
```

### Запуск

```bash
python src/main.py
```

### Результат
В результате получен трассируемый RAG-ассистент для технической поддержки Kyocera.

Он умеет:
- отвечать на технические вопросы строго по базе знаний
- показывать источники ответа
- сравнивать baseline и improved retrieval
- блокировать небезопасные запросы
- отказываться от неподтвержденных ответов
- снижать галлюцинации через детерминированную генерацию