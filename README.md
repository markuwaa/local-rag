# Local RAG

Локальная учебная RAG-система на Python, Streamlit, ChromaDB, Sentence Transformers и Ollama.

## Требования

- Python 3.12
- Ollama и модель `qwen2.5:3b`
- Windows 10/11 или Linux/macOS

## Установка в Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
ollama pull qwen2.5:3b
```

## Запуск

```powershell
ollama serve
```

В другом окне PowerShell, из папки проекта:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Откройте адрес, который покажет Streamlit (обычно http://localhost:8501).

## Использование

1. Загрузите PDF, DOCX или TXT в боковой панели.
2. Нажмите «Индексировать документы».
3. Введите вопрос и нажмите «Найти ответ».
4. Раскройте найденные фрагменты, чтобы проверить источники.

Первая загрузка модели эмбеддингов скачивает её из Hugging Face. Эмбеддинги рассчитываются на CPU, чтобы не занимать видеопамять GTX 1060.

## Ограничения первой версии

- PDF со сканами без текстового слоя не распознаются (OCR пока не подключён).
- Индексация одинакового файла повторно обновляет его фрагменты, но удалённые/изменившиеся старые фрагменты автоматически пока не очищаются.
- Это локальный учебный прототип, не production-система.
