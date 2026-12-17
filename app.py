import hashlib
from pathlib import Path

import chromadb
import ollama
import streamlit as st
from docx import Document
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

APP_DIR = Path(__file__).parent
DB_DIR = APP_DIR / "chroma_db"
COLLECTION_NAME = "knowledge_base"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = "qwen2.5:3b"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150

st.set_page_config(page_title="Local RAG", page_icon="📚", layout="wide")
st.title("Локальная RAG-система")
st.caption("Документы → векторный поиск → ответ локальной языковой модели")


@st.cache_resource
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def extract_text(uploaded_file):
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        document = Document(uploaded_file)
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    if suffix == ".txt":
        raw = uploaded_file.getvalue()
        for encoding in ("utf-8", "utf-8-sig", "cp1251"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="replace")
    raise ValueError("Поддерживаются только PDF, DOCX и TXT.")


def split_into_chunks(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + size // 2:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def index_document(uploaded_file):
    text = extract_text(uploaded_file)
    chunks = split_into_chunks(text)
    if not chunks:
        return 0, "В документе не удалось извлечь текст. Возможно, PDF содержит только сканы."

    model = get_embedding_model()
    embeddings = model.encode(chunks, normalize_embeddings=True, show_progress_bar=False)
    collection = get_collection()
    file_hash = hashlib.sha256(uploaded_file.getvalue()).hexdigest()[:16]
    ids = [f"{file_hash}-{i}" for i in range(len(chunks))]
    metadatas = [{"source": uploaded_file.name, "chunk": i + 1} for i in range(len(chunks))]
    collection.upsert(ids=ids, documents=chunks, metadatas=metadatas, embeddings=embeddings.tolist())
    return len(chunks), None


with st.sidebar:
    st.header("База знаний")
    st.write(f"Фрагментов в базе: **{get_collection().count()}**")
    uploaded_files = st.file_uploader(
        "Загрузить документы",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )
    if st.button("Индексировать документы", type="primary", disabled=not uploaded_files):
        for file in uploaded_files:
            with st.spinner(f"Обрабатываю: {file.name}"):
                try:
                    count, error = index_document(file)
                    if error:
                        st.warning(f"{file.name}: {error}")
                    else:
                        st.success(f"{file.name}: добавлено фрагментов — {count}")
                except Exception as exc:
                    st.error(f"Ошибка при обработке {file.name}: {exc}")
        st.rerun()

st.subheader("Задайте вопрос по загруженным документам")
question = st.text_input("Вопрос", placeholder="Например: Какие основные выводы содержатся в документе?")
top_k = st.slider("Количество найденных фрагментов", min_value=1, max_value=8, value=4)

if st.button("Найти ответ", type="primary", disabled=not question.strip()):
    collection = get_collection()
    total = collection.count()
    if total == 0:
        st.warning("Сначала загрузите и проиндексируйте хотя бы один документ.")
    else:
        try:
            with st.spinner("Ищу релевантные фрагменты и формирую ответ..."):
                model = get_embedding_model()
                query_embedding = model.encode(question, normalize_embeddings=True).tolist()
                results = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(top_k, total),
                    include=["documents", "metadatas", "distances"],
                )
                docs = results.get("documents", [[]])[0]
                metas = results.get("metadatas", [[]])[0]
                distances = results.get("distances", [[]])[0]
                context_parts = []
                for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
                    context_parts.append(
                        f"[Источник {i}: {meta.get('source', 'неизвестен')}, фрагмент {meta.get('chunk', '?')}]\n{doc}"
                    )
                context = "\n\n".join(context_parts)
                prompt = (
                    "Ответь на вопрос пользователя, опираясь только на контекст ниже. "
                    "Если в контексте нет ответа, прямо скажи об этом. Не выдумывай факты. "
                    "Отвечай на русском языке.\n\n"
                    f"КОНТЕКСТ:\n{context}\n\nВОПРОС:\n{question}"
                )
                response = ollama.chat(
                    model=LLM_MODEL,
                    messages=[
                        {"role": "system", "content": "Ты помощник, отвечающий по предоставленным документам."},
                        {"role": "user", "content": prompt},
                    ],
                )
                answer = response.message.content
            st.markdown("### Ответ")
            st.write(answer)
            with st.expander("Найденные фрагменты и источники", expanded=True):
                for i, (doc, meta, distance) in enumerate(zip(docs, metas, distances), start=1):
                    st.markdown(f"**{i}. {meta.get('source', 'неизвестен')} — фрагмент {meta.get('chunk', '?')}**")
                    st.caption(f"Косинусное расстояние: {distance:.4f}")
                    st.write(doc)
                    st.divider()
        except Exception as exc:
            st.error(f"Не удалось выполнить запрос. Проверьте, что Ollama запущен и модель {LLM_MODEL} доступна. Подробности: {exc}")

st.caption("Первая учебная версия. База ChromaDB хранится локально в папке chroma_db.")
