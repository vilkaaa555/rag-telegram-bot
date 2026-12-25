import os
import uuid
import requests
import urllib3
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

load_dotenv()

embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="instructions",
    metadata={"hnsw:space": "cosine"}
)

GIGACHAT_AUTH_KEY = os.getenv("GIGACHAT_AUTH_KEY", "").strip()
GIGACHAT_OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
GIGACHAT_API_URL = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"


def get_gigachat_token() -> str:
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
        "RqUID": str(uuid.uuid4()),
        "Authorization": f"Basic {GIGACHAT_AUTH_KEY}"
    }
    data = {"scope": "GIGACHAT_API_PERS"}
    response = requests.post(
        GIGACHAT_OAUTH_URL,
        headers=headers,
        data=data,
        verify=False,
        timeout=30
    )
    response.raise_for_status()
    return response.json()["access_token"]


def extract_text_with_pages(file_path: str):
    if file_path.lower().endswith(".txt"):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return [(1, f.read())]
    elif file_path.lower().endswith(".pdf"):
        reader = PdfReader(file_path)
        result = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                result.append((i, text))
        return result
    else:
        raise ValueError("Поддерживаются только TXT и PDF")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c for c in chunks if c.strip()]


def add_document(file_path: str) -> int:
    doc_name = os.path.basename(file_path)
    try:
        collection.delete(where={"document": doc_name})
    except Exception:
        pass

    pages = extract_text_with_pages(file_path)
    all_chunks, all_metas, all_ids = [], [], []

    for page_num, page_text in pages:
        for chunk in chunk_text(page_text):
            idx = len(all_chunks)
            all_chunks.append(chunk)
            all_metas.append({
                "document": doc_name,
                "page": page_num,
                "chunk_id": idx
            })
            all_ids.append(f"{doc_name}_p{page_num}_{idx}")

    if not all_chunks:
        raise ValueError("В документе не найдено текста")

    embeddings = embedder.encode(all_chunks).tolist()
    collection.add(
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metas,
        ids=all_ids
    )
    return len(all_chunks)


def query_rag(question: str) -> str:
    q_embedding = embedder.encode([question]).tolist()
    results = collection.query(query_embeddings=q_embedding, n_results=3)

    docs = results['documents'][0]
    metadatas = results['metadatas'][0]
    distances = results['distances'][0]

    # Подняли порог до 0.85, чтобы правильные фрагменты не отбрасывались
    if not docs or distances[0] > 0.85:
        return "В загруженных документах информация по этому вопросу не найдена."

    context = "\n---\n".join([
        f"[Документ: {meta['document']}, стр. {meta['page']}]\n{doc}"
        for doc, meta in zip(docs, metadatas)
    ])

    prompt = f"""Ты — ассистент по учебным инструкциям компании.
Отвечай ТОЛЬКО на основе предоставленного контекста.
Если в контексте нет ответа, напиши ровно: "В инструкциях нет информации по этому вопросу."
Обязательно укажи название документа и номер страницы, откуда взят ответ.

Контекст:
{context}

Вопрос: {question}
"""

    token = get_gigachat_token()
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {token}"
    }
    payload = {
        "model": "GigaChat",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1
    }

    response = requests.post(
        GIGACHAT_API_URL,
        headers=headers,
        json=payload,
        verify=False,
        timeout=60
    )
    response.raise_for_status()
    answer = response.json()["choices"][0]["message"]["content"].strip()

    if "нет информации" in answer.lower():
        return "В загруженных документах информация по этому вопросу не найдена."
    return answer