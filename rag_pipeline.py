
import pandas as pd
import numpy as np
import faiss
import requests
from sentence_transformers import SentenceTransformer

# Configuration
DATASET_PATH = "data/college_faq.csv"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "qwen2.5:3b"
OLLAMA_URL = "http://localhost:11434/api/chat"

REFUSAL_MESSAGE = "I could not find this information in the provided dataset."

# Load embedding model
embedding_model = SentenceTransformer(EMBEDDING_MODEL)


def load_dataset():
    """Load and clean the college FAQ dataset."""

    df = pd.read_csv(DATASET_PATH)

    # Remove empty and duplicate records
    df = df.dropna(subset=["question", "answer"])
    df = df.drop_duplicates(subset=["question", "answer"])

    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()
    df["category"] = df["category"].fillna("General").astype(str)

    # Convert each row into searchable text
    df["content"] = (
        "Category: " + df["category"]
        + "\nQuestion: " + df["question"]
        + "\nAnswer: " + df["answer"]
    )

    return df.reset_index(drop=True)


def create_vector_store(df):
    """Generate embeddings and create a FAISS index."""

    documents = df["content"].tolist()

    embeddings = embedding_model.encode(
        documents,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index


def retrieve_documents(question, df, index, top_k=3):
    """Retrieve the most relevant FAQ records."""

    question_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.asarray(
        question_embedding, dtype="float32"
    )

    scores, indices = index.search(question_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            results.append({
                "record": df.iloc[int(idx)],
                "score": float(score)
            })

    return results


def generate_answer(question, retrieved_documents):
    """Generate an answer using only retrieved dataset context."""

    if not retrieved_documents:
        return REFUSAL_MESSAGE

    # Conservative similarity check; tune after testing
    if retrieved_documents[0]["score"] < 0.35:
        return REFUSAL_MESSAGE

    context = "\n\n".join(
        item["record"]["content"]
        for item in retrieved_documents
    )

    prompt = f"""
You are a college FAQ assistant.

Answer the user's question using ONLY the information
provided in the context below.

Rules:
1. Do not use outside knowledge.
2. Do not invent facts or details.
3. If the context does not contain the answer, reply exactly:
{REFUSAL_MESSAGE}
4. Give a clear and concise answer.

Context:
{context}

User question:
{question}

Answer:
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": "Answer strictly from the supplied context."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "stream": False,
                "options": {
                    "temperature": 0
                }
            },
            timeout=120
        )

        response.raise_for_status()

        answer = response.json()["message"]["content"].strip()

        return answer

    except requests.exceptions.RequestException as error:
        return f"Could not connect to Ollama. Details: {error}"


def answer_question(question, df, index):
    """Run retrieval and answer generation."""

    retrieved_documents = retrieve_documents(
        question, df, index
    )

    answer = generate_answer(
        question, retrieved_documents
    )

    return answer, retrieved_documents


# Build the dataset and FAISS index
df = load_dataset()
vector_index = create_vector_store(df)
