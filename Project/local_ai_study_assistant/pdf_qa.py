
import ollama

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util


# --------------------------------
# 1. Load local embedding model
# --------------------------------

EMBEDDING_MODEL = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# --------------------------------
# 2. Extract text from PDF
# --------------------------------

def extract_pdf_text(pdf_file):

    reader = PdfReader(pdf_file)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():
            pages.append(
                f"Page {page_number}:\n{text}"
            )

    return "\n\n".join(pages)


# --------------------------------
# 3. Split text into chunks
# --------------------------------

def split_into_chunks(text, chunk_size=800, overlap=150):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# --------------------------------
# 4. Create embeddings
# --------------------------------

def create_embeddings(chunks):

    embeddings = EMBEDDING_MODEL.encode(
        chunks,
        convert_to_tensor=True
    )

    return embeddings


# --------------------------------
# 5. Find relevant chunks
# --------------------------------

def retrieve_relevant_chunks(
    question,
    chunks,
    embeddings,
    top_k=3
):

    question_embedding = EMBEDDING_MODEL.encode(
        question,
        convert_to_tensor=True
    )

    scores = util.cos_sim(
        question_embedding,
        embeddings
    )[0]

    best_indices = scores.topk(
        k=min(top_k, len(chunks))
    ).indices.tolist()

    return [chunks[index] for index in best_indices]


# --------------------------------
# 6. Ask Qwen using PDF context
# --------------------------------

def ask_pdf_question(question, chunks, embeddings):

    relevant_chunks = retrieve_relevant_chunks(
        question,
        chunks,
        embeddings
    )

    context = "\n\n".join(relevant_chunks)

    prompt = f"""
You are a helpful study assistant.

Answer the student's question using the PDF context below.

If the answer is not available in the provided context,
say that the PDF does not contain enough information.

PDF CONTEXT:
{context}

STUDENT QUESTION:
{question}

Give a clear and beginner-friendly answer.
"""

    response = ollama.chat(
        model="qwen2.5-coder:1.5b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.message.content


# --------------------------------
# 7. Process uploaded PDF
# --------------------------------

def process_pdf(pdf_file):

    text = extract_pdf_text(pdf_file)

    if not text.strip():
        raise ValueError(
            "No readable text found. "
            "This PDF may contain scanned images."
        )

    chunks = split_into_chunks(text)

    embeddings = create_embeddings(chunks)

    return chunks, embeddings
