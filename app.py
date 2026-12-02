import os
import re
import numpy as np
import torch
import gradio as gr

from pypdf import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

# Models used in the original notebook
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
QA_MODEL_NAME = "deepset/minilm-uncased-squad2"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load models once when the Space starts, not on every question.
print("Loading embedding model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=str(DEVICE))

print("Loading extractive question-answering model...")
qa_tokenizer = AutoTokenizer.from_pretrained(QA_MODEL_NAME)
qa_model = AutoModelForQuestionAnswering.from_pretrained(QA_MODEL_NAME)
qa_model.to(DEVICE)
qa_model.eval()

# In-memory document index. Uploaded files are processed for the current app session.
documents = []
chunks = []
embeddings = None
vector_database = []


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_text_from_file(file_path):
    filename = os.path.basename(file_path)
    extension = os.path.splitext(filename)[1].lower()
    extracted = []

    if extension == ".pdf":
        reader = PdfReader(file_path)
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                extracted.append({
                    "filename": filename,
                    "content": page_text,
                    "location": f"Page {page_number}"
                })

    elif extension == ".docx":
        doc = Document(file_path)
        content = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if content.strip():
            extracted.append({
                "filename": filename,
                "content": content,
                "location": "Document"
            })

    elif extension == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
            content = file.read()
        if content.strip():
            extracted.append({
                "filename": filename,
                "content": content,
                "location": "Text file"
            })

    return extracted


def process_user_documents(file_paths):
    global documents, chunks, embeddings, vector_database

    documents = []
    chunks = []
    vector_database = []
    embeddings = None

    if not file_paths:
        return "Please upload at least one PDF, DOCX or TXT document."

    for file_path in file_paths:
        try:
            documents.extend(extract_text_from_file(file_path))
        except Exception as error:
            print(f"Could not read {os.path.basename(file_path)}: {error}")

    if not documents:
        return "No readable text was found. Scanned/image-only PDFs may need OCR before upload."

    # Original notebook uses 40-word chunks with 10-word overlap (step = 30).
    for doc in documents:
        doc["cleaned_content"] = preprocess_text(doc["content"])
        words = doc["cleaned_content"].split()

        for start in range(0, len(words), 30):
            chunk_text = " ".join(words[start:start + 40])
            if chunk_text.strip():
                chunks.append({
                    "filename": doc["filename"],
                    "text": chunk_text,
                    "location": doc["location"]
                })

    if not chunks:
        return "No text chunks could be created from the uploaded documents."

    chunk_texts = [chunk["text"] for chunk in chunks]
    embeddings = embedding_model.encode(
        chunk_texts,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    for index, vector in enumerate(embeddings):
        vector_database.append({
            "id": index,
            "filename": chunks[index]["filename"],
            "text": chunks[index]["text"],
            "location": chunks[index]["location"],
            "embedding": vector
        })

    unique_files = sorted({doc["filename"] for doc in documents})
    return (
        "Documents processed successfully!\n"
        f"Documents: {len(unique_files)}\n"
        f"Text sections/pages: {len(documents)}\n"
        f"Chunks created: {len(chunks)}\n"
        f"Embeddings generated: {len(embeddings)}"
    )


def semantic_search(query, top_k=3, min_similarity=0.20):
    if not query or not query.strip() or embeddings is None or len(chunks) == 0:
        return []

    query_vector = embedding_model.encode(
        [query.strip()],
        convert_to_numpy=True,
        show_progress_bar=False
    )
    scores = cosine_similarity(query_vector, embeddings)[0]
    best_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for index in best_indices:
        score = float(scores[index])
        if score >= min_similarity:
            item = chunks[index].copy()
            item["similarity_score"] = score
            results.append(item)
    return results


def summarize_document(text, num_sentences=3):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [sentence.strip() for sentence in sentences if len(sentence.strip()) > 10]

    if not sentences:
        return "No text available for summarization."
    if len(sentences) <= num_sentences:
        return " ".join(sentences)

    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(sentences)
        scores = np.asarray(matrix.sum(axis=1)).flatten()
        selected = sorted(np.argsort(scores)[-num_sentences:])
        return " ".join(sentences[index] for index in selected)
    except ValueError:
        return " ".join(sentences[:num_sentences])


def extract_answer(question, context):
    if not question or not question.strip() or not context or not context.strip():
        return "", 0.0

    encoded = qa_tokenizer(
        question.strip(),
        context.strip(),
        return_tensors="pt",
        truncation="only_second",
        max_length=512,
        return_offsets_mapping=True
    )
    offsets = encoded.pop("offset_mapping")[0].tolist()
    sequence_ids = encoded.sequence_ids(0)
    model_inputs = {key: value.to(DEVICE) for key, value in encoded.items()}

    with torch.no_grad():
        output = qa_model(**model_inputs)

    start_logits = output.start_logits[0]
    end_logits = output.end_logits[0]

    input_ids = model_inputs["input_ids"][0].tolist()
    cls_id = qa_tokenizer.cls_token_id
    cls_index = input_ids.index(cls_id) if cls_id in input_ids else 0
    null_score = float(start_logits[cls_index] + end_logits[cls_index])

    valid_positions = [
        i for i, sequence_id in enumerate(sequence_ids)
        if sequence_id == 1 and offsets[i][1] > offsets[i][0]
    ]

    best_score = -float("inf")
    best_span = None
    max_answer_tokens = 25

    for start_index in valid_positions:
        end_limit = min(start_index + max_answer_tokens, len(sequence_ids) - 1)
        for end_index in range(start_index, end_limit + 1):
            if sequence_ids[end_index] != 1 or offsets[end_index][1] <= offsets[end_index][0]:
                break
            score = float(start_logits[start_index] + end_logits[end_index])
            if score > best_score:
                best_score = score
                best_span = (start_index, end_index)

    if best_span is None:
        return "", 0.0

    margin = best_score - null_score
    confidence = float(torch.sigmoid(torch.tensor(margin)).item())
    if margin < 1.5:
        return "", confidence

    start_index, end_index = best_span
    char_start = offsets[start_index][0]
    char_end = offsets[end_index][1]
    answer = re.sub(r"\s+", " ", context[char_start:char_end]).strip()

    if not answer:
        return "", confidence
    return answer, confidence


def chat_with_documents(question):
    if not question or not question.strip():
        return "Please enter a question."
    if not chunks or embeddings is None:
        return "Please upload and process documents first."

    try:
        results = semantic_search(question.strip(), top_k=3, min_similarity=0.20)
        if not results:
            return (
                "I couldn't find relevant passages in the uploaded documents. "
                "Try rephrasing your question or check whether the answer is in the documents."
            )

        # Summary-style questions use the retrieved document passages.
        summary_keywords = [
            "about", "summary", "summarize", "overview",
            "main topic", "subject", "what does this document",
            "what is this pdf"
        ]
        if any(keyword in question.lower() for keyword in summary_keywords):
            context = " ".join(dict.fromkeys(item["text"] for item in results))
            answer = summarize_document(context, num_sentences=3)
            return (
                "ANSWER TYPE: Document Summary\n\n"
                f"ANSWER:\n{answer}\n\n"
                f"SOURCE DOCUMENT(S): {', '.join(dict.fromkeys(x['filename'] for x in results))}\n\n"
                f"SIMILARITY SCORE: {results[0]['similarity_score']:.4f}"
            )

        # Extract an answer from each retrieved passage separately to avoid mixing sources.
        candidates = []
        for result in results:
            answer, confidence = extract_answer(question.strip(), result["text"])
            if answer and confidence >= 0.70:
                combined_score = confidence * result["similarity_score"]
                candidates.append((combined_score, answer, confidence, result))

        if not candidates:
            return (
                "I couldn't identify a reliable direct answer in the retrieved document passages.\n"
                "The answer may not be stated in the uploaded documents, or try asking more specifically.\n\n"
                f"Best retrieval similarity: {results[0]['similarity_score']:.4f}"
            )

        candidates.sort(key=lambda item: item[0], reverse=True)
        _, answer, confidence, source = candidates[0]

        return (
            f"ANSWER:\n{answer}\n\n"
            f"SOURCE DOCUMENT: {source['filename']}\n"
            f"LOCATION: {source.get('location', 'Not available')}\n"
            f"SIMILARITY SCORE: {source['similarity_score']:.4f}\n"
            f"QA MODEL SCORE: {confidence:.4f}\n\n"
            "NOTE: This is an extractive QA model, not a generative LLM. "
            "Model scores are not accuracy percentages."
        )
    except Exception as error:
        return f"Question answering error: {error}"


def upload_documents(files):
    if not files:
        return "Please upload at least one document."
    paths = [file.name if hasattr(file, "name") else file for file in files]
    try:
        return process_user_documents(paths)
    except Exception as error:
        return f"Document processing error: {error}"


with gr.Blocks(theme=gr.themes.Soft(), title="AI Document Q&A Agent") as demo:
    gr.Markdown("# AI Agent for Intelligent Document Analysis and Question Answering")
    gr.Markdown(
        "Upload PDF, DOCX or TXT files, process them, and ask questions "
        "based on the content of your uploaded documents."
    )

    with gr.Tab("Upload Documents"):
        file_input = gr.File(
            label="Upload PDF, DOCX or TXT",
            file_count="multiple",
            file_types=[".pdf", ".docx", ".txt"],
            type="filepath"
        )
        upload_button = gr.Button("Process Documents", variant="primary")
        upload_output = gr.Textbox(label="Document Processing Status", lines=5)
        upload_button.click(
            fn=upload_documents,
            inputs=file_input,
            outputs=upload_output
        )

    with gr.Tab("Ask Questions"):
        question_input = gr.Textbox(
            label="Enter Your Question",
            placeholder="Ask a question about your uploaded document...",
            lines=2
        )
        ask_button = gr.Button("Ask AI", variant="primary")
        answer_output = gr.Textbox(label="AI Agent Answer", lines=12)
        ask_button.click(
            fn=chat_with_documents,
            inputs=question_input,
            outputs=answer_output
        )
        question_input.submit(
            fn=chat_with_documents,
            inputs=question_input,
            outputs=answer_output
        )

if __name__ == "__main__":
    demo.queue().launch()
