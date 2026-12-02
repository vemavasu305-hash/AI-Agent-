---
title: AI Agent for Intelligent Document Analysis and Question Answering
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
python_version: 3.10
---

# AI Agent for Intelligent Document Analysis and Question Answering

This Gradio application allows users to:

- Upload PDF, DOCX and TXT documents.
- Extract and preprocess document text.
- Split text into overlapping chunks.
- Generate semantic embeddings using `all-MiniLM-L6-v2`.
- Retrieve relevant passages using cosine similarity.
- Extract answers using `deepset/minilm-uncased-squad2`.
- Generate short extractive summaries using TF-IDF sentence ranking.

## How to use

1. Open the **Upload Documents** tab.
2. Upload one or more PDF, DOCX or TXT files.
3. Select **Process Documents** and wait for the processing status.
4. Open the **Ask Questions** tab.
5. Enter a question about the uploaded documents and select **Ask AI**.

## Notes

- Answers are extracted from uploaded document text; this is not a generative LLM.
- Similarity and QA model scores are model scores, not guaranteed accuracy percentages.
- Scanned PDFs containing only images may require OCR before upload.
- Documents and their in-memory embeddings are session/runtime data. They are not permanently stored by this application.
- The first launch downloads the pretrained models and may take several minutes.
- For larger documents or heavier traffic, select a Space hardware tier with sufficient RAM and CPU/GPU resources.
