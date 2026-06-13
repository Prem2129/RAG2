import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from deep_translator import GoogleTranslator
import faiss
import numpy as np
import re

st.set_page_config(page_title="Multilingual PDF Assistant")

st.title("📄 Multilingual PDF Assistant")

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    reader = PdfReader(uploaded_file)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text

    st.success("PDF Loaded Successfully!")

    # ------------------------
    # Chunking
    # ------------------------

    chunks = []

    chunk_size = 500

    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size])

    # ------------------------
    # Embedding Model
    # ------------------------

    @st.cache_resource
    def load_model():
        return SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

    model = load_model()

    embeddings = model.encode(chunks)

    # ------------------------
    # FAISS
    # ------------------------

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(np.array(embeddings))

    st.success("Knowledge Base Created!")

    query = st.text_input(
        "Ask your question\nExample:\n(Telugu) What is compulsory licensing?"
    )

    if query:

        match = re.match(r"\((.*?)\)\s*(.*)", query)

        if match:
            language = match.group(1).strip().lower()
            question = match.group(2).strip()
        else:
            language = "english"
            question = query

        language_map = {
            "english": "en",
            "telugu": "te",
            "hindi": "hi",
            "tamil": "ta",
            "kannada": "kn",
            "malayalam": "ml",
            "bengali": "bn",
            "marathi": "mr",
            "gujarati": "gu",
            "punjabi": "pa",
            "odia": "or"
        }

        target_lang = language_map.get(language, "en")

        query_embedding = model.encode([question])

        D, I = index.search(
            np.array(query_embedding),
            k=3
        )

        retrieved_chunks = []

        for idx in I[0]:
            retrieved_chunks.append(
                chunks[idx]
            )

        answer = "\n".join(retrieved_chunks)

        translated_answer = GoogleTranslator(
            source="auto",
            target=target_lang
        ).translate(answer)

        st.subheader("Question")
        st.write(question)

        st.subheader("Requested Language")
        st.write(language.title())

        st.subheader("Answer")
        st.write(translated_answer)