import streamlit as st
st.set_page_config(page_title="PDF Summarizer", layout="wide")
import pdfplumber
from transformers import pipeline

# Load summarizer once
@st.cache_resource
def load_summarizer():
    # return pipeline("summarization", model="facebook/bart-large-cnn")
    return pipeline("summarization", model="google/pegasus-arxiv")
    # If you want longer PDFs, try: return pipeline("summarization", model="allenai/led-large-16384")

summarizer = load_summarizer()

# Function to split text into chunks
def chunk_text(text, max_words=800):
    words = text.split()
    for i in range(0, len(words), max_words):
        yield " ".join(words[i:i + max_words])

st.title("📄 PDF Summarizer App")
st.write("Upload a PDF, extract its text, and get a concise AI-generated summary.")

# File uploader
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file is not None:
    with pdfplumber.open(uploaded_file) as pdf:
        text = " ".join(page.extract_text() for page in pdf.pages if page.extract_text())

    # Display raw text
    st.subheader("Extracted Text")
    st.text_area("Raw PDF text:", text[:3000] + "...", height=200)

    if st.button("Summarize"):
        with st.spinner("Summarizing..."):
            # Summarize in chunks
            summaries = []
            for chunk in chunk_text(text, max_words=400):
                summaries.append(
                    summarizer(chunk, max_length=200, min_length=80, do_sample=False)[0]['summary_text']
                )

            # Summarize the summaries into one final summary
            final_summary = summarizer(" ".join(summaries), max_length=200, min_length=80, do_sample=False)[0]['summary_text']

            st.subheader("Summary")
            st.write(final_summary)

            # Option to download
            st.download_button(
                label="Download Summary",
                data=final_summary,
                file_name="summary.txt",
                mime="text/plain"
            )
