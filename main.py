import os
from dotenv import load_dotenv

from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import PyPDFLoader
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

def summarize_pdf(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load_and_split()
    llm = ChatGoogleGenerativeAI(temperature = 0, model = "gemini-2.5-flash")
    chain = load_summarize_chain(llm, chain_type = "map_reduce")
    summary = chain.invoke(docs)

    return summary

if __name__ == "__main__":
    summary = summarize_pdf('Resume_Bhoomika S.pdf')

    print("Summary:")
    print(summary["output_text"])