import os

from dotenv import load_dotenv
import google.generativeai as genai

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from ingest import DocumentIngestor
from prompts import build_prompt
from utils import build_context, format_sources
from web_search import WebSearcher


load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found.")

genai.configure(api_key=GOOGLE_API_KEY)

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.6-flash"
)


class MedicalRAG:

    def __init__(self):

        self.embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.model = genai.GenerativeModel(MODEL_NAME)

        self.web = WebSearcher()

    ############################################################

    def ingest(self, uploaded_files):

        ingestor = DocumentIngestor()

        ingestor.ingest_uploaded_files(uploaded_files)

    ############################################################

    def retrieve(self, question, k=4):

        db = Chroma(
            persist_directory="chroma_db",
            embedding_function=self.embedding_model
        )

        retriever = db.as_retriever(
            search_kwargs={"k": k}
        )

        docs = retriever.invoke(question)

        return docs

    ############################################################

    def _answer_from_documents(self, question):

        docs = self.retrieve(question)

        if len(docs) == 0:

            return None

        context = build_context(docs)

        prompt = build_prompt(question, context)

        response = self.model.generate_content(prompt)

        answer = response.text

        if "could not find" in answer.lower():
            return None

        return {
            "answer": answer,
            "confidence": min(1.0, len(docs) / 4),
            "source_type": "documents",
            "sources": format_sources(docs)
        }

    ############################################################

    def ask(self, question, mode="hybrid"):

        ####################################################
        # Documents Only
        ####################################################

        if mode == "documents":

            result = self._answer_from_documents(question)

            if result:

                return result

            return {
                "answer": "I could not find this information in the uploaded medical documents.",
                "confidence": 0.0,
                "source_type": "documents",
                "sources": []
            }

        ####################################################
        # Web Only
        ####################################################

        if mode == "web":

            return self.web.search(question)

        ####################################################
        # Hybrid
        ####################################################

        result = self._answer_from_documents(question)

        if result:

            return result

        return self.web.search(question)
