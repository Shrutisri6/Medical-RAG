# ingest.py

import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


class DocumentIngestor:

    def __init__(
        self,
        data_folder="data",
        persist_directory="chroma_db",
    ):

        self.data_folder = data_folder
        self.persist_directory = persist_directory

        os.makedirs(self.data_folder, exist_ok=True)
        os.makedirs(self.persist_directory, exist_ok=True)

        self.embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            separators=["\n\n", "\n", ".", " ", ""],
        )

    # --------------------------------------------------
    # Load PDFs
    # --------------------------------------------------

    def load_documents(self):

        documents = []

        pdf_files = [
            f
            for f in os.listdir(self.data_folder)
            if f.lower().endswith(".pdf")
        ]

        for pdf in pdf_files:

            pdf_path = os.path.join(self.data_folder, pdf)

            loader = PyPDFLoader(pdf_path)

            docs = loader.load()

            for doc in docs:
                doc.metadata["source"] = pdf

            documents.extend(docs)

        return documents

    # --------------------------------------------------
    # Split Documents
    # --------------------------------------------------

    def split_documents(self, documents):

        return self.text_splitter.split_documents(documents)

    # --------------------------------------------------
    # Create / Update Chroma Database
    # --------------------------------------------------

    def create_vector_database(self, chunks):

        db = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embedding_model,
        )

        db.add_documents(chunks)

        # Explicitly release the connection
        del db

    # --------------------------------------------------
    # Complete Ingestion
    # --------------------------------------------------

    def ingest(self):

        print("\nLoading PDFs...")

        documents = self.load_documents()

        if not documents:
            print("No PDF files found.")
            return

        print(f"Loaded {len(documents)} pages.")

        chunks = self.split_documents(documents)

        print(f"Created {len(chunks)} chunks.")

        self.create_vector_database(chunks)

        print("Vector database updated successfully.")

    # --------------------------------------------------
    # Upload PDFs from Streamlit
    # --------------------------------------------------

    def ingest_uploaded_files(self, uploaded_files):

        os.makedirs(self.data_folder, exist_ok=True)

        for uploaded_file in uploaded_files:

            save_path = os.path.join(
                self.data_folder,
                uploaded_file.name,
            )

            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

        self.ingest()


# --------------------------------------------------
# Run Standalone
# --------------------------------------------------

if __name__ == "__main__":

    ingestor = DocumentIngestor()
    ingestor.ingest()
