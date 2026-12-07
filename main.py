
import uuid
import os
import numpy as np

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()

def data_ingestion(FILE_PATH):
    loader = PyPDFLoader(file_path=FILE_PATH)
    documents = loader.load()
    return documents


def chunking(doc):
    d = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )
    splitedtext = d.split_documents(doc)
    return splitedtext


class embedding:
    def __init__(self, text, model="all-MiniLM-L6-v2"):
        self.text = text
        self.model = model

    def loadmodel(self):
        m = SentenceTransformer(self.model)
        return self.generate(m)

    def generate(self, m):
        t = []

        if not isinstance(self.text, str):
            for doc in self.text:
                md = f"source-{doc.metadata['source']},page-{doc.metadata['page_label']}"
                final = doc.page_content + "." + md
                t.append(final)
        else:
            t.append(self.text)

        embeddings = m.encode(t)
        return embeddings


class vectordb:
    def __init__(self, embedding, chunks):
        self.client = chromadb.Client()
        self.collections = self.client.get_or_create_collection(name="thrid3")
        self.chunks = chunks
        self.embeddings = embedding

    def add_doc(self):
        chunklist = []

        for chunk in self.chunks:
            chunklist.append(chunk.page_content)

        self.collections.add(
            documents=chunklist,
            ids=[str(uuid.uuid4()) for c in chunklist],
            embeddings=self.embeddings.tolist(),
            metadatas=[d.metadata for d in self.chunks]
        )


class RAGretrivel:
    def __init__(self, query, collections):
        self.query = query
        self.collections = collections

    def search(self):
        queryembedding = embedding(self.query)
        embeddings = queryembedding.loadmodel()

        response = self.collections.query(
            query_embeddings=embeddings.tolist(),
            n_results=3
        )

        context = response["documents"][0]
        return context


class EnhancedRagretrivel:
    def __init__(self, collections, query):
        self.collections = collections
        self.query = query
        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    def search(self):
        queryembedding = embedding(self.query)
        embeddings = queryembedding.loadmodel()

        response = self.collections.query(
            query_embeddings=embeddings.tolist(),
            n_results=10
        )

        pairs = [
            (self.query, doc)
            for doc in response["documents"][0]
        ]

        scores = self.reranker.predict(pairs)

        ranked_docs = [
            doc for score, doc in sorted(
                zip(scores, response["documents"][0]),
                key=lambda x: x[0],
                reverse=True
            )
        ]

        context = ranked_docs[:3]
        return context


def llmintegration(context, question):
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        api_key=os.getenv("GOOGLE_API_KEY")
    )

    contexttext = "\n\n".join(context)

    prompt = f"""
    You are a helpful AI assistant designed to answer questions using retrieved context.

    CONTEXT:
    {contexttext}

    USER QUESTION:
    {question}

    INSTRUCTIONS:
    1. Carefully read and understand the entire context before answering.
    2. Find information in the context relevant to the question.
    3. You may infer answers from facts and explanations in the context.
    4. Combine information from multiple parts if necessary.
    5. Answer in clear, simple, informative language.
    6. Do not make up facts or use outside knowledge.
    7. If context has partial information, mention what is missing.
    8. Include the metadata provided at the end.
    9. If context contains no relevant information, respond:
    "I don't have enough information in the provided context to answer this question."
    """

    result = llm.invoke(prompt)
    print(result.content)


FILE_PATH = "https://arxiv.org/pdf/2408.09869"

print("1. Loading PDF...", flush=True)
doc = data_ingestion(FILE_PATH)

print("2. Chunking PDF...", flush=True)
p = chunking(doc)

print("3. Generating document embeddings...", flush=True)
e = embedding(p)
embeddings = e.loadmodel()

print("4. Adding to ChromaDB...", flush=True)
v = vectordb(embeddings, p)
v.add_doc()

print("5. Initializing retriever...", flush=True)
retrivel = EnhancedRagretrivel(
    v.collections,
    "What is OCR?"
)

print("6. Retrieving relevant chunks...", flush=True)
context = retrivel.search()

print("7. Sending context to Gemini...", flush=True)
llmintegration(context, "What is OCR?")

print("8. Completed!", flush=True)
