"""
pipeline.py — LangChain RAG pipeline with conversation memory
Uses Amazon Bedrock for LLM + embeddings, FAISS for vector store
LangChain 0.3+ compatible — uses message history instead of deprecated memory
"""

import os
from langchain_aws import BedrockEmbeddings, ChatBedrock
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

AWS_REGION  = os.getenv("AWS_REGION", "us-east-1")
LLM_MODEL   = "us.amazon.nova-lite-v1:0"
EMBED_MODEL = "amazon.titan-embed-text-v1"


def get_embeddings():
    return BedrockEmbeddings(
        model_id=EMBED_MODEL,
        region_name=AWS_REGION
    )


def build_vectorstore(documents: list) -> FAISS:
    """Chunk documents and build FAISS vector store."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"  Split into {len(chunks)} chunks")

    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    print(f"  FAISS vector store built")
    return vectorstore


class LexBotChain:
    """Conversational RAG chain with manual chat history management."""

    def __init__(self, vectorstore: FAISS):
        self.retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )
        self.llm = ChatBedrock(
            model_id=LLM_MODEL,
            region_name=AWS_REGION,
            model_kwargs={"temperature": 0.1, "maxTokens": 2048}
        )
        self.chat_history = []

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are LexBot, an expert legal document analyst.
Use the following legal document excerpts to answer the question.
Be precise, cite section numbers when relevant, and flag important legal implications.
If the answer is not in the document, clearly state that.

Legal Document Context:
{context}"""),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ])

    def _format_docs(self, docs):
        return "\n\n".join(doc.page_content for doc in docs)

    def ask(self, question: str) -> dict:
        """Ask a question with conversation memory."""
        # Retrieve relevant docs
        docs = self.retriever.invoke(question)
        context = self._format_docs(docs)

        # Build chain
        chain = self.prompt | self.llm | StrOutputParser()

        # Invoke with history
        answer = chain.invoke({
            "context": context,
            "chat_history": self.chat_history,
            "question": question,
        })

        # Update history
        self.chat_history.append(HumanMessage(content=question))
        self.chat_history.append(AIMessage(content=answer))

        # Get sources
        sources = list({
            doc.metadata.get("source", "Document")
            for doc in docs
        })

        return {"answer": answer, "sources": sources}

    def clear_history(self):
        self.chat_history = []


def build_rag_chain(vectorstore: FAISS) -> LexBotChain:
    return LexBotChain(vectorstore)


def ask(chain: LexBotChain, question: str) -> dict:
    return chain.ask(question)