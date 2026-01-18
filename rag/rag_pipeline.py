from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

class RAGPipeline:
    def __init__(self, vector_store):
        self.retriever = vector_store.as_retriever()

        self.llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2
)


        self.prompt = ChatPromptTemplate.from_template("""
        Answer the question using ONLY the context below.
        If the answer is not in the context, say "I don't know".

        Context:
        {context}

        Question:
        {question}
        """)

    def ask(self, question: str) -> str:
        docs = self.retriever.invoke(question)

        context = "\n\n".join(doc.page_content for doc in docs)

        messages = self.prompt.format_messages(
            context=context,
            question=question
        )

        response = self.llm.invoke(messages)
        return response.content
