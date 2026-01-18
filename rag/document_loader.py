from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DocumentLoader:
    def load(self, path: str):
        loader = TextLoader(path)
        documents = loader.load()

        # Bigger chunks for conceptual understanding
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,      # was 200
            chunk_overlap=100    # was 20
        )

        return splitter.split_documents(documents)
