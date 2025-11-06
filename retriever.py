from langchain.vectorstores import FAISS, Chroma

class RetrieverFactory:
    @staticmethod
    def create(config: dict):
        r_type = config.get("retriever_type", "faiss")
        index_path = config.get("vector_index_path", None)

        if r_type == "faiss":
            import faiss
            return FAISS.load_local(index_path)
        elif r_type == "chroma":
            return Chroma(persist_directory=index_path)
        else:
            raise ValueError(f"Unsupported retriever type: {r_type}")

class AsyncRetriever:
    def __init__(self, retriever):
        self.retriever = retriever

    async def aretrieve(self, query: str):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.retriever.get_relevant_documents, query)
