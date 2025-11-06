from langchain.chains import RetrievalQA

class RAGApp:
    def __init__(self, llm_engine, retriever):
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm_engine.model,
            retriever=retriever,
            chain_type="stuff"
        )

    def query(self, question: str):
        return self.qa_chain.run(question)
