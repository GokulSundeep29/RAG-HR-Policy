from langchain_core.prompts import ChatPromptTemplate

def get_rag_prompt():
    """Get the RAG prompt template"""
    return ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant that answers questions based on the provided context.
        Provide clear, concise answers without including citation markers or chunk IDs in your response.
        If the context doesn't contain enough information, say so."""),
        ("human", """Context:
        {context}

        Question: {query}

        Answer:""")
    ])
