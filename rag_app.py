import chromadb
import cohere
import streamlit as st
from typer import prompt

# Initialize a persistent local chromadb
client = chromadb.PersistentClient(path="./my_chroma_db")

collection = client.get_or_create_collection(
    name="RAG_Assistant",
    metadata={"hnsw:space": "cosine"}
    )
#Initialize Cohere client
cohere_client = cohere.ClientV2()

# Example query to retrieve relevant chunks based on a query with 4 results
st.title("RAG Assistant with ChromaDB and Cohere")
st.markdown("This app developed by Toni M. uses ChromaDB and Cohere to perform a similarity search on the content of PDF files to answer user questions.")
user_query = st.text_area("Ask a question about the content of the pdf file: ", key="user_query")


if st.button("Get Answers"):
    if user_query:
        results = collection.query(
            query_texts=[user_query],
            n_results=4
        )
        # Extract retrieved text documents
        retrieved_docs = results['documents'][0]
        context = "\n\n".join(retrieved_docs)
        prompt = f"""
            You are a helpful assistant. Use the following context to answer the question.
            If the context does not contain the answer, say "I cannot find the answer in the provided documents."
            
            Context:
            {context}
            
            Question: {user_query}
            
            Answer:
            """
        system_prompt = """You're a helpful assistant who looks answers up for a user in a pdf files and returns the answer to the user's question. If the answer is not in the pdf, you say 'I'm sorry, I don't have access to that information."""    
        # Step C: Send query and context to Cohere Chat
        response = cohere_client.chat(
            messages= [{"role":"system","content":system_prompt},{"role":"user", "content":prompt}],
            model="command-a-03-2025", #most performant model for chat-based tasks, 
            temperature=0.3
            )
            
        # Step D: Display results
        st.success("Response generated!")
        st.write(response.message.content[0].text)



   