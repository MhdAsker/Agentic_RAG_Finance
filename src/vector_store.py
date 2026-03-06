import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Mock 10-K data for Apple
APPLE_10K_MOCK = """
Apple Inc. Form 10-K for the fiscal year ended September 30, 2023.
Financial Performance:
For the fiscal year 2023, Apple reported total net sales of $383.29 billion, a slight decrease from the $394.33 billion reported in 2022.
Gross margin for 2023 was $169.15 billion, resulting in a gross margin percentage of 44.1%, compared to 43.3% in 2022.
Operating income was $114.3 billion.
Net income was $97.00 billion, with diluted earnings per share (EPS) of $6.13.
The company's strong gross margin was driven by a favorable mix of Services revenue, which typically carries higher margins than Products revenue.
Services gross margin was 70.8%, while Products gross margin was 36.5%.
Apple continues to invest heavily in Research and Development (R&D), with R&D expenses totaling $29.92 billion in 2023.
"""

def setup_vector_store():
    # Make sure data directory exists
    if not os.path.exists("data"):
        os.makedirs("data")

    # Use DirectoryLoader to load both txt and pdf files from the /data directory
    # If the user drops a new file in there, it will automatically be picked up
    loader_txt = DirectoryLoader("data", glob="**/*.txt", loader_cls=TextLoader)
    loader_pdf = DirectoryLoader("data", glob="**/*.pdf", loader_cls=PyPDFLoader)
    
    docs_txt = loader_txt.load()
    docs_pdf = loader_pdf.load()
    
    docs = docs_txt + docs_pdf
    
    # If the directory is completely empty, provide a warning
    if not docs:
        print("WARNING: The 'data' directory is empty. The vector store has no knowledge base.")
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Check if FAISS index already exists locally
    if os.path.exists("data/faiss_index"):
        vectorstore = FAISS.load_local("data/faiss_index", embeddings, allow_dangerous_deserialization=True)
    else:
        vectorstore = FAISS.from_documents(splits, embeddings)
        vectorstore.save_local("data/faiss_index")
        
    return vectorstore

def get_retriever():
    vectorstore = setup_vector_store()
    return vectorstore.as_retriever(search_kwargs={"k": 2})

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    retriever = get_retriever()
    print("Vector Store setup complete. Test retrieval:")
    results = retriever.invoke("What was Apple's gross margin in 2023?")
    for r in results:
        print(f"- {r.page_content}")
