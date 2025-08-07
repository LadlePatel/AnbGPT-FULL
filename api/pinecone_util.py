from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone, ServerlessSpec
from typing import List
from langchain_core.documents import Document
import os
from dotenv import load_dotenv
import fitz
from langdetect import detect 

load_dotenv()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=200, length_function=len)
embedding_function = OpenAIEmbeddings(model="text-embedding-3-large")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# Pinecone setup
pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "anbgpt"
dimension = 3072 

def index_exists(index_name):
    try:
        pc.describe_index(index_name)
        return True
    except Exception as e:
        if "NotFound" in str(e):
            return False
        raise e

if not index_exists(index_name):
    pc.create_index(
        name=index_name,
        dimension=dimension,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

index = pc.Index(index_name)
from langchain_pinecone import PineconeVectorStore
vectorstore = PineconeVectorStore(index_name=index_name, embedding=embedding_function)


def extract_text_from_pdf(file_path: str) -> List[Document]:
    doc = fitz.open(file_path)
    documents = []
    file_name = os.path.basename(file_path)

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        raw_text = page.get_text()  # type: ignore
        cleaned_text = raw_text.strip()

        if not cleaned_text:
            cleaned_text = "[NO TEXT FOUND ON PAGE]"

        try:
            language = detect(cleaned_text[:200])
        except:
            language = "unknown"

        documents.append(Document(
            page_content=cleaned_text,
            metadata={
                "page": page_num + 1,
                "source": file_name,
                "language": language
            }
        ))

    return documents

def load_and_split_document(file_path: str) -> List[Document]:
    
    # Load the file based on type
    if file_path.endswith('.pdf'):
        documents = extract_text_from_pdf(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")
    
    # Split content and preserve metadata
    result_documents = []
    for document in documents:
        chunks = text_splitter.split_text(document.page_content)

        # If no split happened (single chunk same as original), avoid duplication
        if len(chunks) == 1 and chunks[0] == document.page_content:
            result_documents.append(document)
        else:
            for chunk in chunks:
                result_documents.append(Document(
                    page_content=chunk,
                    metadata=document.metadata
                ))

    return result_documents

def index_document_to_pinecone(file_path: str, chat_sessionID: str) -> bool:
    try:
        chunks = load_and_split_document(file_path)
        
        for split in chunks:
            split.metadata['sessionID']=chat_sessionID
        
        vectorstore.add_documents(chunks)
        return True
    except Exception as e:
        print(f"Error indexing document: {e}")
        return False

def delete_doc_from_pinecone(chat_sessionID:str) -> bool:
    try:
        index = pc.Index(index_name)

        vectors_to_delete = []
        next_token = None
        batch_size = 1000

        while True:
            query_results = index.query(
                vector=[0] * dimension,  # type: ignore
                top_k=batch_size,        
                include_metadata=True,   
                cursor=next_token
            )

            if query_results and "matches" in query_results: # type: ignore
                for match in query_results["matches"]: # type: ignore
                    metadata = match.get("metadata", {})
                    if metadata.get("chat_sessionID"== chat_sessionID):
                        vectors_to_delete.append(match["id"])

                next_token = query_results.get("next_page_token", None) # type: ignore

                if not next_token:
                    break
            else:
                return "No vectors found or metadata retrieval failed." # type: ignore

        if vectors_to_delete:
            index.delete(ids=vectors_to_delete)
            return f"Successfully deleted {len(vectors_to_delete)} vectors with {source}." # type: ignore
        else:
            return f"No vectors found with {source}." # type: ignore
    except Exception as e:
        return f"Error deleting vectors for {source}: {str(e)}" # type: ignore

def show_metadata(chat_sessionID: str) -> List[dict]:
    try:
        metadata_list = []
        next_token = None
        batch_size = 1000

        while True:
            query_results = index.query(
                vector=[0] * dimension,  # type: ignore
                top_k=batch_size,
                include_metadata=True,
                cursor=next_token
            )

            if query_results and "matches" in query_results:  # type: ignore
                for match in query_results["matches"]:  # type: ignore
                    metadata_dict = match.get("metadata", {})
                    if metadata_dict.get("sessionID") == chat_sessionID:
                        metadata_list.append({
                            "vector_id": match["id"],
                            "metadata": metadata_dict
                        })

                next_token = query_results.get("next_page_token", None)  # type: ignore
                if not next_token:
                    break
            else:
                return []

        return metadata_list
    except Exception as e:
        print(f"Error retrieving vector metadata: {str(e)}")
        return []