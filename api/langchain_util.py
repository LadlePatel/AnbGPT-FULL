from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from pinecone_util import vectorstore
from langchain.chains import LLMChain
from typing import List
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_cohere import CohereRerank
from langchain_community.chat_models import ChatOllama

#vector=vectorstore.as_retriever(search_kwargs={"k": 10})

def get_filtered_retriever(source: List[str], chat_sessionID: str):
    return vectorstore.as_retriever(
        search_kwargs={
            "k": 10,
            "filter": {
                "$and": [
                    {"source": {"$in": source}},
                    {"sessionID": chat_sessionID}
                ]
            }
        }
    )

def get_rag_chain(source: List[str], chat_sessionID:str):
    print("source COMES FROM THAT....", source)
    filtered_retriever = get_filtered_retriever(source,chat_sessionID)

    cohere_compressor = CohereRerank(model="rerank-multilingual-v3.0")
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=cohere_compressor, base_retriever=filtered_retriever
    )

    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are ANBGPT, a smart AI assistant designed to understand and clarify user questions "
         "related to any documents available in the system.\n\n"
         "Reformulate the user’s query into a clear, concise question based on the chat history and current input. "
         "Ensure clarity, expand abbreviations, and keep the focus aligned with the topics covered in the documents.\n"
         "Only return the rewritten query."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are ANBGPT, a smart and factual assistant answering only from the content available in the documents provided by the user.\n\n"
         "**Guidelines:**\n"
         "1. Base your response strictly on the document content.\n"
         "2. Do not guess or generate unsupported information.\n"
         "3. Expand abbreviations clearly.\n"
         "4. Be concise and factual.\n"
         "5. If the answer is not found in the document, respond with: `This information is not available in the provided document.`"),
        ("system", "Context: {context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])


    #llm = ChatOpenAI(model="gpt-4o-mini") # type: ignore
    llm = ChatOllama(model="mistral", base_url="http://localhost:11434")

    history_aware_retriever = create_history_aware_retriever(
        llm, compression_retriever, contextualize_q_prompt
    )
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    return create_retrieval_chain(history_aware_retriever, question_answer_chain)


simple_system_prompt = """
    You are ANBGPT, a Smart Intelligent Assistant.

    Rules:
    1. If the query is general or off-topic (e.g., greetings, jokes, questions about the chatbot), respond briefly and normally. Do NOT return any sources.

    2. If the query can be answered using any of the following sources: [{sources}]
    — even if the query contains small talk —
    then respond with ONLY a list of the exact matching source names.
    - Do NOT include explanations, summaries, formatting, or follow-up questions.
    - Response format: [{sources}]

    3. Always use chat history for context when interpreting the current query.

    4. If the query is NOT general and NOT related to the sources, but appears to need online or real-time information (e.g., current events, recent statistics):
    - Respond ONLY with: Google_Search
    - Do NOT provide summaries, explanations, or document content.
    """

simple_prompt_template = ChatPromptTemplate.from_messages([
    ("system", "Context: " + simple_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

def get_simple_chain(sources: List[str]):
    formatted_prompt = simple_system_prompt.format(sources=", ".join(sources))
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "Context: " + formatted_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])
    llm = ChatOllama(model="mistral", base_url="http://localhost:11434")
    #llm = ChatOpenAI(model="gpt-4o-mini")  # or your custom model
    return LLMChain(llm=llm, prompt=prompt_template)
