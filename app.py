import os
import requests
from langchain.prompts import PromptTemplate
from langchain.utilities import SerpAPIWrapper
#import streamlit as st
from openai import OpenAI
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
#from langchain.embeddings import OpenAIEmbeddings
from PIL import Image
import tempfile
import streamlit.components.v1 as components


# Set Groq API
from dotenv import load_dotenv
load_dotenv()
client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=st.secrets['GROQ_API_KEY']
)


# Google Search via SerpAPI
def search_google(query):
    api_key = st.secrets.get("SERPAPI_KEY", "")
    if not api_key:
        return "Search engine not configured."
    params = {
        "q": query,
        "api_key": api_key,
        "engine": "google",
        "num" :8
}
    response = requests.get("https://serpapi.com/search", params=params)
    if response.status_code == 200:
        data = response.json()
        if "organic_results" in data and data["organic_results"]:
            # Extract top 3–4 snippets
            snippets = []
            for result in data["organic_results"][:4]:
                snippet = result.get("snippet")
                if snippet:
                    snippets.append(snippet)

            if snippets:
                # Join them into a longer multi-line answer
                return "\n\n".join(snippets)

            return "No snippets found in results."
    
    return "No Google result found."




st.set_page_config(page_title="Groq RAG Chatbot", layout="centered")
st.title("💬 Groq RAG Chatbot")
st.caption("Upload a PDF/Image or Use Camera to Chat Intelligently")


# Initialize session states for chat management
if "all_chats" not in st.session_state:
    st.session_state.all_chats = {}

if "current_chat_title" not in st.session_state:
    st.session_state.current_chat_title = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {"role": "system", "content": "You are a helpful assistant. Use uploaded documents/images to answer user queries."}
    ]



# --- Chat + Upload side by side layout ---
col1, col2 = st.columns([0.1,0.4])  # Adjusted slightly for better spacing

# Upload section using expander instead of popover
with col1:
    with st.expander("➕",expanded=False):
        upload_choice = st.radio(
            "Choose upload method:",
            ["📄 Upload PDF", "🖼 Upload Image", "📷 Use Camera"],
            horizontal=False
        )
        file = image_file = camera_input = None

        if upload_choice == "📄 Upload PDF":
            file = st.file_uploader("Upload a PDF", type=["pdf"])
        elif upload_choice == "🖼 Upload Image":
            image_file = st.file_uploader("Upload an Image", type=["png", "jpg", "jpeg"])
        elif upload_choice == "📷 Use Camera":
            camera_input = st.camera_input("Take a Photo")


# Document processing
context_text = ""

if file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file.read())
        pdf_path = tmp.name

    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = splitter.split_documents(pages)

    # Use embeddings (note: this uses OpenAIEmbeddings — switch to HuggingFace if needed)
    #embeddings = OpenAIEmbeddings()
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.from_documents(docs, embeddings)

    context_text = "\n\n".join([doc.page_content for doc in db.similarity_search("summary", k=2)])
    st.success("✅ PDF processed successfully!")

elif image_file:
    image = Image.open(image_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)
    context_text = "Image uploaded by the user. Interpret the image or infer from its contents."  # Could later use OCR here.

elif camera_input:
    image = Image.open(camera_input)
    st.image(image, caption="Captured Image", use_column_width=True)
    context_text = "Image captured by camera. Interpret as needed."  # Could later use OCR or object detection.

# Chat input
user_input = st.chat_input("Ask a question or chat here...")

if user_input:
    if st.session_state.current_chat_title is None:
        new_title = user_input.strip() 
        st.session_state.current_chat_title = new_title
        st.session_state.all_chats[new_title] = st.session_state.chat_history.copy()

    st.session_state.chat_history.append({"role": "user", "content": user_input})

    context = f"Context:\n{context_text}\n\n" if context_text else ""
    full_prompt = f"{context}Question: {user_input}"

    response = client.chat.completions.create(
        model="llama3-8b-8192",
        messages=st.session_state.chat_history + [{"role": "user", "content": full_prompt}],
        temperature=0.3
    )
    bot_reply = response.choices[0].message.content.strip()

    search_triggers = [
    "search",
    "who is", "who won", "who are", "who was",
    "find", "find out",
    "tell me about", "give me info about",
    "latest news", "breaking news", "recent news",
    "weather", "forecast", "temperature in", "weather in",
    "current price of", "stock price", "live score",
    "top trending", "top 10", "popular now", "most searched",
    "define", "definition of", "what is the meaning of",
    "lookup", "look up",
    "CEO of", "founder of", "head of",
    "release date of", "when will", "launch date of",
    "current time in", "local time in",
    "how many people", "how much is", "how old is",
    "real-time", "live", "today", "now",
    "openai news", "ai updates", "tech news"
           ]
    is_weak = (
        bot_reply.lower() in ["i don't know", "not sure", "cannot help with that"]
        or "i am not aware" in bot_reply.lower()
        or len(bot_reply.strip()) < 20
    )
    user_wants_search = any(keyword in user_input.lower() for keyword in search_triggers)

    if is_weak or user_wants_search:
        st.info("🔍 Performing a web search...")
        search_result = search_google(user_input)
        final_answer = f"🔍 *Google Search Result*:\n{search_result}"
    else:
        final_answer = bot_reply

    # ✅ Always append to history and display
    st.session_state.chat_history.append({"role": "assistant", "content": final_answer})
    st.session_state.all_chats[st.session_state.current_chat_title] = st.session_state.chat_history.copy()

    #st.chat_message("assistant").write(bot_reply)
        #st.markdown(final_answer)

    
# Save only one response (model or Google) to history
#st.session_state.chat_history.append({"role": "assistant", "content": final_answer})
    #trigger_search = any(keyword in user_input.lower() for keyword in ["search", "google", "who is", "what is", "tell me about", "find"])
    #weak_answer = bot_reply.lower() in ["i don't know", "not sure", "cannot help with that"] or len(bot_reply) < 20
    #if trigger_search or weak_answer:
     #   search_result = search_google(user_input)
      #  bot_reply += f"\n\n🔍 *Searched from Google*:\n{search_result}"
#st.session_state.chat_history.append({"role": "assistant", "content": bot_reply})


# Sidebar: list of previous chats
with st.sidebar:
    st.header("🕘 Chat History")
    if st.session_state.all_chats:
        for title in st.session_state.all_chats.keys():
            if st.button(title):
                st.session_state.current_chat_title = title
                st.session_state.chat_history = st.session_state.all_chats[title].copy()
    if st.button("➕ New Chat"):
        st.session_state.chat_history = [
            {"role": "system", "content": "You are a helpful assistant. Use uploaded documents/images to answer user queries."}
        ]
        st.session_state.current_chat_title = None

if st.session_state.current_chat_title:
    for msg in st.session_state.chat_history[1:]:  # skip system msg
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
