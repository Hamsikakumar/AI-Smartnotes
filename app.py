import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# --- GLOBAL API KEY SETUP (CRITICAL FIX) ---
load_dotenv() 
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Check the key. If found, set it in the environment for all Google clients to find automatically.
if GEMINI_API_KEY:
    os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY
else:
    st.error("ERROR: GEMINI_API_KEY not found. Please check your .env file.")

# 1. Extract Text
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            # Handle potential None returns from extract_text()
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return text

# 2. Split Text
def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    chunks = text_splitter.split_text(text)
    return chunks

# 3. Create Vector Store (The "Memory")
def get_vector_store(text_chunks):
    # Check for the key globally
    if not os.getenv("GEMINI_API_KEY"):
        st.error("Cannot create Vector Store: API Key is missing.")
        return

    # Rely on os.environ being set (no need to pass api_key explicitly now)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    
    # Build and save the database
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")
    st.session_state.is_processed = True # Set a state flag

# --- CHATBOT LOGIC (Next Step) ---
def get_conversational_chain():
    if not os.getenv("GEMINI_API_KEY"):
        # This should ideally not happen if the check at the start passed
        st.error("Cannot initialize model: API Key is missing.")
        return None
        
    # Template guides the AI on how to behave
    prompt_template = """
    You are an expert notes assistant. Answer the user's question accurately and concisely 
    based ONLY on the provided context. If the answer is not found in the context, 
    kindly state, "I could not find that information in your notes."
    
    Context:
    {context}
    
    Question: 
    {question}
    
    Answer:
    """
    
    # Initialize the Chat Model (Relying on os.environ for the key)
    model = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash", 
        temperature=0.3 # Use low temperature for factual retrieval
    )

    # Use LangChain's structure to handle the prompt and model interaction
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    
    return chain

# --- MAIN PAGE UI ---
def main():
    # Initialize session state for memory
    if 'is_processed' not in st.session_state:
        st.session_state.is_processed = False
    if 'conversation_chain' not in st.session_state:
        st.session_state.conversation_chain = None

    st.set_page_config(page_title="Smart Note Summarizer", page_icon="📝")
    st.header("Smart Note Summarizer 📝")
    
    # User Input Field (Chat)
    user_question = st.text_input("Ask a question about your notes:")
    if user_question and st.session_state.is_processed:
        # We handle the chat logic in a dedicated function
        handle_userinput(user_question)

    with st.sidebar:
        st.title("Your Documents")
        pdf_docs = st.file_uploader("Upload your PDFs here", accept_multiple_files=True, type=['pdf'])
        
        if st.button("Process"):
            if pdf_docs:
                # Check for key before processing
                if not os.getenv("GEMINI_API_KEY"):
                    st.error("API Key is missing. Cannot process documents.")
                    return
                
                with st.spinner("Processing..."):
                    # Step 1: Get Text
                    raw_text = get_pdf_text(pdf_docs)
                    
                    # Step 2: Get Chunks
                    text_chunks = get_text_chunks(raw_text)
                    
                    # Step 3: Create Vector Store
                    get_vector_store(text_chunks)
                    
                    # Create the chain only after vector store is ready
                    st.session_state.conversation_chain = get_conversational_chain()
                    
                    if st.session_state.conversation_chain:
                        st.success("Notes ready for analysis!")
                    else:
                        st.error("Failed to initialize the conversation chain.")
            else:
                st.warning("Please upload a PDF first.")
        
        if st.session_state.is_processed:
            st.success("✅ Notes Processed!")

# --- CHAT HANDLER ---
def handle_userinput(user_question):
    if not os.getenv("GEMINI_API_KEY"):
        st.error("Cannot query: API Key not set.")
        return

    # 1. Load the vector store index (Relying on os.environ for the key)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    # The 'allow_dangerous_deserialization' is necessary for loading
    vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True) 

    # 2. Search for the most relevant documents (chunks)
    docs = vector_store.similarity_search(user_question)

    # 3. Pass the relevant documents to the Chain
    # The chain bundles the question and the context (relevant docs)
    response = st.session_state.conversation_chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)

    # 4. Display the AI's Answer
    st.subheader("Assistant Answer")
    st.write(response["output_text"])

if __name__ == "__main__":
    main()