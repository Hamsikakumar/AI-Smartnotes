import streamlit as st
from PyPDF2 import PdfReader

# --- FUNCTION: Extract Text from PDF ---
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        # Loop through every page in the PDF
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

# --- MAIN PAGE UI ---
def main():
    st.set_page_config(page_title="Smart Note Summarizer", page_icon="📝")
    st.header("Smart Note Summarizer 📝")

    # Create a Sidebar for uploading
    with st.sidebar:
        st.title("Your Documents")
        pdf_docs = st.file_uploader(
            "Upload your PDFs here", 
            accept_multiple_files=True, 
            type=['pdf'] # Only allow .pdf files
        )
        
        if st.button("Process PDFs"):
            if pdf_docs:
                with st.spinner("Extracting text..."):
                    # 1. Extract the text
                    raw_text = get_pdf_text(pdf_docs)
                    
                    # 2. Show us the result (Debugging step)
                    st.success("Done!")
                    st.subheader("Extracted Text Preview:")
                    st.write(raw_text[:1000]) # Show first 1000 characters
            else:
                st.warning("Please upload a PDF first.")

if __name__ == "__main__":
    main()