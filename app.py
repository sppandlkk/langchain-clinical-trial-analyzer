import os
import json
import argparse
from dotenv import load_dotenv
#from typing import Dict
from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain


# Import modules for both providers
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# Load environment variables from .env file
load_dotenv()

# --- 1. Define your desired output structure using Pydantic ---
class ClinicalTrialSummary(BaseModel):
    trial_title: str = Field(description="The full title of the clinical trial.")
    drug_or_treatment: str = Field(description="The name of the drug or treatment being tested.")
    trial_phase: str = Field(description="The clinical trial phase (e.g., Phase I, Phase II, Phase III).")
    number_of_participants: int = Field(description="The total number of participants in the trial.")
    key_findings: str = Field(description="A concise summary of the key findings or primary outcomes.")


### 2. Initialize LLMs and Embeddings Models

# Updated get_llm() function
def get_llm():
    """Initializes and returns the correct LLM based on the .env file."""
    provider = os.getenv("LLM_PROVIDER")
    if not provider:
        raise ValueError("LLM_PROVIDER not set in .env file.")

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set for OpenAI provider.")
        return ChatOpenAI(api_key=api_key, temperature=0, model_name="gpt-3.5-turbo")

    elif provider == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not set for Gemini provider.")
        # Change the model name here to use gemini-1.5-flash
        return ChatGoogleGenerativeAI(api_key=api_key, model="gemini-1.5-flash", convert_system_message_to_human=True)
    
    else:
        raise ValueError(f"Unknown LLM provider: {provider}. Please use 'openai' or 'gemini'.")

def get_embeddings_model(model_name: str):
    """Initializes and returns the specified embeddings model."""
    if model_name == "openai":
        return OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"))
    elif model_name == "gemini":
        return GoogleGenerativeAIEmbeddings(api_key=os.getenv("GOOGLE_API_KEY"), model="models/embedding-001")
    else:
        raise ValueError(f"Unknown embeddings model: {model_name}. Please use 'openai' or 'gemini'.")


### 3. Build LangChain Chains

def build_chains(file_path: str, embeddings_model_name: str):
    """
    Loads document, builds vector store, and creates two LangChain chains.
    It now accepts a parameter to specify the embeddings model.
    """
    llm = get_llm()

    # Load and split the document
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    docs = text_splitter.split_documents(pages)

    # A. Summarization Chain (Structured Data Extraction)
    parser = PydanticOutputParser(pydantic_object=ClinicalTrialSummary)
    summary_prompt = PromptTemplate(
        template="""Based on the provided clinical trial report, extract and output a structured summary.
        Ensure the output format strictly follows these instructions:
        {format_instructions}
        Document content:
        {document}""",
        input_variables=["document"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    summary_chain = summary_prompt | llm

    # B. Conversational Retrieval Chain (Q&A)
    embeddings = get_embeddings_model(embeddings_model_name)
    vector_store = FAISS.from_documents(docs, embeddings)
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(),
        return_source_documents=True
    )
    return summary_chain, qa_chain, docs


### 4. Main Function to Run the Application

def main():
    """Main function to run the application logic with command-line arguments."""
    parser = argparse.ArgumentParser(description="Analyze a clinical trial report using LangChain.")
    
    parser.add_argument(
        "--source", 
        type=str,
        required=True,
        help="Path to the PDF file to be analyzed (e.g., data/report.pdf)"
    )
    
    parser.add_argument(
        "--embeddings-model",
        type=str,
        default="gemini",
        choices=["openai", "gemini"],
        help="The embeddings model provider to use (default: openai)"
    )
    
    args = parser.parse_args()
    file_path = args.source
    embeddings_model_name = args.embeddings_model
    
    if not os.path.exists(file_path):
        print(f"Error: The document {file_path} was not found. Please check the file path.")
        return

    print("--- Step 1: Loading document and generating report summary ---")
    summary_chain, qa_chain, docs = build_chains(file_path, embeddings_model_name)
    
    full_text = " ".join([page.page_content for page in docs[:5]])
    summary_response = summary_chain.run(document=full_text)
    
    try:
        summary = PydanticOutputParser(pydantic_object=ClinicalTrialSummary).parse(summary_response)
        print("\n--- Report Summary ---")
        print(json.dumps(summary.dict(), indent=2))
    except Exception as e:
        print(f"\nError: Failed to parse structured output. Raw response:\n{summary_response}")
        print(f"Parsing error: {e}")
        return
        
    print("\n--- Step 2: Summary generated. You can now ask questions about the report. ---")
    chat_history = []
    while True:
        query = input("\nYour question: ")
        if query.lower() == 'exit':
            break
        
        result = qa_chain({"question": query, "chat_history": chat_history})
        print("\nAnswer:", result['answer'])
        chat_history.append((query, result['answer']))

if __name__ == "__main__":
    main()