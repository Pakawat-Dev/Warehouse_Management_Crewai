import streamlit as st
import os
import tempfile
import gc
import base64
import time
from typing import Optional

from crewai import Agent, Crew, Process, Task, LLM
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from crewai.tools import BaseTool
from pydantic import BaseModel, Field
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

class DocumentSearchTool:
    """Simple document search tool using LangChain and FAISS"""
    
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.vectorstore = self._create_vectorstore()
    
    def _create_vectorstore(self):
        """Create FAISS vectorstore from PDF"""
        # Load PDF
        loader = PyPDFLoader(self.file_path)
        documents = loader.load()
        
        # Split text
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(documents)
        
        # Create embeddings and vectorstore
        embeddings = OpenAIEmbeddings()
        vectorstore = FAISS.from_documents(splits, embeddings)
        
        return vectorstore
    
    def search(self, query: str, k: int = 5) -> str:
        """Search for relevant documents"""
        docs = self.vectorstore.similarity_search(query, k=k)
        return "\n\n".join([doc.page_content for doc in docs])

@st.cache_resource
def load_llm():
    """Load OpenAI LLM"""
    return LLM(
        model="gpt-4.1-mini",
        api_key=os.getenv("OPENAI_API_KEY")
    )

class PDFSearchInput(BaseModel):
    query: str = Field(description="Search query for the PDF document")

class WebSearchInput(BaseModel):
    query: str = Field(description="Search query for web search")

class WebSearchTool(BaseTool):
    name: str = "web_search"
    description: str = "Search the web for information"
    args_schema: type[BaseModel] = WebSearchInput
    
    def _run(self, query: str) -> str:
        try:
            url = f"https://duckduckgo.com/html/?q={query}"
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
            response = requests.get(url, headers=headers, timeout=10)
            soup = BeautifulSoup(response.content, 'html.parser')
            results = soup.find_all('a', class_='result__a')
            
            search_results = []
            for result in results[:3]:
                title = result.get_text()
                link = result.get('href')
                if title and link:
                    search_results.append(f"Title: {title}\nLink: {link}")
            
            return "\n\n".join(search_results) if search_results else "No results found"
        except Exception as e:
            return f"Search error: {str(e)}"

class PDFSearchTool(BaseTool):
    name: str = "pdf_search"
    description: str = "Search the uploaded PDF document for relevant information"
    args_schema: type[BaseModel] = PDFSearchInput
    pdf_tool: Optional[DocumentSearchTool] = None
    
    def _run(self, query: str) -> str:
        try:
            if self.pdf_tool:
                results = self.pdf_tool.search(query)
                return f"PDF Search Results:\n{results}"
            return "No PDF document available"
        except Exception as e:
            return f"Error searching PDF: {str(e)}"

def create_agents_and_tasks(pdf_tool: Optional[DocumentSearchTool]):
    """Creates a Crew with PDF tool and web search tool"""
    
    # Create tools
    tools = []
    
    # Add PDF search tool if available
    if pdf_tool:
        pdf_search_tool = PDFSearchTool()
        pdf_search_tool.pdf_tool = pdf_tool
        tools.append(pdf_search_tool)
    
    # Add web search tool
    tools.append(WebSearchTool())
    
    inventory_specialist = Agent(
        role="Warehouse Inventory Specialist",
        goal=(
            "Analyze inventory data and warehouse documentation to provide accurate "
            "information about stock levels, product locations, and inventory management "
            "for the query: {query}."
        ),
        backstory=(
            "You're an experienced warehouse inventory specialist with 10+ years managing "
            "stock levels, tracking product movements, and optimizing storage layouts. "
            "You excel at interpreting warehouse management systems and documentation."
        ),
        verbose=True,
        tools=tools,
        llm=load_llm()
    )

    operations_manager = Agent(
        role="Warehouse Operations Manager",
        goal=(
            "Provide strategic warehouse management insights and operational recommendations "
            "based on gathered information for the query: {query}."
        ),
        backstory=(
            "You're a seasoned warehouse operations manager with expertise in logistics, "
            "process optimization, and team coordination. You transform operational data "
            "into actionable insights for efficient warehouse management."
        ),
        verbose=True,
        llm=load_llm()
    )

    data_analysis_task = Task(
        description=(
            "Analyze warehouse documentation and search for relevant inventory data "
            "to answer: {query}. Focus on stock levels, product locations, and "
            "warehouse processes. Use PDF search first, then web search if needed."
        ),
        expected_output="Detailed warehouse data analysis with inventory insights",
        agent=inventory_specialist
    )

    management_task = Task(
        description=(
            "Based on the inventory analysis, provide warehouse management recommendations "
            "and operational insights for: {query}. Focus on process optimization, "
            "efficiency improvements, and best practices."
        ),
        expected_output=(
            "Comprehensive warehouse management response with actionable recommendations. "
            "If insufficient data is available, provide general warehouse best practices."
        ),
        agent=operations_manager
    )

    crew = Crew(
        agents=[inventory_specialist, operations_manager],
        tasks=[data_analysis_task, management_task],
        process=Process.sequential,
        verbose=True
    )
    
    return crew

# ===========================
#   Streamlit UI Functions
# ===========================
def reset_chat():
    """Reset chat history and trigger garbage collection"""
    st.session_state.messages = []
    gc.collect()

def display_pdf(file_bytes: bytes, file_name: str):
    """Display uploaded PDF in an iframe"""
    base64_pdf = base64.b64encode(file_bytes).decode("utf-8")
    pdf_display = f"""
    <iframe 
        src="data:application/pdf;base64,{base64_pdf}" 
        width="100%" 
        height="600px" 
        type="application/pdf"
    >
    </iframe>
    """
    st.markdown(f"### Preview of {file_name}")
    st.markdown(pdf_display, unsafe_allow_html=True)

def check_api_keys():
    """Check if required API keys are available"""
    openai_key = os.getenv("OPENAI_API_KEY")
    
    if not openai_key:
        st.error("Missing API key: OPENAI_API_KEY")
        st.info("Please add OPENAI_API_KEY to your .env file or environment variables.")
        return False
    return True

# ===========================
#   Session State Setup
# ===========================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_tool" not in st.session_state:
    st.session_state.pdf_tool = None

if "crew" not in st.session_state:
    st.session_state.crew = None

# ===========================
#   Main App
# ===========================
st.set_page_config(
    page_title="Agentic RAG Chat",
    page_icon="🤖",
    layout="wide"
)

# Check API keys first
if not check_api_keys():
    st.stop()

# Sidebar for PDF upload
with st.sidebar:
    st.header("📄 Upload PDF Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file is not None:
        if st.session_state.pdf_tool is None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_file.write(uploaded_file.getvalue())
                temp_file_path = temp_file.name

            with st.spinner("🔍 Indexing PDF... Please wait..."):
                try:
                    st.session_state.pdf_tool = DocumentSearchTool(temp_file_path)
                    st.success("✅ PDF indexed successfully!")
                except Exception as e:
                    st.error(f"Error indexing PDF: {str(e)}")
                finally:
                    # Clean up temp file
                    if os.path.exists(temp_file_path):
                        os.unlink(temp_file_path)

        # Display PDF preview
        with st.expander("📖 PDF Preview", expanded=False):
            display_pdf(uploaded_file.getvalue(), uploaded_file.name)

    st.button("🗑️ Clear Chat", on_click=reset_chat)
    
    # Show available tools
    st.subheader("🛠️ Available Tools")
    if st.session_state.pdf_tool:
        st.success("✅ PDF Search")
    else:
        st.info("📄 Upload PDF to enable search")
    
    st.success("✅ Web Search")

# Main chat interface
st.title("🤖 Agentic RAG Assistant")
st.markdown("Ask questions about your uploaded PDF or general topics!")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question..."):
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        try:
            # Create crew if not exists
            if st.session_state.crew is None:
                with st.spinner("🔧 Setting up AI agents..."):
                    st.session_state.crew = create_agents_and_tasks(st.session_state.pdf_tool)
            
            # Get response from crew
            with st.spinner("🤔 Thinking..."):
                inputs = {"query": prompt}
                result = st.session_state.crew.kickoff(inputs=inputs)
                response = result.raw if hasattr(result, 'raw') else str(result)
            
            # Simulate typing effect
            full_response = ""
            words = response.split()
            for i, word in enumerate(words):
                full_response += word + " "
                message_placeholder.markdown(full_response + "▌")
                time.sleep(0.05)  # Typing speed
            
            # Final response without cursor
            message_placeholder.markdown(response)
            
            # Save to chat history
            st.session_state.messages.append({"role": "assistant", "content": response})
            
        except Exception as e:
            error_msg = f"Sorry, I encountered an error: {str(e)}"
            message_placeholder.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Footer
st.markdown("---")
st.markdown(
    "💡 **Tip**: Upload a PDF to search within your document, or ask general questions for web search!"
)