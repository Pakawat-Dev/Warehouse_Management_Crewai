# Warehouse Agent - Agentic RAG Assistant

An intelligent warehouse management assistant powered by CrewAI agents that combines PDF document analysis with web search capabilities to provide comprehensive warehouse operations insights.

## Features

- **PDF Document Analysis**: Upload and search through warehouse documentation using FAISS vector search
- **Web Search Integration**: Access real-time information from the web using DuckDuckGo
- **Dual AI Agents**: 
  - Warehouse Inventory Specialist for data analysis
  - Warehouse Operations Manager for strategic insights
- **Interactive Chat Interface**: Streamlit-based UI with real-time responses
- **Document Preview**: Built-in PDF viewer for uploaded documents

## Prerequisites

- Python 3.8+
- OpenAI API key

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd crewai_agents
```

2. Install dependencies:
```bash
pip install streamlit crewai langchain-community langchain-openai faiss-cpu pydantic requests beautifulsoup4 python-dotenv pypdf
```

3. Set up environment variables:
Create a `.env` file in the project root:
```env
OPENAI_API_KEY=your_openai_api_key_here
```

## Usage

1. Run the application:
```bash
streamlit run warehouse_agent.py
```

2. Open your browser to `http://localhost:8501`

3. Upload a PDF document (optional) using the sidebar

4. Ask questions about warehouse operations, inventory management, or general topics

## AI Agents

### Warehouse Inventory Specialist
- **Role**: Analyzes inventory data and warehouse documentation
- **Expertise**: Stock levels, product locations, inventory management
- **Tools**: PDF search, web search

### Warehouse Operations Manager  
- **Role**: Provides strategic insights and operational recommendations
- **Expertise**: Logistics, process optimization, team coordination
- **Output**: Actionable recommendations and best practices

## Architecture

```
warehouse_agent.py
├── DocumentSearchTool (FAISS + OpenAI Embeddings)
├── PDFSearchTool (CrewAI BaseTool)
├── WebSearchTool (DuckDuckGo search)
├── AI Agents (CrewAI)
└── Streamlit UI
```

## Key Components

- **DocumentSearchTool**: Handles PDF processing and vector search using FAISS
- **PDFSearchTool**: CrewAI tool wrapper for PDF document search
- **WebSearchTool**: Web search functionality using DuckDuckGo
- **Agent Creation**: Configures specialized warehouse management agents
- **Streamlit Interface**: User-friendly chat interface with file upload

## Configuration

The application uses GPT-4.1-mini by default. To change the model, modify the `load_llm()` function:

```python
return LLM(
    model="gpt-4",  # Change model here
    api_key=os.getenv("OPENAI_API_KEY")
)
```

## Error Handling

- API key validation on startup
- PDF processing error handling
- Web search timeout protection
- Graceful error messages in chat interface

## Limitations

- Requires OpenAI API key
- PDF processing limited by available memory
- Web search limited to DuckDuckGo results
- No persistent chat history between sessions

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is licensed under the MIT License.
