# RAG Agent - Generic Document Question Answering System

A production-ready Retrieval-Augmented Generation (RAG) agent built with LangGraph that can answer questions about your PDF documents using advanced language models and vector search.

## Features

- **Multi-Provider Support**: Works with both OpenAI and Anthropic LLMs
- **Automatic Document Processing**: Loads and indexes all PDFs in the documents folder
- **Vector Search**: Uses ChromaDB for efficient semantic search
- **Multiple Chat Interfaces**:
  - 🌐 **Chainlit Web UI** - Beautiful browser-based chat interface (Recommended)
  - 💻 **Terminal UI** - Rich command-line interface with markdown support
- **Configurable**: Easy configuration through environment variables
- **Persistent Vector Store**: Build once, query many times

## Quick Start

### 1. Installation

```bash
# Clone or navigate to the project directory
cd generic_rag_agent

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Create a `.env` file from the example:

```bash
cp .env.example .env
```

Edit `.env` and configure your settings:

**For OpenAI:**
```env
OPENAI_API_KEY=your_openai_api_key_here
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o
EMBEDDING_MODEL=text-embedding-3-small
```

**For Anthropic (Claude):**
```env
ANTHROPIC_API_KEY=your_anthropic_api_key_here
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-4-5-20250929
EMBEDDING_MODEL=text-embedding-3-small
```

**Generate Chainlit Authentication Secret:**

If you plan to use authentication (optional), generate a secret:

```bash
chainlit create-secret
```

Copy the generated secret and add it to your `.env` file:

```env
CHAINLIT_AUTH_SECRET=your_generated_secret_here
```

**Note:** Authentication is currently disabled by default in `app.py`. To enable it, uncomment the `@cl.password_auth_callback` section in the code.

### 3. Add Your Documents

Place your PDF files in the `documents/` folder:

```bash
# Example
cp your-document.pdf documents/
```

### 4. Run the Chat Interface

**Option A: Chainlit Web Interface (Recommended)**

```bash
chainlit run app.py -w
```

Then open your browser to `http://localhost:8000`

**Option B: Terminal Interface**

```bash
python chat.py
```

## Usage

### Chainlit Web Interface

The Chainlit web interface provides:
- Clean, modern chat UI in your browser
- Markdown rendering for formatted responses
- Conversation history
- Easy copy/paste functionality
- Mobile-friendly design
- Document upload via `/upload` command
- Document selection dropdown in Settings

**Uploading Documents:**
1. Type `/upload` in the chat
2. Select one or more PDF files when prompted
3. Wait for the vector store to rebuild
4. Start asking questions about your new documents

**Switching Between Documents:**
1. Click the Settings icon (⚙️) in the top right
2. Select specific documents or "All Documents"
3. The filter applies instantly without rebuilding the vector store

Simply type your questions and get instant answers!

### Terminal Interface Commands

When using the terminal interface (`chat.py`):
- Type your question and press Enter to get answers from your documents
- `/help` - Show available commands
- `/clear` - Clear the screen
- `/rebuild` - Rebuild the vector store (use after adding new documents)
- `/exit` or `/quit` - Exit the chat

### Example Questions

```
What are the main topics covered in the documents?

Can you summarize the key findings?

What does the document say about [specific topic]?

Compare and contrast [topic A] and [topic B]
```

## Project Structure

```
generic_rag_agent/
├── app.py               # Chainlit web interface (main entry point)
├── chat.py              # Terminal chat interface (alternative)
├── rag_agent.py         # Core RAG agent implementation
├── requirements.txt     # Python dependencies
├── .env.example         # Example environment configuration
├── .env                 # Your actual configuration (create this)
├── .chainlit            # Chainlit configuration
├── chainlit.md          # Chainlit welcome message
├── .gitignore          # Git ignore rules
├── documents/           # Place your PDF files here
├── vectorstore/         # Vector database (auto-created)
└── README.md           # This file
```

## Configuration Options

Edit `.env` to customize these settings:

### LLM Configuration
- `LLM_PROVIDER`: Choose `openai` or `anthropic`
- `LLM_MODEL`: The specific model to use
  - OpenAI: `gpt-4o`, `gpt-4-turbo`, `gpt-3.5-turbo`
  - Anthropic: `claude-sonnet-4-5-20250929`, `claude-opus-4-5-20251101`
- `EMBEDDING_MODEL`: Model for document embeddings (currently OpenAI)

### RAG Configuration
- `CHUNK_SIZE`: Size of text chunks (default: 1000)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 200)
- `RETRIEVAL_K`: Number of relevant chunks to retrieve (default: 5)

### Directory Configuration
- `DOCUMENTS_DIR`: Where to find PDF files (default: documents)
- `VECTORSTORE_DIR`: Where to store the vector database (default: vectorstore)
- `COLLECTION_NAME`: Name for the vector collection (default: my_documents)

## How It Works

1. **Document Loading**: The agent scans the `documents/` folder for PDF files
2. **Text Splitting**: Documents are split into manageable chunks
3. **Embedding**: Each chunk is converted to a vector embedding
4. **Vector Store**: Embeddings are stored in ChromaDB for fast retrieval
5. **Question Processing**: When you ask a question:
   - Your question is embedded
   - Similar document chunks are retrieved
   - The LLM generates an answer based on the retrieved context
   - Citations are included in the response

## Troubleshooting

### Vector Store Issues

If you encounter issues with the vector store, rebuild it:
```bash
# In the chat interface
/rebuild

# Or delete and restart
rm -rf vectorstore/
python chat.py
```

### API Key Errors

Make sure your `.env` file has the correct API key:
```bash
# Check your .env file exists
ls -la .env

# Verify the key is set (don't expose the actual key)
grep API_KEY .env
```

### Module Not Found

Install all dependencies:
```bash
pip install -r requirements.txt
```

## Adding New Documents

1. Add PDF files to the `documents/` folder
2. Rebuild the vector store:
   - **Chainlit**: Restart the server (Ctrl+C and run `chainlit run app.py -w` again)
   - **Terminal**: Run `/rebuild` command in the chat
3. Start asking questions about the new content

## Advanced Usage

### Programmatic Usage

You can also use the RAG agent in your own Python scripts:

```python
from rag_agent import initialize_agent

# Initialize the agent
agent = initialize_agent()

# Query the agent
response = agent.query("What are the main topics?")
print(response)
```

### Custom Configuration

Create custom configurations programmatically:

```python
from rag_agent import RAGAgentConfig, RAGAgent

config = RAGAgentConfig()
config.chunk_size = 500
config.retrieval_k = 10

agent = RAGAgent(config)
agent.setup_vectorstore()
agent.build_agent()
```

## Performance Tips

- **Chunk Size**: Smaller chunks (500-800) for precise answers, larger chunks (1000-1500) for more context
- **Retrieval K**: Increase for comprehensive answers, decrease for faster responses
- **Vector Store**: Rebuild only when adding new documents; otherwise, the stored embeddings are reused

## License

This project is provided as-is for educational and commercial use.

## Support

For issues or questions:
1. Check this README first
2. Verify your `.env` configuration
3. Ensure all dependencies are installed
4. Try rebuilding the vector store

## Contributing

Feel free to modify and extend this RAG agent for your specific needs!
