"""
Generic RAG Agent using LangGraph
Supports multiple LLM providers (OpenAI, Anthropic) and configurable document retrieval.
"""

from dotenv import load_dotenv
import os
from pathlib import Path
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, ToolMessage
from operator import add as add_messages
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.tools import tool

# Load environment variables
load_dotenv()

class RAGAgentConfig:
    """Configuration for the RAG Agent"""

    def __init__(self):
        # LLM Configuration
        self.llm_provider = os.getenv("LLM_PROVIDER", "openai").lower()
        self.llm_model = os.getenv("LLM_MODEL", "gpt-4o")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

        # RAG Configuration
        self.chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "200"))
        self.retrieval_k = int(os.getenv("RETRIEVAL_K", "5"))

        # Directory Configuration
        self.documents_dir = os.getenv("DOCUMENTS_DIR", "documents")
        self.vectorstore_dir = os.getenv("VECTORSTORE_DIR", "vectorstore")
        self.collection_name = os.getenv("COLLECTION_NAME", "my_documents")

    def get_llm(self):
        """Initialize and return the LLM based on provider"""
        if self.llm_provider == "openai":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model=self.llm_model, temperature=0)
        elif self.llm_provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model=self.llm_model, temperature=0)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.llm_provider}")

    def get_embeddings(self):
        """Initialize and return the embeddings model"""
        # Note: Currently using OpenAI embeddings as default
        # You can extend this to support other embedding providers
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=self.embedding_model)


class RAGAgent:
    """Generic RAG Agent with document retrieval capabilities"""

    def __init__(self, config: RAGAgentConfig):
        self.config = config
        self.llm = config.get_llm()
        self.embeddings = config.get_embeddings()
        self.vectorstore = None
        self.retriever = None
        self.agent = None
        self.available_documents = []  # Track available document names
        self.selected_documents = None  # None means all documents

    def load_documents(self):
        """Load all PDF documents from the documents directory"""
        documents_path = Path(self.config.documents_dir)

        if not documents_path.exists():
            raise FileNotFoundError(f"Documents directory not found: {documents_path}")

        pdf_files = list(documents_path.glob("*.pdf"))

        if not pdf_files:
            raise FileNotFoundError(f"No PDF files found in {documents_path}")

        print(f"\nFound {len(pdf_files)} PDF file(s) to process:")
        for pdf_file in pdf_files:
            print(f"  - {pdf_file.name}")

        all_pages = []
        for pdf_file in pdf_files:
            print(f"\nLoading: {pdf_file.name}...")
            loader = PyPDFLoader(str(pdf_file))
            pages = loader.load()

            # Add source document name to metadata
            for page in pages:
                page.metadata['source_document'] = pdf_file.name

            all_pages.extend(pages)
            self.available_documents.append(pdf_file.name)
            print(f"  Loaded {len(pages)} pages")

        print(f"\nTotal pages loaded: {len(all_pages)}")
        return all_pages

    def setup_vectorstore(self, force_rebuild=False):
        """Setup the vector store with document embeddings"""
        vectorstore_path = Path(self.config.vectorstore_dir)

        # Check if vectorstore already exists
        if vectorstore_path.exists() and not force_rebuild:
            print("\nLoading existing vector store...")
            self.vectorstore = Chroma(
                persist_directory=str(vectorstore_path),
                embedding_function=self.embeddings,
                collection_name=self.config.collection_name
            )
            print("Vector store loaded successfully!")
        else:
            print("\nBuilding new vector store...")

            # Load and split documents
            pages = self.load_documents()

            # Split documents into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap
            )
            pages_split = text_splitter.split_documents(pages)
            print(f"Created {len(pages_split)} text chunks")

            # Create vector store
            if not vectorstore_path.exists():
                vectorstore_path.mkdir(parents=True, exist_ok=True)

            self.vectorstore = Chroma.from_documents(
                documents=pages_split,
                embedding=self.embeddings,
                persist_directory=str(vectorstore_path),
                collection_name=self.config.collection_name
            )
            print("Vector store created successfully!")

        # Get available documents from vectorstore
        if not self.available_documents:
            # Load from existing vectorstore
            documents_path = Path(self.config.documents_dir)
            self.available_documents = [f.name for f in documents_path.glob("*.pdf")]

        # Setup retriever
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.config.retrieval_k}
        )

    def set_document_filter(self, document_names=None):
        """Set which documents to search. None means search all documents."""
        self.selected_documents = document_names

    def create_retriever_tool(self):
        """Create the retriever tool for the agent"""
        retriever = self.retriever
        agent_instance = self  # Capture self for closure

        @tool
        def document_retriever(query: str) -> str:
            """
            Search and retrieve relevant information from the loaded documents.
            Use this tool to answer questions based on the document knowledge base.
            """
            docs = retriever.invoke(query)

            if not docs:
                return "No relevant information found in the documents."

            # Filter by selected documents if specified
            if agent_instance.selected_documents:
                docs = [doc for doc in docs if doc.metadata.get('source_document') in agent_instance.selected_documents]

            if not docs:
                return f"No relevant information found in the selected documents: {', '.join(agent_instance.selected_documents)}"

            results = []
            for i, doc in enumerate(docs, 1):
                source = doc.metadata.get('source_document', 'Unknown')
                results.append(f"[From: {source}]\n{doc.page_content}")

            return "\n\n".join(results)

        return document_retriever

    def build_agent(self):
        """Build the LangGraph agent"""

        # Create tools
        retriever_tool = self.create_retriever_tool()
        tools = [retriever_tool]
        tools_dict = {t.name: t for t in tools}

        # Bind tools to LLM
        llm_with_tools = self.llm.bind_tools(tools)

        # Define agent state
        class AgentState(TypedDict):
            messages: Annotated[Sequence[BaseMessage], add_messages]

        # System prompt
        system_prompt = """
You are an intelligent AI assistant that answers questions based on the documents loaded into your knowledge base.
Use the document_retriever tool to search for relevant information when answering questions.
Always cite specific parts of the documents in your answers.
If you need to look up information before answering, use the tool multiple times if necessary.
Be helpful, accurate, and concise in your responses.
"""

        # Define node functions
        def call_llm(state: AgentState) -> AgentState:
            """Call the LLM with the current state"""
            messages = list(state['messages'])
            messages = [SystemMessage(content=system_prompt)] + messages
            message = llm_with_tools.invoke(messages)
            return {'messages': [message]}

        def take_action(state: AgentState) -> AgentState:
            """Execute tool calls from the LLM's response"""
            tool_calls = state['messages'][-1].tool_calls
            results = []

            for t in tool_calls:
                print(f"\nCalling tool: {t['name']}")
                print(f"Query: {t['args'].get('query', 'No query provided')}")

                if t['name'] not in tools_dict:
                    result = f"Error: Tool '{t['name']}' not found."
                else:
                    result = tools_dict[t['name']].invoke(t['args'])
                    print(f"Retrieved {len(str(result))} characters")

                results.append(
                    ToolMessage(
                        tool_call_id=t['id'],
                        name=t['name'],
                        content=str(result)
                    )
                )

            return {'messages': results}

        def should_continue(state: AgentState):
            """Check if the last message contains tool calls"""
            last_message = state['messages'][-1]
            return hasattr(last_message, 'tool_calls') and len(last_message.tool_calls) > 0

        # Build the graph
        graph = StateGraph(AgentState)
        graph.add_node("llm", call_llm)
        graph.add_node("action", take_action)

        graph.add_conditional_edges(
            "llm",
            should_continue,
            {True: "action", False: END}
        )
        graph.add_edge("action", "llm")
        graph.set_entry_point("llm")

        self.agent = graph.compile()
        print("\nRAG Agent ready!")

    def query(self, question: str) -> str:
        """Query the agent with a question"""
        if not self.agent:
            raise RuntimeError("Agent not initialized. Call build_agent() first.")

        messages = [HumanMessage(content=question)]
        result = self.agent.invoke({"messages": messages})
        return result['messages'][-1].content


def initialize_agent(force_rebuild=False):
    """Initialize and return a RAG agent"""
    config = RAGAgentConfig()
    agent = RAGAgent(config)
    agent.setup_vectorstore(force_rebuild=force_rebuild)
    agent.build_agent()
    return agent


if __name__ == "__main__":
    # Simple test
    agent = initialize_agent()

    print("\n" + "="*60)
    print("RAG Agent Initialized - Simple Test")
    print("="*60)

    response = agent.query("What information is available in the documents?")
    print("\nResponse:")
    print(response)
