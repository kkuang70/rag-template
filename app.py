"""
Chainlit Web Interface for RAG Agent
Beautiful web-based chat interface with document upload and management.
"""

import chainlit as cl
from chainlit.input_widget import Select, Slider
import os
from pathlib import Path
from rag_agent import initialize_agent, RAGAgentConfig
import asyncio
from typing import Optional


# Global agent instance
agent = None


@cl.on_chat_start
async def start():
    """Initialize the chat session"""

    # Send welcome message
    await cl.Message(
        content="""# 🤖 Welcome to RAG Agent!

I'm an AI assistant that can answer questions about your documents using advanced retrieval and language models.

## 🚀 Getting Started

1. **📤 Upload Documents**: Click the 📎 paperclip icon to upload PDF files
2. **❓ Ask Questions**: Type any question about your documents
3. **💬 Get Answers**: I'll search and provide detailed answers with citations

## 💡 Tips
- Upload PDFs anytime using the 📎 icon
- Switch between documents using Settings (⚙️)
- Be specific in your questions for better results
- Ask follow-up questions to dive deeper

Let me initialize and load your existing documents...
""",
        author="System"
    ).send()

    # Show loading message
    loading_msg = cl.Message(content="🔄 Loading documents and initializing the agent...", author="System")
    await loading_msg.send()

    try:
        # Initialize the agent
        global agent
        agent = await asyncio.to_thread(initialize_agent)

        # Update loading message
        loading_msg.content = "✅ Agent initialized successfully! You can now ask questions about your documents."
        await loading_msg.update()

        # Store agent in user session
        cl.user_session.set("agent", agent)
        cl.user_session.set("message_history", [])

        # Setup document selection settings
        if agent.available_documents:
            # Create dropdown with "All Documents" option + individual documents
            doc_options = ["🌐 All Documents"] + [f"📄 {doc}" for doc in agent.available_documents]

            settings = await cl.ChatSettings(
                [
                    Select(
                        id="document_filter",
                        label="Select Document to Search",
                        values=doc_options,
                        initial_index=0,
                        description="Switch between documents instantly - no rebuild needed!",
                    )
                ]
            ).send()

            # Show available documents with upload action
            doc_list = "\n".join([f"  • {doc}" for doc in agent.available_documents])

            await cl.Message(
                content=f"**📚 Available documents ({len(agent.available_documents)}):**\n{doc_list}\n\n💡 Currently searching **all documents**. Use Settings (⚙️) to focus on specific documents.\n\n**Want to add more documents?** Type `/upload` in the chat to upload PDFs.",
                author="System"
            ).send()

            # Start with all documents
            agent.set_document_filter(None)

    except FileNotFoundError as e:
        loading_msg.content = f"⚠️ **Error**: {str(e)}\n\nPlease add PDF files to the `documents/` folder and restart the chat."
        await loading_msg.update()

    except Exception as e:
        loading_msg.content = f"❌ **Error initializing agent**: {str(e)}\n\nPlease check your configuration and try again."
        await loading_msg.update()


@cl.on_message
async def main(message: cl.Message):
    """Handle incoming messages and file uploads"""

    # Check if files were uploaded
    if message.elements:
        await handle_file_upload(message.elements)
        return

    # Check for /upload command
    if message.content.strip().lower() == "/upload":
        print("Upload command received")
        files = await cl.AskFileMessage(
            content="📤 **Upload PDF Documents**\n\nSelect one or more PDF files to add to the knowledge base:",
            accept=["application/pdf"],
            max_size_mb=100,
            max_files=10,
            timeout=180
        ).send()

        print(f"Files received: {len(files) if files else 0}")

        if files:
            await handle_file_upload(files)
        else:
            await cl.Message(
                content="❌ No files were uploaded.",
                author="System"
            ).send()
        return

    # Get agent from session
    agent = cl.user_session.get("agent")

    if not agent:
        await cl.Message(
            content="⚠️ Agent not initialized. Please refresh the page and try again.",
            author="System"
        ).send()
        return

    # Show which document(s) are being searched
    if agent.selected_documents:
        search_scope = f"📄 **Searching in:** {', '.join(agent.selected_documents)}"
    else:
        doc_count = len(agent.available_documents) if agent.available_documents else 0
        search_scope = f"🌐 **Searching in:** All documents ({doc_count} total)"

    # Show typing indicator with search scope
    async with cl.Step(name=search_scope) as step:
        step.output = "🔍 Analyzing your question and searching the document knowledge base..."

        try:
            # Query the agent in a separate thread to avoid blocking
            response = await asyncio.to_thread(agent.query, message.content)

            step.output = "✅ Found relevant information and generated response"

        except Exception as e:
            step.output = f"❌ Error: {str(e)}"
            await cl.Message(
                content=f"Sorry, I encountered an error processing your question: {str(e)}",
                author="Assistant"
            ).send()
            return

    # Send the response with footer indicating source
    footer = f"\n\n---\n*{search_scope}*"
    await cl.Message(
        content=response + footer,
        author="Assistant"
    ).send()


async def handle_file_upload(elements):
    """Handle PDF file uploads"""
    from pathlib import Path
    import shutil

    print(f"handle_file_upload called with {len(elements)} element(s)")

    uploaded_files = []
    documents_dir = Path("documents")

    # Ensure documents directory exists
    documents_dir.mkdir(exist_ok=True)

    for element in elements:
        # Check if it's an AskFileResponse (from /upload command) or Element (from drag-drop)
        try:
            # For AskFileResponse objects, check file type by name
            if hasattr(element, 'type'):
                is_pdf = element.type == "application/pdf" or (element.name and element.name.lower().endswith('.pdf'))
            elif hasattr(element, 'mime'):
                is_pdf = element.mime and "pdf" in element.mime.lower()
            else:
                is_pdf = element.name and element.name.lower().endswith('.pdf')

            if is_pdf:
                # Save the uploaded file
                file_name = element.name
                file_path = documents_dir / file_name

                # Copy the uploaded file to documents directory
                shutil.copy(element.path, file_path)
                uploaded_files.append(file_name)
                print(f"Uploaded: {file_name}")
        except Exception as e:
            print(f"Error uploading {element.name if hasattr(element, 'name') else 'file'}: {str(e)}")
            await cl.Message(
                content=f"⚠️ Error uploading {element.name if hasattr(element, 'name') else 'file'}: {str(e)}",
                author="System"
            ).send()

    if uploaded_files:
        files_list = "\n".join([f"  • {f}" for f in uploaded_files])
        await cl.Message(
            content=f"📄 **Uploaded {len(uploaded_files)} document(s):**\n{files_list}\n\n🔄 Rebuilding vector store to include new documents...",
            author="System"
        ).send()

        # Rebuild the vectorstore with new documents
        try:
            global agent
            agent = await asyncio.to_thread(initialize_agent, force_rebuild=True)
            cl.user_session.set("agent", agent)

            # Update settings with new document list
            if agent.available_documents:
                doc_options = ["🌐 All Documents"] + [f"📄 {doc}" for doc in agent.available_documents]

                await cl.ChatSettings(
                    [
                        Select(
                            id="document_filter",
                            label="Select Document to Search",
                            values=doc_options,
                            initial_index=0,
                            description="Switch between documents instantly - no rebuild needed!",
                        )
                    ]
                ).send()

            await cl.Message(
                content=f"✅ **Documents added successfully!**\n\nYou can now ask questions about:\n{files_list}",
                author="System"
            ).send()

        except Exception as e:
            await cl.Message(
                content=f"❌ Error processing uploaded documents: {str(e)}",
                author="System"
            ).send()
    else:
        await cl.Message(
            content="⚠️ Please upload PDF files only.",
            author="System"
        ).send()


@cl.on_settings_update
async def setup_agent_settings(settings):
    """Handle settings updates - dynamically change document filter"""
    agent = cl.user_session.get("agent")

    if agent and "document_filter" in settings:
        selected = settings["document_filter"]

        # Update document filter dynamically - NO REBUILD NEEDED!
        if selected.startswith("🌐"):  # "All Documents"
            agent.set_document_filter(None)
            await cl.Message(
                content="🔄 **Now searching: All documents**",
                author="System"
            ).send()
        else:
            # Remove the emoji prefix "📄 " to get actual filename
            doc_name = selected.replace("📄 ", "")
            agent.set_document_filter([doc_name])
            await cl.Message(
                content=f"🔄 **Now searching: {doc_name}**",
                author="System"
            ).send()


# Removed password authentication - no login required
# To add authentication, uncomment and modify the code below:
#
# @cl.password_auth_callback
# def auth_callback(username: str, password: str) -> Optional[cl.User]:
#     """Optional authentication callback"""
#     if (username, password) == ("admin", "admin"):
#         return cl.User(identifier="admin", metadata={"role": "admin"})
#     else:
#         return None


@cl.action_callback("rebuild_vectorstore")
async def rebuild_vectorstore(action: cl.Action):
    """Rebuild the vector store"""
    msg = cl.Message(content="🔄 Rebuilding vector store from documents...", author="System")
    await msg.send()

    try:
        global agent
        agent = await asyncio.to_thread(initialize_agent, force_rebuild=True)
        cl.user_session.set("agent", agent)

        msg.content = "✅ Vector store rebuilt successfully! You can now query the updated documents."
        await msg.update()

    except Exception as e:
        msg.content = f"❌ Error rebuilding vector store: {str(e)}"
        await msg.update()


# Chat profiles removed to simplify the UI
# To add different modes (Standard, Detailed, Quick), uncomment below:
#
# @cl.set_chat_profiles
# async def chat_profile():
#     """Define different chat profiles/modes"""
#     return [
#         cl.ChatProfile(
#             name="Standard",
#             markdown_description="Standard RAG mode with balanced settings",
#             icon="💬",
#         ),
#         cl.ChatProfile(
#             name="Detailed",
#             markdown_description="Retrieve more context for comprehensive answers",
#             icon="📚",
#         ),
#         cl.ChatProfile(
#             name="Quick",
#             markdown_description="Fast responses with focused retrieval",
#             icon="⚡",
#         ),
#     ]


if __name__ == "__main__":
    # This allows running the app directly
    from chainlit.cli import run_chainlit
    run_chainlit(__file__)
