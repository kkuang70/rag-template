"""
Interactive Chat Interface for RAG Agent
Features a rich, colorful terminal UI for better user experience.
"""

import sys
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.prompt import Prompt
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.theme import Theme
from rag_agent import initialize_agent

# Custom theme for the chat interface
custom_theme = Theme({
    "info": "cyan",
    "warning": "yellow",
    "error": "bold red",
    "success": "bold green",
    "user": "bold blue",
    "assistant": "bold magenta",
    "system": "dim cyan"
})

console = Console(theme=custom_theme)


def print_banner():
    """Print welcome banner"""
    banner = """
    ╔═══════════════════════════════════════════════════════════╗
    ║                                                           ║
    ║           🤖  RAG Agent Chat Interface  📚                ║
    ║                                                           ║
    ║        Powered by LangGraph & Vector Search               ║
    ║                                                           ║
    ╚═══════════════════════════════════════════════════════════╝
    """
    console.print(banner, style="bold cyan")


def print_help():
    """Print help information"""
    help_text = """
    **Available Commands:**

    • Type your question and press Enter to chat
    • `/help` - Show this help message
    • `/clear` - Clear the screen
    • `/rebuild` - Rebuild the vector store from documents
    • `/exit` or `/quit` - Exit the chat

    **Tips:**
    • Ask questions about the content in your documents
    • The agent will search the documents and provide answers
    • Be specific in your questions for better results
    """
    console.print(Panel(Markdown(help_text), title="Help", border_style="yellow"))


def print_system_message(message: str, style: str = "info"):
    """Print a system message"""
    console.print(f"\n[{style}]ℹ {message}[/{style}]")


def print_user_message(message: str):
    """Print a user message"""
    console.print(Panel(
        message,
        title="[user]You[/user]",
        border_style="blue",
        padding=(1, 2)
    ))


def print_assistant_message(message: str):
    """Print an assistant message with markdown rendering"""
    console.print(Panel(
        Markdown(message),
        title="[assistant]🤖 Assistant[/assistant]",
        border_style="magenta",
        padding=(1, 2)
    ))


def print_error(message: str):
    """Print an error message"""
    console.print(Panel(
        f"[error]❌ {message}[/error]",
        border_style="red"
    ))


def initialize_with_progress(force_rebuild=False):
    """Initialize the agent with a progress indicator"""
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task(
                description="Initializing RAG Agent...",
                total=None
            )

            agent = initialize_agent(force_rebuild=force_rebuild)

            progress.update(task, completed=True)

        print_system_message("Agent initialized successfully!", "success")
        return agent

    except Exception as e:
        print_error(f"Failed to initialize agent: {str(e)}")
        return None


def main():
    """Main chat loop"""
    print_banner()

    # Initialize the agent
    print_system_message("Starting up...", "info")
    agent = initialize_with_progress()

    if not agent:
        console.print("\n[error]Failed to start the agent. Exiting.[/error]")
        sys.exit(1)

    # Show help on startup
    console.print("\n[system]Type /help for available commands[/system]\n")

    # Chat loop
    while True:
        try:
            # Get user input
            user_input = Prompt.ask("\n[user]Your question[/user]").strip()

            if not user_input:
                continue

            # Handle commands
            if user_input.startswith('/'):
                command = user_input.lower()

                if command in ['/exit', '/quit']:
                    print_system_message("Goodbye! 👋", "success")
                    break

                elif command == '/help':
                    print_help()
                    continue

                elif command == '/clear':
                    console.clear()
                    print_banner()
                    continue

                elif command == '/rebuild':
                    print_system_message("Rebuilding vector store...", "warning")
                    agent = initialize_with_progress(force_rebuild=True)
                    if agent:
                        print_system_message("Vector store rebuilt successfully!", "success")
                    continue

                else:
                    print_error(f"Unknown command: {command}")
                    print_system_message("Type /help to see available commands", "info")
                    continue

            # Process the question
            print_user_message(user_input)

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
            ) as progress:
                task = progress.add_task(
                    description="🔍 Searching documents and generating response...",
                    total=None
                )

                try:
                    response = agent.query(user_input)
                    progress.update(task, completed=True)
                except Exception as e:
                    progress.update(task, completed=True)
                    print_error(f"Error processing query: {str(e)}")
                    continue

            # Display the response
            print_assistant_message(response)

        except KeyboardInterrupt:
            console.print("\n")
            print_system_message("Use /exit to quit", "warning")
            continue

        except EOFError:
            console.print("\n")
            print_system_message("Goodbye! 👋", "success")
            break

        except Exception as e:
            print_error(f"Unexpected error: {str(e)}")
            continue


if __name__ == "__main__":
    main()
