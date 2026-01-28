"""
Personal Assistant with Subagents - Multi-Agent System
=======================================================

This script demonstrates the tool calling pattern for multi-agent systems.
A supervisor agent coordinates specialized sub-agents (calendar and email) 
that are wrapped as tools.

Architecture:
-------------
User Request → Supervisor Agent → [schedule_event, manage_email] tools
                                   ↓               ↓
                           Calendar Agent    Email Agent
                                   ↓               ↓
                    [create_event, get_slots]  [send_email]

Author: LangChain Educational Materials
Based on: https://docs.langchain.com/oss/python/langchain/multi-agent/subagents-personal-assistant
"""

import os
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model


# ============================================================================
# Configuration
# ============================================================================

# Set your API key (alternatively use environment variables)
# os.environ["OPENAI_API_KEY"] = "your-api-key-here"
# os.environ["ANTHROPIC_API_KEY"] = "your-api-key-here"

# Optional: Enable LangSmith tracing
# os.environ["LANGSMITH_TRACING"] = "true"
# os.environ["LANGSMITH_API_KEY"] = "your-langsmith-key"


# ============================================================================
# Step 1: Define Low-Level API Tools (Stubbed for Demo)
# ============================================================================

@tool
def create_calendar_event(
    title: str,
    start_time: str,  # ISO format: "2024-01-15T14:00:00"
    end_time: str,    # ISO format: "2024-01-15T15:00:00"
    attendees: list[str],  # email addresses
    location: str = ""
) -> str:
    """Create a calendar event. Requires exact ISO datetime format."""
    # Stub: In production, this would call Google Calendar API, Outlook API, etc.
    return f"Event created: {title} from {start_time} to {end_time} with {len(attendees)} attendees"


@tool
def send_email(
    to: list[str],  # email addresses
    subject: str,
    body: str,
    cc: list[str] = []
) -> str:
    """Send an email via email API. Requires properly formatted addresses."""
    # Stub: In production, this would call SendGrid, Gmail API, etc.
    return f"Email sent to {', '.join(to)} - Subject: {subject}"


@tool
def get_available_time_slots(
    attendees: list[str],
    date: str,  # ISO format: "2024-01-15"
    duration_minutes: int
) -> list[str]:
    """Check calendar availability for given attendees on a specific date."""
    # Stub: In production, this would query calendar APIs
    return ["09:00", "14:00", "16:00"]


# ============================================================================
# Step 2: Create Specialized Sub-Agents
# ============================================================================

# Initialize the language model
# Change this to your preferred model: "gpt-4o-mini", "claude-sonnet-4-5-20250929", etc.
model = init_chat_model("gpt-4o-mini")

# Calendar Agent: Handles scheduling, availability, and event management
CALENDAR_AGENT_PROMPT = (
    "You are a calendar scheduling assistant. "
    "Parse natural language scheduling requests (e.g., 'next Tuesday at 2pm') "
    "into proper ISO datetime formats. "
    "Use get_available_time_slots to check availability when needed. "
    "Use create_calendar_event to schedule events. "
    "Always confirm what was scheduled in your final response."
)

calendar_agent = create_agent(
    model,
    tools=[create_calendar_event, get_available_time_slots],
    system_prompt=CALENDAR_AGENT_PROMPT,
)

# Email Agent: Handles email composition and sending
EMAIL_AGENT_PROMPT = (
    "You are an email assistant. "
    "Compose professional emails based on natural language requests. "
    "Extract recipient information and craft appropriate subject lines and body text. "
    "Use send_email to send the message. "
    "Always confirm what was sent in your final response."
)

email_agent = create_agent(
    model,
    tools=[send_email],
    system_prompt=EMAIL_AGENT_PROMPT,
)


# ============================================================================
# Step 3: Wrap Sub-Agents as Tools for the Supervisor
# ============================================================================

@tool
def schedule_event(request: str) -> str:
    """Schedule calendar events using natural language.
    
    Use this when the user wants to create, modify, or check calendar appointments.
    Handles date/time parsing, availability checking, and event creation.
    
    Args:
        request: Natural language scheduling request 
                 (e.g., 'meeting with design team next Tuesday at 2pm')
    
    Returns:
        Confirmation message from the calendar agent
    """
    result = calendar_agent.invoke({
        "messages": [{"role": "user", "content": request}]
    })
    return result["messages"][-1].text


@tool
def manage_email(request: str) -> str:
    """Send emails using natural language.
    
    Use this when the user wants to send notifications, reminders, or any 
    email communication. Handles recipient extraction, subject generation, 
    and email composition.
    
    Args:
        request: Natural language email request 
                 (e.g., 'send them a reminder about the meeting')
    
    Returns:
        Confirmation message from the email agent
    """
    result = email_agent.invoke({
        "messages": [{"role": "user", "content": request}]
    })
    return result["messages"][-1].text


# ============================================================================
# Step 4: Create the Supervisor Agent
# ============================================================================

SUPERVISOR_PROMPT = (
    "You are a helpful personal assistant. "
    "You can schedule calendar events and send emails. "
    "Break down user requests into appropriate tool calls and coordinate the results. "
    "When a request involves multiple actions, use multiple tools in sequence."
)

supervisor_agent = create_agent(
    model,
    tools=[schedule_event, manage_email],
    system_prompt=SUPERVISOR_PROMPT,
)


# ============================================================================
# Step 5: Helper Functions
# ============================================================================

def run_agent(query: str, verbose: bool = True):
    """
    Execute a user query with the supervisor agent.
    
    Args:
        query: User's natural language request
        verbose: Whether to print detailed output
    
    Returns:
        Final response from the agent
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"User Request: {query}")
        print(f"{'='*80}\n")
    
    final_response = None
    
    for step in supervisor_agent.stream(
        {"messages": [{"role": "user", "content": query}]}
    ):
        for update in step.values():
            for message in update.get("messages", []):
                if verbose:
                    message.pretty_print()
                final_response = message
    
    return final_response


# ============================================================================
# Example Usage
# ============================================================================

def main():
    """Run example queries to demonstrate the multi-agent system."""
    
    print("\n" + "="*80)
    print("Personal Assistant Multi-Agent System")
    print("="*80)
    print("\nSystem Architecture:")
    print("  Supervisor Agent")
    print("    ├── Calendar Agent (handles scheduling)")
    print("    └── Email Agent (handles communication)")
    print()
    
    # Example 1: Simple single-domain request (calendar only)
    print("\nExample 1: Single-domain request")
    print("-" * 80)
    run_agent("Schedule a team standup for tomorrow at 9am")
    
    # Example 2: Complex multi-domain request (calendar + email)
    print("\n\nExample 2: Multi-domain request")
    print("-" * 80)
    run_agent(
        "Schedule a meeting with the design team next Tuesday at 2pm for 1 hour, "
        "and send them an email reminder about reviewing the new mockups."
    )
    
    # Example 3: Email only
    print("\n\nExample 3: Email-only request")
    print("-" * 80)
    run_agent(
        "Send an email to the engineering team thanking them for the great work "
        "on the recent release"
    )
    
    print("\n" + "="*80)
    print("Demo complete!")
    print("="*80)


def interactive_mode():
    """Run in interactive mode to accept user queries."""
    print("\n" + "="*80)
    print("Personal Assistant - Interactive Mode")
    print("="*80)
    print("\nType your requests (or 'quit' to exit):\n")
    
    while True:
        query = input("You: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye!")
            break
        
        if not query:
            continue
        
        try:
            run_agent(query)
        except Exception as e:
            print(f"\nError: {e}\n")


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    import sys
    
    # Check if running in interactive mode
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        interactive_mode()
    else:
        main()
        
        # Optionally show how to run interactive mode
        print("\nTip: Run with '--interactive' flag for interactive mode:")
        print("   python personal_assistant.py --interactive")
