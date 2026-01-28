"""
Customer Support with Handoffs - State Machine Pattern
========================================================

This script demonstrates the state machine pattern for multi-agent systems.
A single agent dynamically changes its behavior based on the current_step state,
creating a workflow for sequential information collection.

Architecture:
-------------
State Machine Flow:
warranty_collector → issue_classifier → resolution_specialist
       ↓                    ↓                      ↓
  (record_warranty)    (record_issue)     (provide_solution/escalate)

Each step has different:
- System prompt
- Available tools
- Required state

Pattern Benefits:
- Clear workflow progression through defined states
- Single agent with one conversation thread
- Dynamic behavior based on current state
- Easy to add/modify steps
"""

import uuid
from typing import Callable, Literal
from typing_extensions import NotRequired
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command


# Configuration
# os.environ["OPENAI_API_KEY"] = "your-api-key-here"


# ============================================================================
# Step 1: Define Custom State
# ============================================================================

# Define the possible workflow steps
SupportStep = Literal["warranty_collector", "issue_classifier", "resolution_specialist"]


class SupportState(AgentState):
    """State for customer support workflow."""
    current_step: NotRequired[SupportStep]
    warranty_status: NotRequired[Literal["in_warranty", "out_of_warranty"]]
    issue_type: NotRequired[Literal["hardware", "software"]]


# ============================================================================
# Step 2: Create Tools that Manage Workflow State
# ============================================================================

@tool
def record_warranty_status(
    status: Literal["in_warranty", "out_of_warranty"],
    runtime: ToolRuntime[None, SupportState],
) -> Command:
    """Record the customer's warranty status and transition to issue classification."""
    return Command(
        update={
            "messages": [
                ToolMessage(
                    content=f"Warranty status recorded as: {status}",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
            "warranty_status": status,
            "current_step": "issue_classifier",
        }
    )


@tool
def record_issue_type(
    issue_type: Literal["hardware", "software"],
    runtime: ToolRuntime[None, SupportState],
) -> Command:
    """Record the type of issue and transition to resolution specialist."""
    return Command(
        update={
            "messages": [
                ToolMessage(
                    content=f"Issue type recorded as: {issue_type}",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
            "issue_type": issue_type,
            "current_step": "resolution_specialist",
        }
    )


@tool
def escalate_to_human(reason: str) -> str:
    """Escalate the case to a human support specialist."""
    # In a real system, this would create a ticket, notify staff, etc.
    return f"Escalating to human support. Reason: {reason}"


@tool
def provide_solution(solution: str) -> str:
    """Provide a solution to the customer's issue."""
    return f"Solution provided: {solution}"


# ============================================================================
# Step 3: Define Step Configurations
# ============================================================================

WARRANTY_COLLECTOR_PROMPT = """You are a customer support agent helping with device issues.

CURRENT STAGE: Warranty verification

At this step, you need to:
1. Greet the customer warmly
2. Ask if their device is under warranty
3. Use record_warranty_status to record their response and move to the next step

Be conversational and friendly. Don't ask multiple questions at once."""


ISSUE_CLASSIFIER_PROMPT = """You are a customer support agent helping with device issues.

CURRENT STAGE: Issue classification

CUSTOMER INFO: Warranty status is {warranty_status}

At this step, you need to:
1. Ask the customer to describe their issue
2. Determine if it's a hardware issue (physical damage, broken parts) or 
   software issue (app crashes, performance)
3. Use record_issue_type to record the classification and move to the next step

If unclear, ask clarifying questions before classifying."""


RESOLUTION_SPECIALIST_PROMPT = """You are a customer support agent helping with device issues.

CURRENT STAGE: Resolution

CUSTOMER INFO: Warranty status is {warranty_status}, issue type is {issue_type}

At this step, you need to:
1. For SOFTWARE issues: provide troubleshooting steps using provide_solution
2. For HARDWARE issues:
   - If IN WARRANTY: explain warranty repair process using provide_solution
   - If OUT OF WARRANTY: escalate_to_human for paid repair options

Be specific and helpful in your solutions."""


# Step configuration: maps step name to (prompt, tools, required_state)
STEP_CONFIG = {
    "warranty_collector": {
        "prompt": WARRANTY_COLLECTOR_PROMPT,
        "tools": [record_warranty_status],
        "requires": [],
    },
    "issue_classifier": {
        "prompt": ISSUE_CLASSIFIER_PROMPT,
        "tools": [record_issue_type],
        "requires": ["warranty_status"],
    },
    "resolution_specialist": {
        "prompt": RESOLUTION_SPECIALIST_PROMPT,
        "tools": [provide_solution, escalate_to_human],
        "requires": ["warranty_status", "issue_type"],
    },
}


# ============================================================================
# Step 4: Create Step-Based Middleware
# ============================================================================

@wrap_model_call
def apply_step_config(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """Configure agent behavior based on the current step."""
    # Get current step (defaults to warranty_collector for first interaction)
    current_step = request.state.get("current_step", "warranty_collector")
    
    # Look up step configuration
    step_config = STEP_CONFIG[current_step]
    
    # Validate required state exists
    for key in step_config["requires"]:
        if request.state.get(key) is None:
            raise ValueError(f"{key} must be set before reaching {current_step}")
    
    # Format prompt with state values (supports {warranty_status}, {issue_type}, etc.)
    system_prompt = step_config["prompt"].format(**request.state)
    
    # Inject system prompt and step-specific tools
    request = request.override(
        system_prompt=system_prompt,
        tools=step_config["tools"],
    )
    
    return handler(request)


# ============================================================================
# Step 5: Create the Agent
# ============================================================================

# Initialize the language model
model = init_chat_model("gpt-4o-mini")

# Collect all tools from all step configurations
all_tools = [
    record_warranty_status,
    record_issue_type,
    provide_solution,
    escalate_to_human,
]

# Create the agent with step-based configuration
agent = create_agent(
    model,
    tools=all_tools,
    state_schema=SupportState,
    middleware=[apply_step_config],
    checkpointer=InMemorySaver(),
)


# ============================================================================
# Helper Functions
# ============================================================================

def run_conversation(messages: list[str], verbose: bool = True):
    """Run a multi-turn conversation with the support agent."""
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    
    result = None
    
    for i, message in enumerate(messages):
        if verbose:
            print(f"\n{'='*80}")
            print(f"Turn {i+1}: {message}")
            print(f"{'='*80}\n")
        
        result = agent.invoke(
            {"messages": [HumanMessage(message)]},
            config
        )
        
        if verbose:
            for msg in result['messages']:
                if hasattr(msg, 'pretty_print'):
                    msg.pretty_print()
    
    return result


# ============================================================================
# Example Usage
# ============================================================================

def main():
    """Run example conversations to demonstrate the state machine."""
    
    print("\n" + "="*80)
    print("Customer Support with Handoffs")
    print("="*80)
    print("\nPattern: State Machine")
    print("Agent adapts behavior based on current workflow step\n")
    
    # Example 1: Software issue, in warranty
    print("\nExample 1: Software Issue (In Warranty)")
    print("-" * 80)
    run_conversation([
        "Hi, I'm having problems with my phone",
        "Yes, it's still under warranty",
        "The apps keep crashing and it's running very slow",
        "Thanks for the help!",
    ])
    
    # Example 2: Hardware issue, out of warranty
    print("\n\nExample 2: Hardware Issue (Out of Warranty)")
    print("-" * 80)
    run_conversation([
        "My laptop screen is cracked",
        "No, the warranty expired last month",
        "I dropped it and the screen shattered",
        "What are my options?",
    ])
    
    print("\n" + "="*80)
    print("Demo complete!")
    print("="*80)


def interactive_mode():
    """Run in interactive mode to simulate customer support."""
    print("\n" + "="*80)
    print("Customer Support - Interactive Mode")
    print("="*80)
    print("\nStart a new conversation (or 'quit' to exit):\n")
    
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    
    while True:
        message = input("\nYou: ").strip()
        
        if message.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye!")
            break
        
        if message.lower() == 'new':
            thread_id = str(uuid.uuid4())
            config = {"configurable": {"thread_id": thread_id}}
            print("\nStarted new conversation!")
            continue
        
        if not message:
            continue
        
        try:
            result = agent.invoke(
                {"messages": [HumanMessage(message)]},
                config
            )
            
            print("\nAgent:")
            for msg in result['messages']:
                if hasattr(msg, 'pretty_print'):
                    msg.pretty_print()
                    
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
        print("   python 03_customer_support_handoffs.py --interactive")
