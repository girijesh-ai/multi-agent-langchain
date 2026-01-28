"""
Multi-Source Knowledge Base with Routing - Router Pattern
===========================================================

This script demonstrates the router pattern for multi-agent systems.
A router classifies queries, routes them to specialized agents in parallel,
and synthesizes results into a combined response.

Architecture:
-------------
User Query
     ↓
Classify (determine which agents + generate sub-questions)
     ↓
Route (parallel fan-out using Send API)
     ├─→ GitHub Agent  ──┐
     ├─→ Notion Agent  ──┼─→ Collect Results (reducer)
     └─→ Slack Agent   ──┘         ↓
                              Synthesize → Final Answer

Pattern Benefits:
- Parallel execution (reduced latency)
- Specialized agents per domain
- Selective routing (only query relevant sources)
- Targeted sub-questions per agent
- Clean synthesis of multiple results
"""

import operator
from typing import Annotated, Literal
from typing_extensions import TypedDict
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from pydantic import BaseModel, Field


# Configuration
# os.environ["OPENAI_API_KEY"] = "your-api-key-here"


# ============================================================================
# Step 1: Define State Classes
# ============================================================================

class AgentInput(TypedDict):
    """Simple input state for each subagent."""
    query: str


class AgentOutput(TypedDict):
    """Output from each subagent."""
    source: str
    result: str


class Classification(TypedDict):
    """A single routing decision: which agent to call with what query."""
    source: Literal["github", "notion", "slack"]
    query: str


class RouterState(TypedDict):
    """Main workflow state."""
    query: str
    classifications: list[Classification]
    results: Annotated[list[AgentOutput], operator.add]  # Reducer collects parallel results
    final_answer: str


class ClassificationResult(BaseModel):
    """Result of classifying a user query into agent-specific sub-questions."""
    classifications: list[Classification] = Field(
        description="List of agents to invoke with their targeted sub-questions"
    )


# ============================================================================
# Step 2: Define Tools for Each Vertical
# ============================================================================

# GitHub Tools
@tool
def search_code(query: str, repo: str = "main") -> str:
    """Search code in GitHub repositories."""
    return f"Found code matching '{query}' in {repo}: authentication middleware in src/auth.py"


@tool
def search_issues(query: str) -> str:
    """Search GitHub issues and pull requests."""
    return f"Found 3 issues matching '{query}': #142 (API auth docs), #89 (OAuth flow), #203 (token refresh)"


@tool
def search_prs(query: str) -> str:
    """Search pull requests for implementation details."""
    return f"PR #156 added JWT authentication, PR #178 updated OAuth scopes"


# Notion Tools
@tool
def search_notion(query: str) -> str:
    """Search Notion workspace for documentation."""
    return f"Found documentation: 'API Authentication Guide' - covers OAuth2 flow, API keys, and JWT tokens"


@tool
def get_page(page_id: str) -> str:
    """Get a specific Notion page by ID."""
    return f"Page content: Step-by-step authentication setup instructions"


# Slack Tools
@tool
def search_slack(query: str) -> str:
    """Search Slack messages and threads."""
    return f"Found discussion in #engineering: 'Use Bearer tokens for API auth, see docs for refresh flow'"


@tool
def get_thread(thread_id: str) -> str:
    """Get a specific Slack thread."""
    return f"Thread discusses best practices for API key rotation"


# ============================================================================
# Step 3: Create Specialized Agents
# ============================================================================

# Initialize models
model = init_chat_model("gpt-4o-mini")
router_llm = init_chat_model("gpt-4o-mini")

# GitHub Agent
github_agent = create_agent(
    model,
    tools=[search_code, search_issues, search_prs],
    system_prompt=(
        "You are a GitHub expert. Answer questions about code, "
        "API references, and implementation details by searching "
        "repositories, issues, and pull requests."
    ),
)

# Notion Agent
notion_agent = create_agent(
    model,
    tools=[search_notion, get_page],
    system_prompt=(
        "You are a Notion expert. Answer questions about internal "
        "processes, policies, and team documentation by searching "
        "the organization's Notion workspace."
    ),
)

# Slack Agent
slack_agent = create_agent(
    model,
    tools=[search_slack, get_thread],
    system_prompt=(
        "You are a Slack expert. Answer questions by searching "
        "relevant threads and discussions where team members have "
        "shared knowledge and solutions."
    ),
)


# ============================================================================
# Step 4: Build Router Workflow Nodes
# ============================================================================

def classify_query(state: RouterState) -> dict:
    """Classify query and determine which agents to invoke."""
    structured_llm = router_llm.with_structured_output(ClassificationResult)
    
    result = structured_llm.invoke([
        {
            "role": "system",
            "content": """Analyze this query and determine which knowledge bases to consult.
For each relevant source, generate a targeted sub-question optimized for that source.

Available sources:
- github: Code, API references, implementation details, issues, pull requests
- notion: Internal documentation, processes, policies, team wikis
- slack: Team discussions, informal knowledge sharing, recent conversations

Return ONLY the sources that are relevant to the query.
Each source should have a targeted sub-question optimized for that specific knowledge domain.

Example for "How do I authenticate API requests?":
- github: "What authentication code exists? Search for auth middleware, JWT handling"
- notion: "What authentication documentation exists? Look for API auth guides"
(slack omitted because it's not relevant for this technical question)"""
        },
        {"role": "user", "content": state["query"]}
    ])
    
    return {"classifications": result.classifications}


def route_to_agents(state: RouterState) -> list[Send]:
    """Fan out to agents based on classifications using Send API."""
    return [
        Send(c["source"], {"query": c["query"]})
        for c in state["classifications"]
    ]


def query_github(state: AgentInput) -> dict:
    """Query the GitHub agent."""
    result = github_agent.invoke({
        "messages": [{"role": "user", "content": state["query"]}]
    })
    return {"results": [{"source": "github", "result": result["messages"][-1].content}]}


def query_notion(state: AgentInput) -> dict:
    """Query the Notion agent."""
    result = notion_agent.invoke({
        "messages": [{"role": "user", "content": state["query"]}]
    })
    return {"results": [{"source": "notion", "result": result["messages"][-1].content}]}


def query_slack(state: AgentInput) -> dict:
    """Query the Slack agent."""
    result = slack_agent.invoke({
        "messages": [{"role": "user", "content": state["query"]}]
    })
    return {"results": [{"source": "slack", "result": result["messages"][-1].content}]}


def synthesize_results(state: RouterState) -> dict:
    """Combine results from all agents into a coherent answer."""
    if not state["results"]:
        return {"final_answer": "No results found from any knowledge source."}
    
    # Format results for synthesis
    formatted = [
        f"**From {r['source'].title()}:**\n{r['result']}"
        for r in state["results"]
    ]
    
    synthesis_response = router_llm.invoke([
        {
            "role": "system",
            "content": f"""Synthesize these search results to answer the original question: "{state['query']}"

- Combine information from multiple sources without redundancy
- Highlight the most relevant and actionable information
- Note any discrepancies between sources
- Keep the response concise and well-organized"""
        },
        {"role": "user", "content": "\n\n".join(formatted)}
    ])
    
    return {"final_answer": synthesis_response.content}


# ============================================================================
# Step 5: Build and Compile Workflow
# ============================================================================

workflow = (
    StateGraph(RouterState)
    .add_node("classify", classify_query)
    .add_node("github", query_github)
    .add_node("notion", query_notion)
    .add_node("slack", query_slack)
    .add_node("synthesize", synthesize_results)
    .add_edge(START, "classify")
    .add_conditional_edges("classify", route_to_agents, ["github", "notion", "slack"])
    .add_edge("github", "synthesize")
    .add_edge("notion", "synthesize")
    .add_edge("slack", "synthesize")
    .add_edge("synthesize", END)
    .compile()
)


# ============================================================================
# Helper Functions
# ============================================================================

def query_knowledge_base(query: str, verbose: bool = True):
    """Query the multi-source knowledge base."""
    if verbose:
        print(f"\n{'='*80}")
        print(f"User Query: {query}")
        print(f"{'='*80}\n")
    
    result = workflow.invoke({"query": query})
    
    if verbose:
        print("\nClassifications:")
        for c in result["classifications"]:
            print(f"  {c['source']}: {c['query']}")
        
        print(f"\n{'='*60}\n")
        print("Final Answer:")
        print(result["final_answer"])
    
    return result


# ============================================================================
# Example Usage
# ============================================================================

def main():
    """Run example queries to demonstrate the router pattern."""
    
    print("\n" + "="*80)
    print("Multi-Source Knowledge Base with Routing")
    print("="*80)
    print("\nPattern: Router with Parallel Execution")
    print("Intelligently routes queries to specialized agents\n")
    
    # Example 1: Technical question (likely GitHub + Notion)
    print("\nExample 1: Technical Implementation Question")
    print("-" * 80)
    query_knowledge_base("How do I authenticate API requests?")
    
    # Example 2: Process question (likely Notion + Slack)
    print("\n\nExample 2: Process/Policy Question")
    print("-" * 80)
    query_knowledge_base("What's our deployment approval process?")
    
    # Example 3: Recent discussion (likely Slack)
    print("\n\nExample 3: Recent Team Discussion")
    print("-" * 80)
    query_knowledge_base("What did the team decide about the new feature flag system?")
    
    print("\n" + "="*80)
    print("Demo complete!")
    print("="*80)


def interactive_mode():
    """Run in interactive mode for custom queries."""
    print("\n" + "="*80)
    print("Knowledge Base Router - Interactive Mode")
    print("="*80)
    print("\nAsk questions across GitHub, Notion, and Slack (or 'quit' to exit):\n")
    
    while True:
        query = input("\nYou: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye!")
            break
        
        if not query:
            continue
        
        try:
            query_knowledge_base(query)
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
        print("   python 04_router_knowledge_base.py --interactive")
