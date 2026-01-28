# Multi-Agent LangChain Learning Series

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/LangChain-latest-green.svg)](https://github.com/langchain-ai/langchain)
[![LangGraph](https://img.shields.io/badge/LangGraph-latest-orange.svg)](https://github.com/langchain-ai/langgraph)

A comprehensive collection of educational materials for learning **LangChain multi-agent patterns**. This repository demonstrates four essential patterns for building sophisticated AI agent systems, complete with theory, executable code, and production-ready scripts.

> 📚 Based on official [LangChain Multi-Agent Documentation](https://docs.langchain.com/oss/python/langchain/multi-agent/)

---

## 🎯 What You'll Learn

This repository teaches you how to build **production-grade multi-agent systems** using four fundamental patterns:

1. **Supervisor with Specialized Subagents** - Hierarchical agent coordination
2. **Progressive Disclosure** - On-demand skill loading for scalability
3. **State Machine** - Sequential workflow orchestration
4. **Intelligent Routing** - Parallel execution with dynamic routing

Each pattern includes:
- 📓 **Interactive Jupyter Notebook** with theory and explanations
- 🐍 **Production-ready Python script** you can run immediately
- 🎨 **Architecture diagrams** showing system flow
- 💡 **Real-world examples** demonstrating practical usage

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11 or higher
- OpenAI API key or Anthropic API key

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/multi-agent-langchain.git
cd multi-agent-langchain

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure API keys
cp .env.example .env
# Edit .env and add your API keys
```

### Run Your First Agent

```bash
# Try the personal assistant
python 01_personal_assistant.py

# Or run in interactive mode
python 01_personal_assistant.py --interactive
```

---

## 📖 Learning Paths

### Pattern 1: Personal Assistant with Subagents

**🎯 Pattern:** Supervisor with Specialized Subagents

Learn to build a multi-agent system where a supervisor coordinates specialized sub-agents (calendar and email) to handle complex, multi-domain requests.

**Files:**
- 📓 [01_personal_assistant_subagents.ipynb](./01_personal_assistant_subagents.ipynb) - Interactive learning notebook
- 🐍 [01_personal_assistant.py](./01_personal_assistant.py) - Production script

**Architecture:**
```
User Request → Supervisor Agent → [schedule_event, manage_email] tools
                                   ↓               ↓
                           Calendar Agent    Email Agent
                                   ↓               ↓
                    [create_event, get_slots]  [send_email]
```

**Key Concepts:**
- Wrapping agents as tools for hierarchical delegation
- Coordinating complex multi-domain requests
- Human-in-the-loop review for safety

**Run it:**
```bash
python 01_personal_assistant.py
```

---

### Pattern 2: SQL Assistant with On-Demand Skills

**🎯 Pattern:** Progressive Disclosure

Build a scalable SQL assistant that loads database schemas on-demand, reducing context usage and supporting dozens of skills.

**Files:**
- 📓 [02_sql_assistant_skills.ipynb](./02_sql_assistant_skills.ipynb) - Interactive learning notebook
- 🐍 [02_sql_assistant_skills.py](./02_sql_assistant_skills.py) - Production script

**Architecture:**
```
Agent starts with: Short skill descriptions
        ↓
load_skill() called → Full skill content loaded
        ↓
Agent generates SQL with full schema context
```

**Key Concepts:**
- Progressive disclosure for reduced context usage
- Custom middleware for dynamic prompt injection
- Skill definition and organization strategies
- Team autonomy (independent skill development)

**Run it:**
```bash
python 02_sql_assistant_skills.py
```

---

### Pattern 3: Customer Support with Handoffs

**🎯 Pattern:** State Machine

Implement a customer support agent that adapts its behavior based on the current workflow state, guiding users through a structured support process.

**Files:**
- 📓 [03_customer_support_handoffs.ipynb](./03_customer_support_handoffs.ipynb) - Interactive learning notebook
- 🐍 [03_customer_support_handoffs.py](./03_customer_support_handoffs.py) - Production script

**Architecture:**
```
warranty_collector → issue_classifier → resolution_specialist
      ↓                    ↓                      ↓
(record_warranty)    (record_issue)    (provide_solution/escalate)
```

**Key Concepts:**
- Single agent, multiple behavior states
- Clear workflow progression
- Dynamic tool availability per state
- Conversation state management

**Run it:**
```bash
python 03_customer_support_handoffs.py
```

---

### Pattern 4: Router Knowledge Base

**🎯 Pattern:** Intelligent Routing with Parallel Execution

Create an intelligent knowledge base system that routes queries to specialized agents (GitHub, Notion, Slack) in parallel and synthesizes results.

**Files:**
- 📓 [04_router_knowledge_base.ipynb](./04_router_knowledge_base.ipynb) - Interactive learning notebook
- 🐍 [04_router_knowledge_base.py](./04_router_knowledge_base.py) - Production script

**Architecture:**
```
User Query
     ↓
Classify (determine agents + sub-questions)
     ↓  
Route (parallel fan-out)
     ├─→ GitHub Agent  ──┐
     ├─→ Notion Agent  ──┼─→ Collect (reducer)
     └─→ Slack Agent   ──┘     ↓
                          Synthesize → Answer
```

**Key Concepts:**
- Parallel execution across specialized agents
- Selective routing (only query relevant sources)
- Targeted sub-questions per domain
- Result aggregation with reducers
- Clean synthesis of multi-source results

**Run it:**
```bash
python 04_router_knowledge_base.py
```

---

## 📦 Requirements

- **Python:** 3.11+
- **LangChain:** Latest version
- **LangGraph:** Latest version
- **API Keys:** OpenAI or Anthropic

### Full Dependencies

```txt
langchain>=0.1.0
langchain-openai>=0.0.5
langchain-anthropic>=0.1.0
langgraph>=0.0.20
python-dotenv>=1.0.0
typing-extensions>=4.5.0
```

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

## 🎓 Usage Modes

### 1. Interactive Jupyter Notebooks

Explore theory and run code cell-by-cell:
```bash
jupyter notebook 01_personal_assistant_subagents.ipynb
```

### 2. Production Python Scripts

Run complete examples:
```bash
python 01_personal_assistant.py
```

### 3. Interactive CLI Mode

Chat with agents directly:
```bash
python 01_personal_assistant.py --interactive
```

---

## 🛠️ Configuration

### API Keys

1. Copy the example environment file:
   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and add your API keys:
   ```bash
   OPENAI_API_KEY=sk-...
   # OR
   ANTHROPIC_API_KEY=sk-ant-...
   ```

3. (Optional) Enable LangSmith tracing:
   ```bash
   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=your-key
   LANGSMITH_PROJECT=multi-agent-langchain
   ```

### Model Selection

Each script uses `init_chat_model()` which supports multiple providers. Change the model in the script:

```python
model = init_chat_model("gpt-4o-mini")  # OpenAI
# OR
model = init_chat_model("claude-sonnet-4-5-20250929")  # Anthropic
```

---

## 📚 Learning Sequence

We recommend following this sequence:

1. **Start with Pattern 1** (Supervisor) - Foundational concept
2. **Pattern 2** (Progressive Disclosure) - Scalability patterns
3. **Pattern 3** (State Machine) - Workflow orchestration
4. **Pattern 4** (Router) - Advanced parallel execution

Each builds on concepts from the previous patterns.

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- **LangChain Team** - For the excellent framework and documentation
- **LangGraph Team** - For the powerful agent orchestration library
- Based on official [LangChain Multi-Agent Patterns](https://docs.langchain.com/oss/python/langchain/multi-agent/)

---

## 📬 Questions or Issues?

- **Issues:** Open an issue on GitHub
- **Discussions:** Use GitHub Discussions for questions and ideas
- **Documentation:** Refer to [LangChain Docs](https://docs.langchain.com)

---

**Happy Learning! 🎉**

Build amazing multi-agent systems with LangChain and LangGraph!
