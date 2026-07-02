# Market Mavens: AI Financial Analysis Crew

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![LangGraph](https://img.shields.io/badge/LangGraph-Multi_Agent-orange.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-Production-green.svg)

An autonomous, multi-agent AI crew powered by **LangGraph** and **Google Gemini** that acts as a complete financial research firm. It orchestrates a team of specialized AI agents to analyze markets, review regulations, build strategies, and write comprehensive executive briefs.

## 🧠 Multi-Agent Architecture

The system utilizes a central **Supervisor** agent that coordinates four highly specialized AI roles:

1. **🕵️ Market Researcher**: Conducts deep dives into specific market niches, competitors, and economic trends using integrated research tools.
2. **⚖️ Regulatory Specialist**: Analyzes legal frameworks, SEC filings, compliance risks, and policy changes affecting the target market.
3. **📈 Strategy Analyst**: Synthesizes research and regulatory data into actionable business, investment, or go-to-market strategies.
4. **📝 Briefing Writer**: Compiles all findings into a polished, executive-ready final report.

State is managed globally across the graph, ensuring all agents share context, research notes, and identified niches without hallucination.

## 🚀 Getting Started

### Installation

```bash
# Clone the repository
git clone https://github.com/gowthampeddi09/market_mavens.git
cd market_mavens

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Ensure you have your API keys set up in a `.env` file at the root of the project:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### Running the API Server

The platform is exposed via a production-ready FastAPI application.

```bash
# Start the server
python server.py
```
The API will be available at `http://localhost:8001`.

### Triggering an Analysis

Submit a market analysis task to the crew via the `/analyze` endpoint:

```bash
curl -X POST "http://localhost:8001/analyze" \
     -H "Content-Type: application/json" \
     -d '{"task": "Analyze the current landscape for solid-state EV batteries, including regulatory hurdles and key market players."}'
```

The Supervisor will route the task dynamically until all necessary research is complete and the final brief is generated.

## 📁 Project Structure

```
market_mavens/
├── agents/                # Individual agent definitions (Researcher, Analyst, etc.)
├── graph/                 # LangGraph orchestrator and state definitions
├── tools/                 # Custom tool integrations (Search, Financial APIs, etc.)
├── common/                # Shared utilities and configurations
└── server.py              # FastAPI server entry point
```

## 📊 Output Examples

The API returns a structured JSON containing:
- Raw `research_notes`
- A synthesized `regulatory_summary`
- A list of `identified_niches`
- The `final_briefs` written by the executive writer.
