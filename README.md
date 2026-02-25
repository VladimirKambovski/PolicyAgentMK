# PolicyAgentMk

A multi-agent system that analyzes Macedonian policy and strategy documents.
Four specialized LLM agents work in a pipeline — each one reads the document from a different angle and builds on the previous agent's work.

## How It Works

```
Policy Document (Macedonian text)
        │
        ▼
  ┌─────────────┐
  │  Summarizer  │  → structured summary
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │   Analyst    │  → goals, timelines, KPIs
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │   Critic     │  → gaps, vague language, risks
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │  Reporter    │  → final compiled report
  └─────────────┘
```

## Tech Stack

- **Python** — everything is written in Python
- **LangGraph** — orchestrates the agent pipeline (state graph)
- **Transformers** — loads and runs the LLM (Qwen/Qwen2.5-1.5B-Instruct)
- **PyTorch** — powers model inference (GPU placement, float16, no_grad)

## Setup

```bash
# Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

## Run

**Quick test (CLI):**
```bash
python run.py
```

**API server:**
```bash
uvicorn app:app --reload
```
Then send a POST request to `http://localhost:8000/analyze` with:
```json
{
  "document": "your policy document text here"
}
```

## Project Structure

```
PolicyAgentMk/
├── agents.py           # 4 agent functions + LLM setup
├── pipeline.py         # LangGraph graph + shared state
├── app.py              # FastAPI endpoint
├── run.py              # CLI runner for quick testing
├── requirements.txt
├── data/
│   ├── sample_policy.txt       # English (for demos)
│   └── sample_policy_mk.txt    # Macedonian original
```

## Notes

- The default model (`Qwen/Qwen2.5-1.5B-Instruct`) is a 1.5B parameter instruction model. It runs in float16 on GPU (~3 GB VRAM).
- First run will download the model (~3 GB). After that it's cached locally.
- The English policy document is used for demos. The Macedonian original is at `data/sample_policy_mk.txt`.
- To swap models, set the `MODEL_NAME` environment variable to any HuggingFace causal model.
