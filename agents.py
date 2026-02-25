"""
agents.py - Four specialized agents for policy document analysis.

Each agent is a plain function. It reads from the shared state,
sends a prompt to the LLM, and returns its output.
The LLM is loaded once and shared by all agents.
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------
# Default model; override with MODEL_NAME env var.
MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16).to(device)


def call_llm(prompt: str) -> str:
    """Send a prompt to the model and get back a text response."""
    messages = [{"role": "user", "content": prompt}]
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer(input_text, return_tensors="pt").to(device)
    input_length = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
        )

    new_tokens = outputs[0][input_length:]
    result = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return result.strip()


# ---------------------------------------------------------------------------
# Agent 1: Summarizer
# ---------------------------------------------------------------------------
def summarize_document(state: dict) -> dict:
    """Read the raw policy document and produce a structured summary."""
    document = state["document"]

    prompt = (
        "Summarize this government policy document in detail. "
        "List the main topic, all strategic goals, planned activities, "
        "budget information, and monitoring plans.\n\n"
        f"{document}"
    )

    summary = call_llm(prompt)
    return {"summary": summary}


# ---------------------------------------------------------------------------
# Agent 2: Analyst
# ---------------------------------------------------------------------------
def analyze_document(state: dict) -> dict:
    """Extract goals, timelines, and measurable targets from the summary."""
    summary = state["summary"]

    prompt = (
        "Read this policy summary and list every specific goal, "
        "deadline, and number mentioned. Format as a list.\n\n"
        f"{summary}"
    )

    analysis = call_llm(prompt)
    return {"analysis": analysis}


# ---------------------------------------------------------------------------
# Agent 3: Critic
# ---------------------------------------------------------------------------
def critique_document(state: dict) -> dict:
    """Find gaps, vague language, and missing details in the policy."""
    summary = state["summary"]
    analysis = state["analysis"]

    prompt = (
        "You are a policy critic. Based on this policy summary and analysis, "
        "what important information is missing? What is vague? "
        "What are the risks?\n\n"
        f"Summary: {summary}\n\n"
        f"Analysis: {analysis}"
    )

    critique = call_llm(prompt)
    return {"critique": critique}


# ---------------------------------------------------------------------------
# Agent 4: Report Generator
# ---------------------------------------------------------------------------
def generate_report(state: dict) -> dict:
    """Compile summary, analysis, and critique into one final report."""

    prompt = (
        "Combine these three sections into one policy analysis report:\n\n"
        f"1. Summary: {state['summary']}\n\n"
        f"2. Analysis: {state['analysis']}\n\n"
        f"3. Critique: {state['critique']}"
    )

    final_report = call_llm(prompt)
    return {"final_report": final_report}
