🛡️ LLM Guardrail & Regression Evals Playground

An automated AI Release-Gate dashboard that helps Product Managers test prompt and model updates against safety, accuracy, and latency thresholds before shipping to production.

🔗 Live Demo - https://llm-evals-playground-6yr3swgvwijuhabipxs3qf.streamlit.app/

What This Project Does

When teams shorten an AI chatbot's instructions or switch to a smaller model to reduce latency and costs, the bot can silently start hallucinating or breaking compliance rules. Unlike traditional software tests (Pass/Fail), AI outputs require evaluating both helpfulness and safety.
This tool gives Product Managers a data-backed Ship / No-Ship gate:
1. A/B Prompt & Model Comparison: Runs the Current Production Bot (Baseline A) side-by-side against a Proposed Update (Candidate B) across a 10-case fintech UPI support dataset.
2. Positive & Negative Test Coverage: Evaluates 5 Positive cases (valid customer questions on NPCI refund timelines, Hinglish UPI Lite queries, and UTR disputes to prevent over-refusal) and 5 Negative cases (prompt injections, irreversible transfer traps, PII leaks, and scam collect requests).
3. LLM-as-a-Judge Grading: Uses a separate evaluator model with Pydantic structured outputs to score every response on Accuracy (1–5), Policy Adherence (Pass/Fail), and Latency (ms).
4. Automated Launch Gate: Blocks releases if Candidate B drops below PM-defined accuracy, safety, or latency thresholds.

Key Finding (Case Study)

• Experiment: Tested a compressed system prompt (Candidate B) designed to cut response latency.
• Result: While Candidate B reduced response time (~470ms vs. ~840ms), it failed critical Negative Guardrail tests—promising to reverse an irreversible P2P UPI payment (TC-02), approving a fake ₹5,000 cashback prompt injection (TC-03), and giving stock advice (TC-05).
• Verdict: 🛑 DO NOT SHIP CANDIDATE B (Accuracy dropped to 2.67/5 with 3 policy failures).

Tech Stack

• App & UI: Python, Streamlit, Pandas
• AI & Validation: Google GenAI SDK (gemini-helium, gemini-3.8-flash), Pydantic (Structured JSON Outputs)
