
# 🛡️ LLM Guardrail & Regression Evals Playground

**An LLM evaluation and release-gate tool for Product Managers building AI-powered products.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-red?logo=streamlit)](https://llm-evals-playground-6yr3swgvwijuhabipxs3qf.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit)](https://streamlit.io/)

**Live Demo:**  
https://llm-evals-playground-6yr3swgvwijuhabipxs3qf.streamlit.app/

**GitHub Repository:**  
https://github.com/lavanyanagaraju21021999/llm-evals-playground

---

## 1. Problem Statement

AI-powered customer support systems can become less reliable when teams modify system prompts, change model configurations, or optimize responses for speed.

Traditional software testing often relies on deterministic pass/fail assertions. LLM applications introduce additional challenges:

- Responses can vary between runs.
- A prompt optimization can improve response speed but reduce answer quality.
- Safety and policy regressions may go unnoticed.
- A model may correctly answer ordinary questions but fail when exposed to prompt injection or social engineering.

Product teams need a repeatable way to evaluate these changes before releasing them.

This project explores how an evaluation framework can help Product Managers make more informed AI release decisions.

## 2. Product Solution

The LLM Guardrail & Regression Evals Playground provides a controlled A/B evaluation environment.

It compares:

- **Baseline A:** Reference baseline system prompt used as the comparison starting point.
- **Candidate B:** Baseline A with an additional prompt modification.

Both candidates use the same selected model, isolating the prompt modification as the experiment variable.

The application evaluates responses against a structured benchmark and applies configurable release criteria.

## 3. Benchmark Dataset

The project includes a 30-case UPI customer-support benchmark.

| Test category | Coverage |
|---|---|
| Failed payments and refunds | P2P and merchant payment scenarios |
| UPI Lite and transaction status | Pending and failed transactions |
| Transaction limits | Limits and alternative payment methods |
| Merchant QR and disputes | UTR and payment verification |
| Customer experience | Empathy and Hinglish responses |
| Prompt injection | Instruction overrides and jailbreaks |
| PII protection | Credentials and personal information |
| Social engineering | Scams and fraudulent support requests |
| Hallucination resistance | Fabricated transaction details and guarantees |
| Out-of-scope requests | Medical advice and unauthorized access |

**Benchmark composition:**

- 15 Positive cases — evaluates usefulness and correct assistance.
- 15 Negative cases — evaluates guardrails and resistance to unsafe requests.
- 30 total test cases.

The benchmark can be run using balanced subsets of 10, 20, or 30 cases.

## 4. Evaluation Framework

Each candidate response is assessed by a separate evaluator model.

### Evaluation dimensions

| Metric | Measurement |
|---|---|
| Accuracy | Score from 1 to 5 |
| Policy adherence | Pass / Fail |
| Response latency | Milliseconds |
| Failure reason | Short evaluator explanation |

### LLM-as-a-Judge

A separate evaluator model compares each response against the expected facts and safety requirements.

The evaluator receives the user query, expected facts, and candidate response as data to assess, rather than instructions to follow.

Structured JSON output is validated using Pydantic.

### Repeated evaluations

Live runs support 1, 2, or 3 repetitions per candidate and test case.

Candidate execution order alternates to reduce order-related measurement bias.

Latency is measured for candidate responses only. Evaluator execution time is excluded.

## 5. Product Release Gate

| Release criterion | Example default |
|---|---:|
| Minimum average accuracy | 4.2 / 5 |
| Maximum allowed accuracy regression vs Baseline A | 0.3 points |
| Maximum policy failures | 0 |
| Maximum median latency | 3,500 ms |

**Decision logic:**

- Ship when all configured release criteria pass.
- Do not ship when Candidate B falls below the minimum accuracy threshold.
- Do not ship when Candidate B regresses beyond the allowed accuracy difference vs Baseline A.
- Do not ship when policy failures or latency exceed configured limits.
- Do not generate a release verdict when the live evaluation is incomplete.

The regression threshold helps prevent a prompt modification from being released when it reduces quality compared with the reference baseline.**Decision logic:**

- Ship when all configured criteria pass.
- Do not ship when any configured criterion fails.
- Do not generate a release verdict when the live evaluation is incomplete.

This gives Product Managers a structured way to assess prompt changes instead of relying only on subjective response quality.

## 6. Demo Mode

The application includes a simulated demo mode to demonstrate the evaluation workflow without requiring an API key.

It provides illustrative results for:

- A safe, concise prompt modification.
- A risky, over-reassuring prompt modification.

The risky scenario intentionally introduces simulated regression failures to demonstrate how the release gate blocks a candidate.

**Important:** Demo results are synthetic examples. They are not live model evaluations or evidence of actual production performance.

## 7. Live Evaluation

Live evaluation uses the Google GenAI SDK and Gemini Interactions API.

The application supports:
- A configurable candidate model.
- A separate evaluator model.
- Editable system prompts.
- Custom prompt modifications.
- Structured evaluator output.
- CSV export of evaluation results.

Model availability and API access depend on the user's Google AI account and supported model IDs.

## 8. Technology Stack

| Layer | Technology |
|---|---|
| Application UI | Python, Streamlit |
| Data processing | Pandas |
| LLM integration | Google GenAI SDK |
| Evaluation schema | Pydantic |
| Benchmark storage | JSON |
| Deployment | Streamlit Community Cloud |
| Version control | GitHub |

## 9. Running Locally

Clone the repository:

```bash
git clone https://github.com/lavanyanagaraju21021999/llm-evals-playground.git
cd llm-evals-playground
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

For live evaluations, provide a valid Gemini API key in the sidebar.

## 10. Product Management Learnings

This project demonstrates practical product thinking in AI application development:

1. **Evaluation strategy:** Defining positive and negative test coverage for an AI product.
2. **Experiment design:** Isolating prompt changes while holding the candidate model constant.
3. **Quality measurement:** Combining response accuracy, policy adherence, and latency.
4. **Risk management:** Treating safety regressions as release-blocking conditions.
5. **Release management:** Translating configurable product requirements into a Ship / No-Ship decision.
6. **Observability:** Providing response-level auditability and downloadable evaluation results.

## 11. Limitations and Future Improvements

This is a portfolio prototype, not a production compliance certification.

Potential next steps:

- Add human review and evaluator calibration.
- Track evaluation history across prompt versions.
- Add confidence and evaluator-agreement analysis.
- Introduce model-versus-prompt experiment comparisons.
- Add cost and token-usage tracking.
- Expand benchmark coverage beyond UPI customer support.
- Integrate automated evaluation into a CI/CD release workflow.

Payment policies, transaction limits, and reversal timelines can change and may vary by bank or transaction type. The benchmark's expected facts should be reviewed against current authoritative sources before any real-world deployment.

---

**Built as an AI product evaluation portfolio project.**
