# Fresh Air Corpus Analysis & Interview Coach

<p align="center">
  <a href="https://whit3rabbit.github.io/freshair-analysis/">
    <img src="assets/screenshot.png" alt="Fresh Air Corpus Explorer Screenshot" width="850">
  </a>
  <br>
  <a href="https://whit3rabbit.github.io/freshair-analysis/"><strong>🌐 Live Visualization Website & Corpus Explorer</strong></a>
  <br>
  <a href="https://huggingface.co/datasets/cowWhySo/freshair-corpus"><strong>🤗 Fresh Air Dataset on Hugging Face</strong></a>
</p>

---

An in-depth analysis of NPR's *Fresh Air* (hosted by Terry Gross) covering nearly a decade of interviews (2017–2026). 

This project studies how one of the world's most celebrated interviewers listens, responds, and guides conversations. It produces:
1. **An Interactive Data Explorer (Website):** Visualizes emotion timelines, conversation arcs, and interviewing trends across over 1,000 episodes.
2. **An AI Interview Coach (`freshair-coach`):** A Claude Code skill and lightweight model that predicts how Terry Gross would respond to a guest's statement (her tone, question type, empathy, and follow-up length) and forecasts how the guest will react.
3. **A Curated Conversational Dataset:** Over 37,000 structured interview exchanges labeled with emotions and dialogue acts, hosted on Hugging Face.

---

## Table of Contents

- [Live Explorer & Tools](#live-explorer--tools)
- [Quickstart](#quickstart)
- [Repository Layout](#repository-layout)
- [Dataset Details](#dataset-details)
- [How the Pipeline Works](#how-the-pipeline-works)
- [Machine Learning & Model Training](#machine-learning--model-training)
- [The `freshair-coach` Skill](#the-freshair-coach-skill)
- [Downloading the Dataset & Reproducing](#downloading-the-dataset--reproducing)
- [License](#license)

---

## Live Explorer & Tools

- **[Live Corpus Explorer](https://whit3rabbit.github.io/freshair-analysis/):** Browse per-episode emotion timelines, see how interview mood shifts over time, and explore Terry's conversational habits by year. (See [`docs/README.md`](docs/README.md) for details).
- **[Interview Coach Skill](.claude/skills/freshair-coach/):** Designed to help interviewers, journalists, and podcast hosts prepare questions and rehearse interviews. Give it a guest's answer, and it suggests what Terry Gross would likely do next based on real data.
- **[Pipeline Driver Skill](.claude/skills/freshair-pipeline/):** Automates running, testing, and verifying the data processing stages end-to-end.

---

## Quickstart

### 1. Set Up Environment
Ensure you have Python 3.14 installed and activate the virtual environment:

```bash
# Activate the virtual environment
source .venv/bin/activate
```

### 2. Run a Pipeline Smoke Test
Verify the data processing pipeline on a sample of episodes:

```bash
bash .claude/skills/freshair-pipeline/smoke.sh
```

### 3. Ask the Interview Coach
Get a prediction for how Terry Gross would follow up to a guest's response:

```bash
.venv/bin/python .claude/skills/freshair-coach/scripts/predict.py split \
  --guest-text "It was the hardest moment of my career. I didn't know if the company would survive."
```

---

## Repository Layout

| Directory / File | Description |
|---|---|
| [`freshair_data/`](freshair_data/) | Raw transcript data (downloaded from [Hugging Face](https://huggingface.co/datasets/cowWhySo/freshair-corpus)). Contains 1,071 parsed episodes spanning 2017–2026. |
| [`analysis/scripts/`](analysis/scripts/) | Numbered Python pipeline scripts (`00` to `13`) that clean data, score emotions, classify dialogue acts, and build training datasets. |
| [`analysis/data/`](analysis/data/) | Processed artifacts, summary reports, and training splits. See [`analysis/data/README.md`](analysis/data/README.md) for schema details. |
| [`colab/`](colab/) | Google Colab notebooks for Exploratory Data Analysis (EDA) and neural network training. |
| [`docs/`](docs/) | Static files powering the [GitHub Pages Corpus Explorer](https://whit3rabbit.github.io/freshair-analysis/). |
| [`.claude/skills/freshair-coach/`](.claude/skills/freshair-coach/) | The ready-to-use AI interview coach skill and inference runtime. |
| [`policy_engine/`](policy_engine/) | Rule-based interview phrasing templates and wording style rules. |

---

## Dataset Details

The dataset is hosted on [Hugging Face](https://huggingface.co/datasets/cowWhySo/freshair-corpus).

- **Raw Corpus (`dialogue_clean.jsonl`):** 1,071 parsed episodes containing 118,048 speaker turns (54,181 Guest, 43,072 Terry Gross, 17,704 Audio Cues, 3,085 Guest Hosts).
- **Final Training Dataset (`freshair_training_dialogue_acts.jsonl`):** 37,271 conversational exchanges across 1,066 episodes. Each row pairs a guest turn with Terry Gross's response and the subsequent outcome.
- **Canonical Splits (`episode_splits.json`):** An 80/10/10 train/validation/test split grouped by episode (852 train / 107 validation / 107 test episodes) so that conversations remain intact.

---

## How the Pipeline Works

The analysis pipeline processes the raw text in clear, sequential stages:

```
Raw Transcripts (NPR)
       │
       ▼
[00] Cleaning & Deduplication
       │
       ▼
[01-04] Emotion & Sentiment Scoring (GoEmotions: 28 emotion categories)
       │
       ▼
[06] Emotional Arc & Trajectory Modeling
       │
       ▼
[08] Dataset Assembly (Pairs Guest Turn ➔ Terry's Action ➔ Guest Outcome)
       │
       ▼
[09-10] AI Verification & Dialogue Act Labeling (Questions, Pivots, Empathy)
       │
       ▼
[11-13] Feature Preparation & Web Explorer Aggregations
```

- **Data Cleaning (Phase 0):** Resolves missing episode IDs and standardizes speaker turns.
- **Emotion Profiling (Phases 1–3):** Analyzes conversational mood and scores 28 fine-grained emotions using the GoEmotions RoBERTa model.
- **Dataset Assembly (Phase 4):** Restructures transcripts into exchange pairs: `{Guest State (X) ➔ Interviewer Action (Y_interviewer) ➔ Next Guest State (Y_interviewee)}`.
- **Dialogue Act Classification (Phases 5–6):** Tags sentences with conversational intents (e.g., direct questions, topic pivots, empathy, background statements).
- **Feature Extraction & Web Export (Phases 7 & 13):** Generates 77 tabular features for model training and exports aggregated trends for the web explorer.

---

## Machine Learning & Model Training

The modeling pipeline in [`colab/freshair_training_nn.ipynb`](colab/freshair_training_nn.ipynb) predicts Terry Gross's conversational decisions based on the guest's current emotional and conversational state.

### 1. Model Inputs (77 Features + Trajectory)
- **Guest Emotion Signals:** Scores across 28 GoEmotions categories and overall valence (positive/negative/neutral).
- **Conversation Tempo & Context:** Word counts, dialogue act breakdown, and previous turn context.
- **Emotional Trajectory:** A 10-step sequence tracking how the guest's emotional state evolved leading up to this turn.

### 2. Model Outputs (7 Multi-Task Heads)
1. **Interviewer Role:** Whether Terry asks a question, makes a framing statement, introduces a clip, or probes deeper.
2. **Style Flags:** Probability of expressing empathy, using hedge words, pivoting the topic, or asking a direct question.
3. **Response Length:** Predicted word count band (very short, short, medium, long, very long).
4. **Dialogue Act Mix:** The predicted proportion of questions vs. statements.
5. **Next Guest Valence:** Forecast of the guest's emotional positivity/negativity on their next turn.
6. **Next Guest Heavy Emotion:** Forecast of whether the guest will discuss heavy/serious themes next.
7. **Next Guest Response Length:** Predicted length band of the guest's upcoming answer.

### 3. Lightweight & Fast Inference
- **Architecture:** A lightweight GRU + Multi-Layer Perceptron (< 1 million parameters).
- **Ultra-Fast Deployment:** The trained model exports to a standalone `numpy_model.py` that runs in **0.1–0.5 milliseconds** on a standard CPU with **zero PyTorch dependencies**.

---

## The `freshair-coach` Skill

The `freshair-coach` skill puts this model to practical use. Rather than writing a script for you, it serves as a real-time sounding board:

1. **Input:** You enter what the guest just said.
2. **Analysis:** The model calculates the emotional state and forecasts Terry Gross's likely interviewing move.
3. **Guidance:** It provides a "Coach Card" recommending:
   - Whether to probe, pivot, or empathize.
   - Recommended response length.
   - Corpus-inspired phrasing suggestions (openers, transition phrases, and words to avoid).
   - What reaction to anticipate from the guest.

### Running the Coach
- **CLI Mode (Default):** Run `.venv/bin/python .claude/skills/freshair-coach/scripts/predict.py split --guest-text "..."`
- **Fast MCP Server Mode:** Run `python3 .claude/skills/freshair-coach/scripts/mcp_server.py` to keep the model warm in memory for sub-second responses during long rehearsal sessions.

---

## Downloading the Dataset & Reproducing

The raw transcripts and pre-built training data can be downloaded using the Hugging Face CLI:

```bash
# 1. Download the corpus repository
huggingface-cli download cowWhySo/freshair-corpus --repo-type dataset \
  --local-dir freshair-corpus-download

# 2. Copy the raw transcripts into freshair_data/
cp freshair-corpus-download/freshair_data/*.json* freshair_data/

# 3. Copy the processed training files into analysis/data/
cp freshair-corpus-download/analysis_data/*.jsonl analysis/data/
```

To run individual pipeline stages locally:
```bash
# Example: Prepare training features
python3 analysis/scripts/12_prepare_training_features.py

# Example: Generate trends for the web explorer
python3 analysis/scripts/13_interviewer_trends.py
```

---

## License

- **Code:** Licensed under the [BSD Zero Clause License (0BSD)](LICENSE)—free to use, modify, and distribute without restriction.
- **Transcript Data:** Transcript data belongs to [NPR](https://www.npr.org/) and is used for research and educational analysis.
