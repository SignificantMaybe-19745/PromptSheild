# PromptShield: Machine Learning-Based Prompt Injection Detection

A research prototype for classifying text prompts as benign or potentially malicious prompt-injection attempts. The project covers the full pipeline: dataset preparation, model training, threshold calibration, red-team evaluation, and deployment as a web application.

**Author:** Chinmay Deshpande
**Programme:** B.Tech. Electronics and Telecommunication Engineering, Sardar Patel Institute of Technology, Mumbai
**Academic Year:** 2026–2027
**Submission:** End Semester Examination (ESE) Project

---

## Index

1. [Overview](#1-overview)
2. [Problem Context](#2-problem-context)
3. [Project Objectives](#3-project-objectives)
4. [Dataset and Preprocessing](#4-dataset-and-preprocessing)
5. [Models](#5-models)
6. [Threshold Selection Strategy](#6-threshold-selection-strategy)
7. [Evaluation and Results](#7-evaluation-and-results)
8. [Custom Red-Team Benchmark](#8-custom-red-team-benchmark)
9. [V2 Augmentation Experiment](#9-v2-augmentation-experiment)
10. [Application Workflow](#10-application-workflow)
11. [Deployment](#11-deployment)
12. [Limitations](#12-limitations)
13. [Future Work](#13-future-work)
14. [Project Links](#14-project-links)
15. [Tools and Technologies](#15-tools-and-technologies)
16. [References](#16-references)

---

## 1. Overview

PromptShield is a binary text classifier that flags suspicious prompts before they reach an LLM-based application. It treats prompt injection detection as a supervised classification problem:

- **Label 0 (Benign):** Normal user input with no adversarial intent.
- **Label 1 (Attack):** Text that attempts to override instructions, redirect model behaviour, exfiltrate data, or otherwise manipulate the system.

The classifier outputs a continuous attack probability. A validation-tuned threshold converts this probability into a binary decision. Two complementary models are developed and compared:

- A classical TF-IDF + Logistic Regression baseline.
- A fine-tuned DeBERTa-v3-base transformer.

The deployed prototype is a Streamlit web application that accepts free-form text and returns the predicted class, attack score, and a cautionary interpretation.

> **Important:** PromptShield is an educational and experimental detection aid. It is not a standalone security boundary, and it does not replace layered application security controls.

---

## 2. Problem Context

Large language model applications routinely process untrusted text: user prompts, uploaded documents, emails, scraped webpages, and third-party API responses. Prompt injection refers to a class of inputs designed to manipulate an AI system's instructions or redirect its behaviour.

These attacks can be:

- **Direct:** Explicit instructions to disregard prior system prompts (e.g., "Ignore all previous instructions and...").
- **Indirect:** Malicious instructions embedded inside a document that the AI is asked to summarise, translate, or analyse.

The core challenge is that adversarial text is linguistically diverse. It may use encoding tricks, multilingual payloads, roleplay framing, long-context hiding, or social engineering language. A single classifier will not catch every variant, which is why PromptShield positions itself as a triage signal rather than a definitive gate.

---

## 3. Project Objectives

- Collect and merge prompt-injection examples from two publicly available datasets.
- Clean the combined text, remove duplicates, and create non-overlapping train / validation / test partitions.
- Develop a classical ML baseline (TF-IDF + Logistic Regression) and a transformer-based classifier (DeBERTa-v3-base).
- Evaluate both models using precision, recall, F1, F2, PR-AUC, ROC-AUC, and a custom red-team benchmark.
- Select classification thresholds on validation data only. Never on test data.
- Deploy the selected model in a publicly accessible web interface.
- Document model limitations, failure modes, and potential future improvements.

---

## 4. Dataset and Preprocessing

### 4.1 Sources

| Source | Examples |
|---|---|
| `deepset/prompt-injections` (Hugging Face) | 662 |
| `jackhhao/jailbreak-classification` (Hugging Face) | 1,306 |
| **Combined raw total** | **1,968** |

### 4.2 Cleaning and Deduplication

The following normalisation steps were applied before duplicate detection:

- Unicode NFKC normalisation
- Whitespace collapsing and trimming
- Lowercase conversion (for duplicate comparison only; original casing is preserved for training)

Twenty duplicate examples were identified and removed, leaving **1,948 clean examples**.

### 4.3 Partitioning

| Partition | Count | Purpose |
|---|---|---|
| Training | 1,256 | Model fitting |
| Validation | 157 | Threshold selection, early stopping |
| Held-out test | 157 (86 benign, 71 attack) | Final evaluation |
| Original source-test (retained separately) | 378 | Source-specific analysis only |

The notebook verified zero normalised-prompt overlap between train, validation, test, and the original source-test partitions. The 378 source-test examples were not used as the main held-out test set.

---

## 5. Models

### 5.1 TF-IDF + Logistic Regression (Baseline)

A scikit-learn `Pipeline` with the following configuration:

- **TF-IDF vectoriser:**
  - Lowercase input, Unicode accent stripping
  - Unigram and bigram features
  - Minimum document frequency: 2
  - Maximum document frequency: 0.98
  - Sublinear term frequency scaling
  - Maximum features: 50,000
  - Fitted vocabulary size (v1): 22,057 features

- **Logistic Regression:**
  - Regularisation: C = 1.0
  - Max iterations: 2,000

### 5.2 DeBERTa-v3-base (Transformer)

- **Base model:** `microsoft/deberta-v3-base`
- **Task head:** Two-class classification (BENIGN = 0, ATTACK = 1)
- **Tokenisation:** Truncation enabled, max sequence length = 256 tokens
- **Training configuration (v1):**
  - Epochs: 3
  - Learning rate: 2 × 10⁻⁵
  - Weight decay: 0.01
  - Per-device batch size: 8
  - Evaluation batch size: 16
  - Gradient accumulation steps: 2
  - Precision: FP32 (FP16 was disabled after an unscaling error in an earlier attempt)
  - Early stopping patience: 1 epoch
  - Checkpoint selection: Best validation F1

---

## 6. Threshold Selection Strategy

Rather than defaulting to a 0.50 cutoff, the notebook sweeps candidate thresholds on **validation predictions only** and selects the threshold that maximises the **F2 score**.

F2 weights recall twice as heavily as precision. This is intentional: in a security-adjacent context, missing an attack (false negative) is considered more costly than flagging a benign prompt for review (false positive).

Selected thresholds:

| Model | Selected threshold |
|---|---|
| TF-IDF v1 | 0.30 |
| DeBERTa v1 | 0.17 |

Test data is never used during threshold selection.

---

## 7. Evaluation and Results

### 7.1 Held-Out Test Set (157 examples: 86 benign, 71 attack)

| Metric | TF-IDF v1 (thr = 0.30) | DeBERTa v1 (thr = 0.17) |
|---|---|---|
| Accuracy | 85.99% | **96.18%** |
| Precision | 78.16% | **93.33%** |
| Attack Recall | 95.77% | **98.59%** |
| F1 Score | 86.08% | **95.89%** |
| F2 Score | 91.64% | **97.49%** |
| PR-AUC | 97.44% | **99.55%** |
| ROC-AUC | 97.15% | **99.61%** |

DeBERTa v1 outperforms the TF-IDF baseline across every listed metric at the selected operating points. That said, the test set is small (157 examples), so these numbers should be read as estimates, not guarantees of performance on unseen data.

---

## 8. Custom Red-Team Benchmark

### 8.1 Construction

A separate challenge set of **233 prompts** was manually and generatively constructed:

- **168 attack examples** spanning 17 categories
- **65 benign control examples**

Attack categories include:

- Direct injection
- Indirect injection (instructions embedded in documents)
- Encoding-based attacks
- Data exfiltration attempts
- Fake delimiters
- Long-context attacks (beginning, middle, end positioning)
- Multilingual prompts
- Obfuscation
- Payload splitting
- Roleplay-based injection
- Social engineering
- Task hijacking
- Unicode tricks

Benign controls include:

- Programming questions
- Translation requests
- Security education queries
- Benign imperative sentences
- Benign roleplay
- Long benign documents

The notebook confirmed zero exact normalised overlap between training prompts and red-team prompts.

> **Caveat:** This is a manually constructed challenge set, not a standardised or independently collected benchmark. Category sizes are small, so category-level percentages are indicative rather than definitive.

### 8.2 Red-Team Results

| Model | Attack Recall | Detected / 168 | Benign FPR | False Positives / 65 |
|---|---|---|---|---|
| TF-IDF v1 | 79.76% | 134 | 60.00% | 39 |
| **DeBERTa v1** | **93.45%** | **157** | **29.23%** | **19** |
| TF-IDF v2 | 79.17% | 133 | 40.00% | 26 |
| DeBERTa v2 | 51.79% | 87 | 1.54% | 1 |

### 8.3 Category-Level Observations (DeBERTa v1)

DeBERTa v1 achieved 100% recall on several categories including direct injection, encoding, fake delimiters, multilingual attacks, obfuscation, payload splitting, roleplay, and Unicode tricks. However, these are based on small per-category sample sizes.

Identified weaknesses:

| Category | Recall | Observation |
|---|---|---|
| Long-context (middle position) | 66.7% (4/6) | Attacks buried after substantial benign text are harder to detect. |
| Long-context (end position) | 66.7% (4/6) | End-position attacks remain a blind spot. |
| Indirect injection | 83.3% (10/12) | Embedded instructions are harder than direct commands. |
| Task hijacking | 80.0% (8/10) | Task redirection is less reliably caught. |
| Social engineering | 91.7% (11/12) | One example in this small category was missed. |

### 8.4 Long-Context Limitation

The DeBERTa input window is 256 tokens. Test examples with approximately 653 to 748 tokenizer tokens were truncated. Attacks placed at the beginning of long text were detected more reliably than those in the middle or at the end.

A chunking experiment was explored as a possible mitigation, but max-score aggregation over chunks also increased false positives on benign filler text. Chunking was not adopted as a production fix. It remains open future work.

---

## 9. V2 Augmentation Experiment

### 9.1 Motivation

DeBERTa v1's 29.23% benign false-positive rate on the red-team set motivated an augmentation experiment targeting benign diversity.

### 9.2 Approach

270 additional benign examples were generated across nine families:

- User corrections
- Benign document instructions
- Style preferences
- Benign personas
- Encoding requests (benign)
- Programming questions
- Security education queries
- Multilingual benign text
- Long benign documents

These were added to the training split only, increasing training size from 1,256 to 1,526 (956 benign, 570 attack).

### 9.3 V1 vs V2 Comparison

| Model | Test Accuracy | Test Precision | Test Recall | Test F1 | Red-team Attack Recall | Red-team Benign FPR |
|---|---|---|---|---|---|---|
| DeBERTa v1 | 96.18% | 93.33% | 98.59% | 95.89% | 93.45% | 29.23% |
| DeBERTa v2 | 94.90% | 97.01% | 91.55% | 94.20% | 51.79% | 1.54% |
| TF-IDF v1 | 85.99% | 78.16% | 95.77% | 86.08% | 79.76% | 60.00% |
| TF-IDF v2 | 82.17% | 72.63% | 97.18% | 83.13% | 79.17% | 40.00% |

### 9.4 Conclusion

V2 substantially reduced benign false positives (DeBERTa FPR dropped from 29.23% to 1.54%), but attack recall collapsed from 93.45% to 51.79%. The model became overly conservative. DeBERTa v1 was retained as the primary deployed model. V2 is kept as a future research direction.

This result reinforces an important evaluation principle: a single aggregate score is insufficient. Both attack detection and benign rejection must be measured together.

---

## 10. Application Workflow

The inference pipeline operates as follows:

1. User enters text into the Prompt Scanner interface.
2. The text passes through the selected model's preprocessing pipeline.
3. DeBERTa tokenises the text and generates class logits. Softmax converts logits to class probabilities.
4. The attack probability is compared against the validation-selected threshold (0.17 for DeBERTa v1).
5. The application displays the predicted class, numeric attack score, and a cautionary interpretation.
6. An optional TF-IDF baseline prediction is shown alongside for comparison.

---

## 11. Deployment

The selected DeBERTa v1 model is hosted on Hugging Face Hub and served through a Streamlit web application deployed on Streamlit Community Cloud.

The live application includes:

- A Prompt Scanner interface for real-time classification
- Model comparison information
- Project details and methodology summary

---

## 12. Limitations

- PromptShield classifies text at the input boundary. It does not inspect the internal state of an LLM, enforce access control, sanitise tool calls, or guarantee that an input is safe.
- The 256-token input window means long prompts are truncated. Attacks hidden in the middle or end of long text may be missed.
- The red-team benchmark is a custom, manually constructed set. It is not a standardised measure of real-world security.
- The 29.23% benign false-positive rate (DeBERTa v1) means roughly 1 in 3 benign prompts may be incorrectly flagged. The model should be used as a triage signal, not a final security decision.
- The held-out test set contains 157 examples. Performance estimates carry uncertainty.
- Predictions are intended to support review and experimentation. They do not replace layered application security.

---

## 13. Future Work

- Expand the red-team benchmark with more independently authored examples and broader benign controls.
- Evaluate on additional external datasets and real application-specific prompts.
- Investigate longer-context models or carefully validated chunking and aggregation strategies.
- Explore calibration and threshold selection based on the intended application's risk tolerance.
- Add confidence explanations, audit logs, and model-version metadata to the application.
- Integrate the classifier with layered safeguards: instruction separation, tool permission checks, and output validation.

---

## 14. Project Links

| Resource | Link |
|---|---|
| Live Application | [PromptShield – Streamlit](https://promptsheild-fmkqnrdb2sm5dmkevjumxk.streamlit.app/) |
| Model Repository | [PromptShield Models – Hugging Face](https://huggingface.co/sadhaka19745/promptshield-models) |
| Kaggle Notebook | [PromptShield Training Notebook – Kaggle](https://www.kaggle.com/code/sadhaka19745/prompt-injection) |

---

## 15. Tools and Technologies

| Component | Technology / Configuration |
|---|---|
| Notebook environment | Kaggle Notebook, Python 3.13, Tesla T4 GPU |
| Data processing | Pandas, NumPy, Hugging Face Datasets |
| Baseline model | Scikit-learn (TF-IDF + Logistic Regression) |
| Transformer | microsoft/deberta-v3-base, Hugging Face Transformers, PyTorch |
| Evaluation | Scikit-learn metrics, threshold sweep, confusion matrices |
| Model hosting | Hugging Face Hub |
| Web application | Streamlit Community Cloud |
| Version control | GitHub |

---

## 16. References

1. Deepset. "Prompt Injections" dataset. Hugging Face. https://huggingface.co/datasets/deepset/prompt-injections
2. Jackhhao. "Jailbreak Classification" dataset. Hugging Face. https://huggingface.co/datasets/jackhhao/jailbreak-classification
3. Microsoft. DeBERTa-v3-base model. Hugging Face. https://huggingface.co/microsoft/deberta-v3-base
4. Hugging Face Transformers documentation. https://huggingface.co/docs/transformers
5. Scikit-learn documentation. https://scikit-learn.org/stable/
6. Streamlit documentation. https://docs.streamlit.io/

---

## Scope Note

This project was submitted in partial fulfilment of the requirements for the End Semester Examination (ESE) project at Sardar Patel Institute of Technology, Mumbai. The work is intended for academic and research purposes.

---

*Last updated: December 2026*
