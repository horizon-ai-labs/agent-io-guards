---
title: README
emoji: 🛡️
colorFrom: blue
colorTo: gray
sdk: static
pinned: false
---

# Horizon Labs

Small, open, multilingual models for LLM applications, search and agents. Every model is **Apache-2.0**, trained only on data
that allows commercial use, ships **ONNX + transformers.js** files for CPU and the browser, and has a model card that
reports results against other open models, including where ours are worse.

| Model | What it does | Sizes |
|---|---|---|
| **Prompt Injection Guard** | detects direct and indirect prompt injection and jailbreaks | [small](https://huggingface.co/Horizon-Labs/prompt-injection-guard-small) · [base](https://huggingface.co/Horizon-Labs/prompt-injection-guard-base) · [large](https://huggingface.co/Horizon-Labs/prompt-injection-guard-large) |
| **PII Redactor** | finds personal data and secrets (29 types, 30+ languages) for redaction | [small](https://huggingface.co/Horizon-Labs/pii-redactor-small) · [base](https://huggingface.co/Horizon-Labs/pii-redactor-base) |
| **Multilingual NER** | finds people, organizations, locations and other names in 61 languages; same labels as bert-base-NER | [small](https://huggingface.co/Horizon-Labs/multilingual-ner-small) · [base](https://huggingface.co/Horizon-Labs/multilingual-ner-base) |
| **Content Safety Guard** | flags unsafe prompts and LLM responses, with 15 harm categories | [small](https://huggingface.co/Horizon-Labs/content-safety-guard-small) · [base](https://huggingface.co/Horizon-Labs/content-safety-guard-base) |
| **Phishing & Scam Detector** | flags phishing, scams and spam in emails, SMS and chats in many languages | [base](https://huggingface.co/Horizon-Labs/phishing-scam-detector-base) |
| **Multilingual Toxicity** | Detoxify-style toxic-comment labels (toxicity, insult, threat, ...) in 34 languages | [small](https://huggingface.co/Horizon-Labs/multilingual-toxicity-small) · [base](https://huggingface.co/Horizon-Labs/multilingual-toxicity-base) |
| **Multilingual Hate Speech** | hate speech and the targeted group (race, religion, origin, gender, sexuality, age, disability) in ~50 languages | [base](https://huggingface.co/Horizon-Labs/multilingual-hate-speech-base) |
| **Educational-Quality Classifier** | FineWeb-Edu style 0-5 educational score for web pages in 66 languages, for pretraining-data filtering | [small](https://huggingface.co/Horizon-Labs/multilingual-edu-classifier-small) · [base](https://huggingface.co/Horizon-Labs/multilingual-edu-classifier-base) |
| **Prompt Task & Complexity** | task type (11) and complexity scores of LLM prompts in 100+ languages, for routing and data analysis | [small](https://huggingface.co/Horizon-Labs/multilingual-prompt-task-complexity-small) · [base](https://huggingface.co/Horizon-Labs/multilingual-prompt-task-complexity-base) |
| **Web Topic & Format** | WebOrganizer's 24 topics + 24 formats for web pages in 66 languages, for pretraining-data curation | [small](https://huggingface.co/Horizon-Labs/multilingual-web-topic-format-small) · [base](https://huggingface.co/Horizon-Labs/multilingual-web-topic-format-base) |
| **Question vs Statement** | question vs statement / keyword query in 66 languages, no question mark needed; multilingual drop-in for Haystack's query router | [small](https://huggingface.co/Horizon-Labs/multilingual-question-vs-statement-small) |
| **Keyword vs Question Query** | keyword query vs natural language in ~50 languages (BM25 vs dense routing); multilingual drop-in for Haystack's keyword router | [small](https://huggingface.co/Horizon-Labs/multilingual-keyword-vs-question-small) |
| **NCII Guard** | blocks image-editing requests that undress or sexualise a person in a photo, in 70 languages (adults; not a CSAM classifier) | [base](https://huggingface.co/Horizon-Labs/multilingual-ncii-guard-base) |
| **Hallucination Guard** | checks whether an answer is supported by its source (RAG, summaries) | [small](https://huggingface.co/Horizon-Labs/hallucination-guard-small) · [base](https://huggingface.co/Horizon-Labs/hallucination-guard-base) |
| **Language Detection** | identifies the language of text among 183 languages, including short strings | [small](https://huggingface.co/Horizon-Labs/language-detection-small) |
| **Punctuation Restoration** | restores . , ? : - in unpunctuated text such as ASR transcripts, in 88 languages | [small](https://huggingface.co/Horizon-Labs/punctuation-restoration-small) · [base](https://huggingface.co/Horizon-Labs/punctuation-restoration-base) |
| **Punctuation + Truecasing** | restores punctuation and capital letters in lowercase text (ASR output) in 88 languages | [small](https://huggingface.co/Horizon-Labs/multilingual-punctuation-truecase-small) · [base](https://huggingface.co/Horizon-Labs/multilingual-punctuation-truecase-base) |
| **Multilingual Sentiment** | negative / neutral / positive for reviews, posts and messages in many languages | [small](https://huggingface.co/Horizon-Labs/multilingual-sentiment-small) · [base](https://huggingface.co/Horizon-Labs/multilingual-sentiment-base) |
| **Multilingual Review Stars** | 1-5 star rating of product, hotel, app and book reviews in ~35 languages; same labels as nlptown's model | [small](https://huggingface.co/Horizon-Labs/multilingual-review-stars-small) · [base](https://huggingface.co/Horizon-Labs/multilingual-review-stars-base) |
| **Multilingual Emotions** | the 28 GoEmotions labels (joy, anger, gratitude, fear, ...) in 36 languages, multi-label | [small](https://huggingface.co/Horizon-Labs/multilingual-emotions-small) · [base](https://huggingface.co/Horizon-Labs/multilingual-emotions-base) |
| **Multilingual Basic Emotions** | anger / disgust / fear / joy / neutral / sadness / surprise in ~35 languages; same labels as j-hartmann's English model | [base](https://huggingface.co/Horizon-Labs/multilingual-basic-emotions-base) |
| **Multilingual Reranker** | reranks search results for RAG in 40+ languages (distilled from Qwen3-Reranker-4B) | [small](https://huggingface.co/Horizon-Labs/multilingual-reranker-small) · [base](https://huggingface.co/Horizon-Labs/multilingual-reranker-base) |
| **Multilingual Embedding** | sentence/passage embeddings in ~90 languages, compatible with bge-m3 vectors | [small](https://huggingface.co/Horizon-Labs/multilingual-embedding-small) · [base](https://huggingface.co/Horizon-Labs/multilingual-embedding-base) |
| **Multilingual Zero-Shot Classifier** | classifies text in 30+ languages into any labels you give it | [small](https://huggingface.co/Horizon-Labs/multilingual-zeroshot-small) · [base](https://huggingface.co/Horizon-Labs/multilingual-zeroshot-base) · [large](https://huggingface.co/Horizon-Labs/multilingual-zeroshot-large) |

Small = 141M and base = 308M parameters (mmBERT backbones, 8k context); large = 568M (bge-m3).

**Try them in your browser** (nothing is uploaded): [prompt injection](https://huggingface.co/spaces/Horizon-Labs/prompt-injection-guard) ·
[PII](https://huggingface.co/spaces/Horizon-Labs/pii-redactor) · [NER](https://huggingface.co/spaces/Horizon-Labs/multilingual-ner) · [NCII guard](https://huggingface.co/spaces/Horizon-Labs/multilingual-ncii-guard) · [phishing & scams](https://huggingface.co/spaces/Horizon-Labs/phishing-scam-detector) · [content safety](https://huggingface.co/spaces/Horizon-Labs/content-safety-guard) ·
[groundedness](https://huggingface.co/spaces/Horizon-Labs/hallucination-guard) · [zero-shot](https://huggingface.co/spaces/Horizon-Labs/multilingual-zeroshot) ·
[language detection](https://huggingface.co/spaces/Horizon-Labs/language-detection) ·
[punctuation](https://huggingface.co/spaces/Horizon-Labs/punctuation-restoration) ·
[punctuation + truecasing](https://huggingface.co/spaces/Horizon-Labs/multilingual-punctuation-truecase) ·
[sentiment](https://huggingface.co/spaces/Horizon-Labs/multilingual-sentiment) ·
[emotions](https://huggingface.co/spaces/Horizon-Labs/multilingual-emotions) ·
[reranker](https://huggingface.co/spaces/Horizon-Labs/multilingual-reranker) ·
[embedding search](https://huggingface.co/spaces/Horizon-Labs/multilingual-embedding) ·
[toxicity](https://huggingface.co/spaces/Horizon-Labs/multilingual-toxicity) ·
[hate speech](https://huggingface.co/spaces/Horizon-Labs/multilingual-hate-speech) ·
[educational quality](https://huggingface.co/spaces/Horizon-Labs/multilingual-edu-classifier) ·
[prompt task & complexity](https://huggingface.co/spaces/Horizon-Labs/multilingual-prompt-task-complexity) ·
[web topic & format](https://huggingface.co/spaces/Horizon-Labs/multilingual-web-topic-format) ·
[question vs statement](https://huggingface.co/spaces/Horizon-Labs/multilingual-question-vs-statement) ·
[keyword vs question](https://huggingface.co/spaces/Horizon-Labs/multilingual-keyword-vs-question)

**Data and evaluation**: [prompt-injection eval suite](https://huggingface.co/datasets/Horizon-Labs/prompt-injection-eval-suite) ·
[injection detector leaderboard](https://huggingface.co/spaces/Horizon-Labs/prompt-injection-leaderboard) ·
[content safety leaderboard](https://huggingface.co/spaces/Horizon-Labs/content-safety-leaderboard) ·
[zero-shot leaderboard](https://huggingface.co/spaces/Horizon-Labs/multilingual-zeroshot-leaderboard) ·
[reranking & retrieval leaderboard](https://huggingface.co/spaces/Horizon-Labs/multilingual-retrieval-leaderboard) ·
[multilingual zero-shot training data](https://huggingface.co/datasets/Horizon-Labs/multilingual-zeroshot-synthetic) ·
[GoEmotions in 35 languages](https://huggingface.co/datasets/Horizon-Labs/go-emotions-multilingual) ·
[Civil Comments in 33 languages](https://huggingface.co/datasets/Horizon-Labs/civil-comments-multilingual) ·
[reranker distillation data](https://huggingface.co/datasets/Horizon-Labs/multilingual-rerank-distill)

Training, data and evaluation code: [github.com/horizon-ai-labs/agent-io-guards](https://github.com/horizon-ai-labs/agent-io-guards).
Questions and bug reports are welcome in each model's Community tab.
