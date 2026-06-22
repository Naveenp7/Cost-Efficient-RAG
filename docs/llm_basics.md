# LLM Basics: A Comprehensive Introduction to Large Language Models

## What Are Large Language Models?

Large Language Models (LLMs) are deep neural networks trained on massive text corpora to understand and generate human language. These models contain billions of parameters — numerical weights learned during training — that encode patterns of language including grammar, facts, reasoning abilities, and even aspects of common sense. Modern LLMs like GPT-4, LLaMA 3, Claude, and Gemini can perform a wide range of natural language tasks including question answering, summarization, translation, code generation, and creative writing.

The "large" in LLMs refers to both the model size (number of parameters) and the training data size. GPT-3 has 175 billion parameters, LLaMA 3 8B has 8 billion parameters, and the largest models exceed one trillion parameters. These models are trained on datasets containing trillions of tokens sourced from books, websites, academic papers, and code repositories.

## The Transformer Architecture

The transformer architecture, introduced in the 2017 paper "Attention Is All You Need" by Vaswani et al., is the foundation of all modern LLMs. Before transformers, recurrent neural networks (RNNs) and LSTMs were the dominant architectures for sequence modeling, but they suffered from difficulties in capturing long-range dependencies and could not be efficiently parallelized during training.

The transformer architecture consists of two main components: an encoder and a decoder. The encoder processes the input sequence and produces contextual representations, while the decoder generates the output sequence one token at a time. Models like BERT use only the encoder, models like GPT use only the decoder, and models like T5 use both.

Each transformer layer contains two sub-layers: a multi-head self-attention mechanism and a position-wise feed-forward network. Layer normalization and residual connections are applied around each sub-layer to stabilize training and enable deeper networks.

## Self-Attention Mechanism

Self-attention is the key innovation that makes transformers powerful. It allows each position in a sequence to attend to every other position, enabling the model to capture dependencies regardless of their distance in the text.

The self-attention computation works as follows: for each input token, three vectors are computed — a Query (Q), a Key (K), and a Value (V) — by multiplying the input embedding with learned weight matrices. The attention score between two positions is computed as the dot product of the query of one position with the key of the other, scaled by the square root of the key dimensionality. These scores are passed through a softmax function to produce attention weights, which are then used to compute a weighted sum of the value vectors.

Multi-head attention extends this by running multiple attention operations in parallel, each with different learned projections. This allows the model to attend to information from different representation subspaces simultaneously. For example, one head might focus on syntactic relationships while another captures semantic similarities.

The computational complexity of self-attention is O(n²) where n is the sequence length, which is why LLMs have maximum context lengths (e.g., 8192 tokens for LLaMA 3 8B). Various techniques like sparse attention, sliding window attention, and flash attention have been developed to reduce this cost.

## Tokenization

Before text can be processed by an LLM, it must be converted into numerical tokens through a process called tokenization. Modern LLMs use subword tokenization algorithms that break text into pieces smaller than words but larger than individual characters.

Byte Pair Encoding (BPE) is the most common tokenization method. It starts with individual characters and iteratively merges the most frequent adjacent pairs until a desired vocabulary size is reached. This allows the tokenizer to represent common words as single tokens while breaking rare or unknown words into smaller subword units.

SentencePiece is another popular tokenization framework that operates directly on raw text without pre-tokenization rules, making it language-agnostic. It supports both BPE and unigram language model tokenization.

The vocabulary size affects model efficiency: larger vocabularies mean fewer tokens per text (more efficient) but require more parameters in the embedding layer. Most modern LLMs use vocabulary sizes between 32,000 and 128,000 tokens.

## Pre-Training vs Fine-Tuning

LLM development typically follows a two-stage process: pre-training and fine-tuning.

Pre-training is the computationally expensive first stage where the model learns general language understanding from a massive, diverse text corpus. For decoder-only models (like GPT and LLaMA), pre-training uses a causal language modeling objective: predict the next token given all previous tokens. The model processes trillions of tokens during this stage, which can take weeks or months on thousands of GPUs. Pre-training costs can exceed millions of dollars for the largest models.

Fine-tuning adapts a pre-trained model to specific tasks or behaviors using a much smaller, curated dataset. Supervised Fine-Tuning (SFT) trains the model on input-output pairs demonstrating the desired behavior. Reinforcement Learning from Human Feedback (RLHF) further aligns the model with human preferences by training a reward model on human comparisons and using it to guide policy optimization. Direct Preference Optimization (DPO) is a newer alternative to RLHF that eliminates the need for a separate reward model.

Parameter-Efficient Fine-Tuning (PEFT) methods like LoRA (Low-Rank Adaptation) reduce the cost of fine-tuning by only updating a small number of additional parameters while keeping the original model weights frozen. LoRA typically adds less than 1% additional parameters and can be trained on a single GPU.

## Prompt Engineering

Prompt engineering is the practice of crafting input prompts to elicit desired behavior from LLMs without modifying the model's weights. It is the most accessible way to customize LLM behavior and requires no training infrastructure.

Zero-shot prompting provides only the task instruction without any examples. For instance: "Translate the following English text to French: Hello, how are you?" The model relies entirely on its pre-trained knowledge to perform the task.

Few-shot prompting includes a small number of input-output examples in the prompt before the actual query. This helps the model understand the expected format and behavior. For example, providing three examples of sentiment classification before asking the model to classify a new review. Research has shown that few-shot prompting can significantly improve performance on many tasks.

Chain-of-thought (CoT) prompting instructs the model to "think step by step" before providing a final answer. This technique has been shown to dramatically improve performance on reasoning and mathematical tasks by encouraging the model to break complex problems into intermediate steps.

System prompts set the overall behavior and persona of the model. They are typically placed at the beginning of the conversation and persist throughout the interaction. For example, a system prompt might instruct the model to "answer only based on the provided context" in a retrieval-augmented generation system.

## Inference and Serving

LLM inference — generating text from a trained model — involves several technical considerations. Autoregressive generation produces one token at a time, where each new token depends on all previously generated tokens. This sequential nature makes generation inherently slower than encoding.

Key inference optimization techniques include KV-cache (caching key and value tensors from previous positions to avoid redundant computation), batching (processing multiple requests simultaneously), quantization (reducing model weights from 16-bit to 8-bit or 4-bit to reduce memory usage and increase throughput), and speculative decoding (using a smaller draft model to propose multiple tokens that the larger model then verifies in parallel).

Inference serving platforms like vLLM, TGI (Text Generation Inference), and Groq's LPU hardware optimize these techniques to achieve high throughput and low latency. Groq's Language Processing Unit (LPU) achieves particularly low latency (often under 200 milliseconds for the first token) by using a deterministic, synchronous architecture that eliminates the memory bandwidth bottleneck of traditional GPUs.

Temperature is a key generation parameter that controls randomness. A temperature of 0.0 produces deterministic, greedy decoding (always selecting the highest-probability token), while higher temperatures increase randomness and creativity. For factual tasks like RAG, a temperature of 0.0 is typically preferred to ensure reproducibility and reduce hallucination risk.
