"""
Experiment 4: Text Summarization and Question Answering
Aim: Perform text summarization and question answering using language models.
"""

from transformers import pipeline

def run_summarization_and_qa():
    print("=" * 60)
    print("EXPERIMENT 4: TEXT SUMMARIZATION & QUESTION ANSWERING")
    print("=" * 60)

    context = (
        "Generative Artificial Intelligence (Generative AI) refers to deep-learning models "
        "that can create high-quality text, images, code, and other content based on the data "
        "they were trained on. Unlike traditional AI models that analyze or classify data, "
        "Generative AI focuses on creation. Popular examples include ChatGPT by OpenAI, "
        "Claude by Anthropic, and Stable Diffusion for image generation."
    )

    print("\n--- Context Document ---")
    print(context)

    print("\nLoading model pipeline (distilgpt2)...")
    model_pipeline = pipeline("text-generation", model="distilgpt2")

    # 1. Text Summarization
    print("\n--- 1. Text Summarization ---")
    sum_prompt = f"Text: {context}\nTL;DR / Summary:"
    summary_out = model_pipeline(sum_prompt, max_new_tokens=40, pad_token_id=50256)
    print("Summary Output:")
    print("-" * 40)
    print(summary_out[0]["generated_text"])
    print("-" * 40)

    # 2. Question Answering
    print("\n--- 2. Question Answering ---")
    questions = [
        "What does Generative AI create?",
        "What is an example of an image generation model?"
    ]

    for q in questions:
        qa_prompt = f"Context: {context}\nQuestion: {q}\nAnswer:"
        ans_out = model_pipeline(qa_prompt, max_new_tokens=25, pad_token_id=50256)
        print(f"\nQuestion: {q}")
        print(f"Generated Output:\n{ans_out[0]['generated_text']}")

if __name__ == "__main__":
    run_summarization_and_qa()
