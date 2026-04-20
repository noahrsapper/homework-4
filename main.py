import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from environment

EXPERIMENTS = [
    {
        "label": "Simple factual question",
        "prompt": "What is the capital of France?",
    },
    {
        "label": "Creative writing",
        "prompt": "Write a haiku about machine learning.",
    },
    {
        "label": "Reasoning / math",
        "prompt": "If a train travels 60 mph for 2.5 hours, how far does it go? Show your work.",
    },
    {
        "label": "Code generation",
        "prompt": "Write a Python function that returns the nth Fibonacci number using recursion.",
    },
]


def run_experiment(label: str, prompt: str) -> None:
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {label}")
    print(f"PROMPT: {prompt}")
    print("-" * 60)

    response = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )

    # Extract and print the text response
    for block in response.content:
        if block.type == "text":
            print(f"RESPONSE:\n{block.text}")

    # Inspect metadata
    print(f"\nMETADATA:")
    print(f"  stop_reason   : {response.stop_reason}")
    print(f"  input_tokens  : {response.usage.input_tokens}")
    print(f"  output_tokens : {response.usage.output_tokens}")


if __name__ == "__main__":
    print("AI 100 — Homework #4: LLM API Experiments")
    print(f"Model: claude-opus-4-7")

    for exp in EXPERIMENTS:
        run_experiment(exp["label"], exp["prompt"])

    print(f"\n{'='*60}")
    print("Done.")
