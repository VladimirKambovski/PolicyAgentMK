"""
run.py - Quick CLI runner to test the pipeline without starting FastAPI.

Usage:  python run.py
"""

from pipeline import run_pipeline


def main():
    # Load the sample policy document
    with open("data/sample_policy.txt", "r", encoding="utf-8") as f:
        document = f.read()

    print("=" * 60)
    print("  PolicyAgentMk - Policy Analysis Pipeline")
    print("=" * 60)
    print(f"\nLoaded document ({len(document)} characters)")
    print("Running pipeline... (this may take a minute on first run)\n")

    result = run_pipeline(document)

    # Print each section
    for section in ["summary", "analysis", "critique", "final_report"]:
        print("-" * 60)
        print(f"  {section.upper().replace('_', ' ')}")
        print("-" * 60)
        print(result[section])
        print()


if __name__ == "__main__":
    main()
