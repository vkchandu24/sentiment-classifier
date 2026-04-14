# data_explore.py
from datasets import load_dataset

# Load the IMDB dataset
dataset = load_dataset("imdb")

# Print basic info
print(dataset)
print("\nExample positive review:")
print(dataset["train"][0])
print("\nExample negative review:")
print(dataset["train"][1])

# Check the size
print(f"\nTraining samples: {len(dataset['train'])}")
print(f"Test samples: {len(dataset['test'])}")