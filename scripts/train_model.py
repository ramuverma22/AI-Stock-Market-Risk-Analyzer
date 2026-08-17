import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_csv
from src.model import train_model


parser = argparse.ArgumentParser(
    description="Train the AI Stock Market Risk Analyzer model"
)

parser.add_argument(
    "--csv",
    default="data/sample_market_data.csv",
    help="Path to training CSV file"
)

parser.add_argument(
    "--output",
    default="models/risk_model.joblib",
    help="Path to save the trained model"
)

args = parser.parse_args()

df = load_csv(args.csv)

_, metrics = train_model(
    df,
    args.output
)

print("\n===== MODEL TRAINING COMPLETE =====")
print(f"Model: {metrics['model']}")
print(f"Training rows: {metrics['train_rows']}")
print(f"Testing rows: {metrics['test_rows']}")
print(f"Accuracy: {metrics['accuracy']:.4f}")
print(f"Weighted F1: {metrics['f1_weighted']:.4f}")

print("\nClassification Report:")
print(json.dumps(metrics["classification_report"], indent=2))

print(f"\nModel saved to: {args.output}")