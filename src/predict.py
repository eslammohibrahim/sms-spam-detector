"""Check SMS messages with the trained model.

    python src/predict.py                       # a few example messages
    python src/predict.py "your message here"
"""

import sys
from pathlib import Path

import joblib

from data import clean_text

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = [
    "Congratulations! You have won a £1000 prize. Txt CLAIM to 81010 now!",
    "Hey, are we still meeting at 7 tonight?",
    "Your package could not be delivered. Update your address here: bit.ly/pkg-update",
    "Your bank account has been suspended. Verify your details at secure-bank-login.com",
    "Hi mum, I lost my phone, this is my new number. Can you send me some money?",
]


def main():
    model = joblib.load(ROOT / "models" / "spam_model.joblib")
    texts = sys.argv[1:] or EXAMPLES
    cleaned = [clean_text(t) for t in texts]
    for t, p, m in zip(texts, model.predict(cleaned), model.decision_function(cleaned)):
        print(f"{'SPAM' if p else 'ok':<6}{m:+.2f}  | {t}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
