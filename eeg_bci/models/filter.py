"""State decisions for consecutive five-second batches."""
import numpy as np

from ..config import CONFIDENCE_THRESHOLD

CLASS_NAMES = ("wandering", "mining", "building", "stationary")
UNDETERMINED = 4


def decide(probabilities, carry=(), threshold=CONFIDENCE_THRESHOLD):
    """Apply the legacy triple scan and return (decision, next carry)."""
    confident = list(carry)
    for row in probabilities:
        winner = int(np.argmax(row))
        if float(row[winner]) >= threshold:
            confident.append(winner)
    decision = UNDETERMINED
    # Legacy scans triples only when five positions remain, including this one.
    for start in range(len(confident) - 4):
        if confident[start] == confident[start + 1] == confident[start + 2]:
            decision = confident[start]
    return decision, confident[-2:] if len(confident) >= 2 else []
