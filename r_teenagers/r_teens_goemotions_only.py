"""Extract and classify Reddit authors using only GoEmotions features."""

import sys

from r_teenagers.r_teens_goemotions_features import main


if __name__ == "__main__":
    # Reuse the shared CLI while skipping all non-GoEmotions feature extraction.
    sys.exit(main(goemotions_only=True))
