"""
Species Metadata Registry for PawPrint AI.

Contains species-specific reference parameters for age estimation thresholds,
wildness ratings, human safety risk levels, and normalized alias mapping.
"""

SPECIES_METADATA = {
    "black_bear": {
        "aliases": ["black_bear", "blackbear", "american_black_bear"],
        "age_thresholds": {
            "juvenile": 3800,
            "adult":    8500
        },
        "wildness":   "Very High",
        "human_risk": "Extreme"
    },

    "bob_cat": {
        "aliases": ["bob_cat", "bobcat"],
        "age_thresholds": {
            "juvenile": 1200,
            "adult":    3000
        },
        "wildness":   "Medium",
        "human_risk": "Moderate"
    },

    "elephant": {
        "aliases": ["elephant", "african_elephant", "asian_elephant"],
        "age_thresholds": {
            "juvenile": 12000,
            "adult":    25000
        },
        "wildness":   "Very High",
        "human_risk": "Extreme"
    },

    "gray_fox": {
        "aliases": ["gray_fox", "grey_fox", "grayfox"],
        "age_thresholds": {
            "juvenile": 1600,
            "adult":    3600
        },
        "wildness":   "Medium",
        "human_risk": "Low"
    },

    "horse": {
        "aliases": ["horse", "wild_horse", "feral_horse"],
        "age_thresholds": {
            "juvenile": 5000,
            "adult":    11000
        },
        "wildness":   "Medium",
        "human_risk": "Moderate"
    },

    "lion": {
        "aliases": ["lion", "african_lion", "mountain_lion", "cougar", "puma"],
        "age_thresholds": {
            "juvenile": 4200,
            "adult":    9000
        },
        "wildness":   "Very High",
        "human_risk": "Extreme"
    },
    "coyote": {
        "aliases": ["coyote"],
        "age_thresholds": {
            "juvenile": 1500,
            "adult":    3500
        },
        "wildness":   "High",
        "human_risk": "Moderate"
    },

    "goose": {
        "aliases": ["goose", "canada_goose"],
        "age_thresholds": {
            "juvenile": 800,
            "adult":    2000
        },
        "wildness":   "Low",
        "human_risk": "Low"
    },

    "mink": {
        "aliases": ["mink", "american_mink"],
        "age_thresholds": {
            "juvenile": 500,
            "adult":    1200
        },
        "wildness":   "Low",
        "human_risk": "Low"
    },

    "muledeer": {
        "aliases": ["muledeer", "mule_deer"],
        "age_thresholds": {
            "juvenile": 2200,
            "adult":    5000
        },
        "wildness":   "Low",
        "human_risk": "Low"
    },

    "raccoon": {
        "aliases": ["raccoon"],
        "age_thresholds": {
            "juvenile": 1100,
            "adult":    2600
        },
        "wildness":   "Medium",
        "human_risk": "Moderate"
    },

    "western_grey_squirrel": {
        "aliases": ["western_grey_squirrel", "western_gray_squirrel", "grey_squirrel"],
        "age_thresholds": {
            "juvenile": 350,
            "adult":    900
        },
        "wildness":   "Low",
        "human_risk": "Low"
    }
}


def normalize_name(name: str) -> str:
    """
    Normalize an animal species name for robust string matching.
    Strips whitespace, converts to lowercase, and standardizes separators to underscores.
    """
    if not name:
        return ""
    return name.strip().lower().replace("-", "_").replace(" ", "_")


# Pre-computed O(1) alias index map built at import time
ALIAS_TO_METADATA: dict[str, dict] = {}
for key, meta in SPECIES_METADATA.items():
    ALIAS_TO_METADATA[normalize_name(key)] = meta
    for alias in meta["aliases"]:
        ALIAS_TO_METADATA[normalize_name(alias)] = meta
