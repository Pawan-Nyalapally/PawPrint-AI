"""
Severity and Risk Assessment Utility.

Maps identified animal species to qualitative wildness levels and human safety risk ratings.
"""

from backend.utils.species_metadata import ALIAS_TO_METADATA, normalize_name


def estimate_severity(animal_name: str) -> dict[str, str]:
    """
    Retrieve wildness rating and human risk rating for a given species name.

    Args:
        animal_name (str): Animal species name or alias.

    Returns:
        dict: {"wildness": str, "human_risk": str}
              Returns "Unknown" values if species is unmapped or unknown.
    """
    if not animal_name or animal_name.lower() == "unknown":
        return {"wildness": "Unknown", "human_risk": "Unknown"}

    query = normalize_name(animal_name)
    meta = ALIAS_TO_METADATA.get(query)

    if meta:
        return {
            "wildness":   meta["wildness"],
            "human_risk": meta["human_risk"],
        }

    return {"wildness": "Unknown", "human_risk": "Unknown"}
