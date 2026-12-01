"""
Age Estimation Utility.

Estimates animal developmental age group (Juvenile, Sub-Adult, Adult)
by comparing extracted footprint contour area against species-specific area thresholds.
"""

from backend.utils.species_metadata import ALIAS_TO_METADATA, normalize_name


def estimate_age_group(animal_name: str, footprint_area: float) -> str:
    """
    Estimate animal age group from footprint area (pixels in 224x224 normalized space).

    Args:
        animal_name (str): Predicted animal species name or alias.
        footprint_area (float): Calculated footprint contour area in pixels.

    Returns:
        str: "Juvenile", "Sub-Adult", "Adult", or "Unknown".
    """
    if not animal_name or footprint_area <= 0:
        return "Unknown"

    query = normalize_name(animal_name)
    meta = ALIAS_TO_METADATA.get(query)

    if not meta:
        return "Unknown"

    thresholds = meta["age_thresholds"]
    if not thresholds:
        return "Unknown"
    if footprint_area < thresholds["juvenile"]:
        return "Juvenile"
    elif footprint_area < thresholds["adult"]:
        return "Sub-Adult"
    else:
        return "Adult"
