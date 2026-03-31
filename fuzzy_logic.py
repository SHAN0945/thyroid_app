def get_fuzzy_result(tsh, t3):
    """
    Simple fuzzy-style reasoning for quick demo.
    Adjust ranges if your dataset uses different medical ranges.
    Returns:
        fuzzy_label: str
        fuzzy_score: float
    """

    # Example rough logic
    # Hypothyroid: high TSH + low/normal T3
    if tsh > 4.5 and t3 < 1.2:
        return "hypothyroid", 0.90
    elif tsh > 4.5 and 1.2 <= t3 <= 2.0:
        return "hypothyroid", 0.75

    # Hyperthyroid: low TSH + high T3
    elif tsh < 0.4 and t3 > 2.0:
        return "hyperthyroid", 0.90
    elif tsh < 0.4 and 1.5 <= t3 <= 2.0:
        return "hyperthyroid", 0.70

    # Otherwise assume euthyroid
    else:
        return "euthyroid", 0.80


def get_borderline_status(prediction_label, fuzzy_label, confidence, probability_gap):
    """
    Borderline if:
    - model confidence is low
    - probability gap is low
    - fuzzy disagrees with model
    """

    conf_thresh = 0.75
    gap_thresh = 0.20

    borderline = (
        confidence < conf_thresh
        or probability_gap < gap_thresh
        or fuzzy_label != prediction_label
    )

    return borderline