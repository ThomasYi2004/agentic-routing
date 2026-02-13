
def get_substring(text, markers, mode):
    """
    Extracts a substring from text based on markers and mode.
    Args:
        text (str): The input text.
        markers (str or list of str): The marker(s) to look for.
        mode (str): "after" to get text after the last marker, "before" to get text before the first marker.
    Returns:
        str: The extracted substring.
    """

    if isinstance(markers, str):
        markers = [markers]
    for marker in markers:
        idx = text.find(marker)
        if idx == -1:
            continue
        if mode == "after":
            text = text[idx + len(marker) :].strip()
        elif mode == "before":
            text = text[:idx].strip()
        else:
            raise ValueError(f"Unknown mode '{mode}' for get_substring.")
    return text
