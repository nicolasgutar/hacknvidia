from typing import Iterable, List, Optional, Tuple
from transformers import pipeline

# 1) Inicializa el pipeline una sola vez (Initializes the pipeline once)
# This function should only run once when the server starts.
def make_core_pipeline():
    # DATEXIS/CORe-clinical-diagnosis-prediction is a large BERT-based model (~462MB)
    return pipeline(
        task="text-classification",
        model="DATEXIS/CORe-clinical-diagnosis-prediction",
        top_k=None,                     # Multi-label: returns ALL labels with score
        return_all_scores=True,
        padding=True,
        truncation=True
    )

# 2) Predicción → lista de labels EXACTOS por texto (Prediction -> list of EXACT labels per text)
def predict_icd9_labels_exact(
    texts: Iterable[str],
    pipe=None,
    threshold: float = 0.30,
    topn: Optional[int] = 10,
    dedup: bool = False,
) -> List[List[str]]:
    """
    Returns, for each text, a list of the *EXACT labels* returned by the model,
    sorted by descending score, filtered by 'threshold' and limited by 'topn'.
    No label normalization or modification is applied.
    
    Args:
        texts (Iterable[str]): List of clinical notes/texts.
        pipe: The pre-initialized Hugging Face pipeline object.
        threshold (float): Minimum confidence score for a label to be included.
        topn (Optional[int]): Maximum number of labels to return per text.
        dedup (bool): If True, removes duplicate exact labels, keeping the one with the highest score.

    Returns:
        List[List[str]]: A list containing the list of predicted ICD-9 code strings for each input text.
    """
    if pipe is None:
        # Should not happen in FastAPI app, but safe initialization if script is run stand-alone
        pipe = make_core_pipeline()

    # The model expects a list of texts
    raw = pipe(list(texts), truncation=True, max_length=1024)

    outputs: List[List[str]] = []
    for scores in raw:
        # Filter by threshold and sort by descending score
        pairs: List[Tuple[str, float]] = [
            (s["label"], float(s["score"])) for s in scores if float(s["score"]) >= threshold
        ]
        pairs.sort(key=lambda x: -x[1])

        # Apply top-k limit
        if topn is not None:
            pairs = pairs[:topn]

        # Optional deduplication
        if dedup:
            seen = set()
            exact_labels = []
            for lab, _ in pairs:
                if lab not in seen:
                    seen.add(lab)
                    exact_labels.append(lab)
            outputs.append(exact_labels)
        else:
            outputs.append([lab for lab, _ in pairs])

    return outputs
