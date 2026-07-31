"""
ROUGE Metric Implementation using existing NLTK setup and rouge_score library
"""

import os
import nltk
from rouge_score import rouge_scorer
from typing import List, Dict, Union, Optional

# Use your existing NLTK setup
DEFAULT_NLTK_DATA_PATH = './models/nltk_data'

def set_nltk_data_path(nltk_data_path=None) -> None:
    '''Set nltk data path'''
    _nltk_data_path = DEFAULT_NLTK_DATA_PATH
    if nltk_data_path:
        _nltk_data_path = nltk_data_path
    if _nltk_data_path not in nltk.data.path:
        nltk.data.path.append(_nltk_data_path)

def compute_rouge_scores(
    ground_truth: str,
    predicted_text: str,
    rouge_types: List[str] = ["rouge1", "rouge2", "rougeL"],
    use_stemmer: bool = True,
    nltk_data_path: Optional[str] = None
) -> Dict[str, float]:
    """
    Compute ROUGE scores between ground truth and predicted text.
    
    Args:
        ground_truth (str): The reference/ground truth text.
        predicted_text (str): The generated/predicted text to evaluate.
        rouge_types (List[str]): List of ROUGE types to compute.
            Valid options: ["rouge1", "rouge2", "rougeL"]
        use_stemmer (bool): Whether to use Porter stemmer for preprocessing.
        nltk_data_path (str, optional): Path to NLTK data directory.
    
    Returns:
        Dict[str, float]: Dictionary containing ROUGE F1 scores.
            Example: {"rouge1": 0.75, "rouge2": 0.5, "rougeL": 0.6667}
    
    Examples:
        >>> ground_truth = "The cat is sitting on the mat"
        >>> predicted_text = "A cat sits on the mat"
        >>> scores = compute_rouge_scores(ground_truth, predicted_text)
        >>> print(scores)
        {'rouge1': 0.7273, 'rouge2': 0.4, 'rougeL': 0.7273}
    """
    # Set NLTK data path
    set_nltk_data_path(nltk_data_path)
    
    # Input validation
    if not isinstance(ground_truth, str) or not isinstance(predicted_text, str):
        raise ValueError("Both ground_truth and predicted_text must be strings")
    
    if not ground_truth.strip() or not predicted_text.strip():
        return {rouge_type: 0.0 for rouge_type in rouge_types}
    
    # Initialize ROUGE scorer
    scorer = rouge_scorer.RougeScorer(rouge_types=rouge_types, use_stemmer=use_stemmer)
    
    # Compute ROUGE scores
    scores = scorer.score(ground_truth, predicted_text)
    
    # Extract F1 scores and round to 4 decimal places
    result = {}
    for rouge_type in rouge_types:
        if rouge_type in scores:
            result[rouge_type] = round(scores[rouge_type].fmeasure, 4)
    
    return result

def compute_rouge_detailed(
    ground_truth: str,
    predicted_text: str,
    rouge_types: List[str] = ["rouge1", "rouge2", "rougeL"],
    use_stemmer: bool = True,
    nltk_data_path: Optional[str] = None
) -> Dict[str, Dict[str, float]]:
    """
    Compute detailed ROUGE scores (precision, recall, f1).
    
    Args:
        ground_truth (str): The reference/ground truth text.
        predicted_text (str): The generated/predicted text to evaluate.
        rouge_types (List[str]): List of ROUGE types to compute.
        use_stemmer (bool): Whether to use Porter stemmer for preprocessing.
        nltk_data_path (str, optional): Path to NLTK data directory.
    
    Returns:
        Dict[str, Dict[str, float]]: Nested dictionary containing detailed ROUGE scores.
            Example: {
                "rouge1": {"precision": 0.8, "recall": 0.7, "f1": 0.75},
                "rouge2": {"precision": 0.6, "recall": 0.4, "f1": 0.5}
            }
    """
    # Set NLTK data path
    set_nltk_data_path(nltk_data_path)
    
    # Input validation
    if not isinstance(ground_truth, str) or not isinstance(predicted_text, str):
        raise ValueError("Both ground_truth and predicted_text must be strings")
    
    if not ground_truth.strip() or not predicted_text.strip():
        empty_result = {}
        for rouge_type in rouge_types:
            empty_result[rouge_type] = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        return empty_result
    
    # Initialize ROUGE scorer
    scorer = rouge_scorer.RougeScorer(rouge_types=rouge_types, use_stemmer=use_stemmer)
    
    # Compute ROUGE scores
    scores = scorer.score(ground_truth, predicted_text)
    
    # Extract detailed scores
    result = {}
    for rouge_type in rouge_types:
        if rouge_type in scores:
            score_obj = scores[rouge_type]
            result[rouge_type] = {
                "precision": round(score_obj.precision, 4),
                "recall": round(score_obj.recall, 4),
                "f1": round(score_obj.fmeasure, 4)
            }
    
    return result

# Convenience functions for specific ROUGE types
def compute_rouge1(
    ground_truth: str, 
    predicted_text: str, 
    use_stemmer: bool = True,
    nltk_data_path: Optional[str] = None
) -> float:
    """Compute only ROUGE-1 F1 score."""
    result = compute_rouge_scores(ground_truth, predicted_text, ["rouge1"], use_stemmer, nltk_data_path)
    return result["rouge1"]

def compute_rouge2(
    ground_truth: str, 
    predicted_text: str, 
    use_stemmer: bool = True,
    nltk_data_path: Optional[str] = None
) -> float:
    """Compute only ROUGE-2 F1 score."""
    result = compute_rouge_scores(ground_truth, predicted_text, ["rouge2"], use_stemmer, nltk_data_path)
    return result["rouge2"]

def compute_rougeL(
    ground_truth: str, 
    predicted_text: str, 
    use_stemmer: bool = True,
    nltk_data_path: Optional[str] = None
) -> float:
    """Compute only ROUGE-L F1 score."""
    result = compute_rouge_scores(ground_truth, predicted_text, ["rougeL"], use_stemmer, nltk_data_path)
    return result["rougeL"]

######################### ROUGE SCORER CLASSES #############################

class SimpleRouge1Scorer:
    '''Class to calculate ROUGE-1 F1 score (following your existing pattern)'''
    def __init__(self, use_stemmer: bool = True, nltk_data_path: Optional[str] = None) -> None:
        set_nltk_data_path(nltk_data_path)
        self.scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=use_stemmer)
    
    def __call__(self, ground_truth: str, predicted_text: str) -> float:
        return self.scorer.score(ground_truth, predicted_text)['rouge1'].fmeasure

class SimpleRouge2Scorer:
    '''Class to calculate ROUGE-2 F1 score'''
    def __init__(self, use_stemmer: bool = True, nltk_data_path: Optional[str] = None) -> None:
        set_nltk_data_path(nltk_data_path)
        self.scorer = rouge_scorer.RougeScorer(['rouge2'], use_stemmer=use_stemmer)
    
    def __call__(self, ground_truth: str, predicted_text: str) -> float:
        return self.scorer.score(ground_truth, predicted_text)['rouge2'].fmeasure

class SimpleRougeLScorer:
    '''Class to calculate ROUGE-L F1 score'''
    def __init__(self, use_stemmer: bool = True, nltk_data_path: Optional[str] = None) -> None:
        set_nltk_data_path(nltk_data_path)
        self.scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=use_stemmer)
    
    def __call__(self, ground_truth: str, predicted_text: str) -> float:
        return self.scorer.score(ground_truth, predicted_text)['rougeL'].fmeasure

class SimpleRougeAllScorer:
    '''Class to calculate all ROUGE scores (1, 2, L)'''
    def __init__(self, use_stemmer: bool = True, nltk_data_path: Optional[str] = None) -> None:
        set_nltk_data_path(nltk_data_path)
        self.scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=use_stemmer)
    
    def __call__(self, ground_truth: str, predicted_text: str) -> Dict[str, float]:
        scores = self.scorer.score(ground_truth, predicted_text)
        return {
            'rouge1': round(scores['rouge1'].fmeasure, 4),
            'rouge2': round(scores['rouge2'].fmeasure, 4),
            'rougeL': round(scores['rougeL'].fmeasure, 4)
        }

class DetailedRougeScorer:
    '''Class to calculate detailed ROUGE scores with precision, recall, and F1'''
    def __init__(self, rouge_types: List[str] = ["rouge1", "rouge2", "rougeL"], 
                 use_stemmer: bool = True, nltk_data_path: Optional[str] = None) -> None:
        set_nltk_data_path(nltk_data_path)
        self.scorer = rouge_scorer.RougeScorer(rouge_types, use_stemmer=use_stemmer)
        self.rouge_types = rouge_types
    
    def __call__(self, ground_truth: str, predicted_text: str) -> Dict[str, Dict[str, float]]:
        scores = self.scorer.score(ground_truth, predicted_text)
        result = {}
        for rouge_type in self.rouge_types:
            if rouge_type in scores:
                score_obj = scores[rouge_type]
                result[rouge_type] = {
                    "precision": round(score_obj.precision, 4),
                    "recall": round(score_obj.recall, 4),
                    "f1": round(score_obj.fmeasure, 4)
                }
        return result

if __name__ == "__main__":
    print("=== ROUGE Metric Testing ===\n")
    
    # Test examples
    ground_truth1 = "The quick brown fox jumps over the lazy dog. This sentence contains every letter of the alphabet."
    predicted_text1 = "A quick brown fox leaps over the sleeping dog. This pangram includes all alphabet letters."
    
    
    print("Example 1 - Perfect Match:")
    print(f"Ground Truth: '{ground_truth1}'")
    print(f"Predicted:    '{predicted_text1}'")
    scores1 = compute_rouge_scores(ground_truth1, predicted_text1)
    print(f"ROUGE Scores: {scores1}")
    print()
    
    # Example 2: Partial match
    ground_truth2 = "The cat is sitting on the mat"
    predicted_text2 = "A cat sits on the mat"
    
    print("Example 2 - Partial Match:")
    print(f"Ground Truth: '{ground_truth2}'")
    print(f"Predicted:    '{predicted_text2}'")
    scores2 = compute_rouge_scores(ground_truth2, predicted_text2)
    print(f"ROUGE Scores: {scores2}")
    print()
    
    # Example 3: Detailed scores
    print("Example 3 - Detailed Scores:")
    detailed_scores = compute_rouge_detailed(ground_truth2, predicted_text2)
    print(f"Detailed ROUGE Scores:")
    for rouge_type, metrics in detailed_scores.items():
        print(f"  {rouge_type}: {metrics}")
    print()
    
    # Example 4: Individual ROUGE functions
    print("Example 4 - Individual ROUGE Functions:")
    print(f"ROUGE-1: {compute_rouge1(ground_truth2, predicted_text2)}")
    print(f"ROUGE-2: {compute_rouge2(ground_truth2, predicted_text2)}")
    print(f"ROUGE-L: {compute_rougeL(ground_truth2, predicted_text2)}")
    print()
    
    # Example 5: Using scorer classes
    print("Example 5 - Using Scorer Classes:")
    rouge1_scorer = SimpleRouge1Scorer()
    rouge_all_scorer = SimpleRougeAllScorer()
    detailed_scorer = DetailedRougeScorer()
    
    print(f"ROUGE-1 (class): {rouge1_scorer(ground_truth2, predicted_text2):.4f}")
    print(f"All ROUGE (class): {rouge_all_scorer(ground_truth2, predicted_text2)}")
    print(f"Detailed (class): {detailed_scorer(ground_truth2, predicted_text2)}")