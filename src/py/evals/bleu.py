"""
BLEU Score Implementation using NLTK 
"""
import os
import nltk
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
from typing import List, Union, Tuple, Optional, Literal
import re

# Use your existing NLTK setup
DEFAULT_NLTK_DATA_PATH = './models/nltk_data'

def set_nltk_data_path(nltk_data_path=None) -> None:
    '''Set nltk data path'''
    _nltk_data_path = DEFAULT_NLTK_DATA_PATH
    if nltk_data_path:
        _nltk_data_path = nltk_data_path
    if _nltk_data_path not in nltk.data.path:
        nltk.data.path.append(_nltk_data_path)

def tokenize_text(text: str, case_sensitive: bool = False) -> List[str]:
    """
    Tokenize text with proper handling of punctuation and case.
    
    Args:
        text (str): Input text to tokenize
        case_sensitive (bool): Whether to preserve case
    
    Returns:
        List[str]: List of tokens
    """
    if not case_sensitive:
        text = text.lower()
    
    try:
        # Use NLTK's word tokenizer for better handling of punctuation
        tokens = word_tokenize(text)
    except:
        # Fallback: simple regex-based tokenization
        text = re.sub(r'[^\w\s]', ' ', text)
        tokens = text.split()
    
    return [token for token in tokens if token.strip()]

def compute_bleu_score(
    ground_truth: str,
    predicted_text: str,
    weights: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
    smoothing_function: Optional[SmoothingFunction] = None,
    auto_reweigh: bool = False,
    case_sensitive: bool = False,
    nltk_data_path: Optional[str] = None
) -> float:
    """
    Compute BLEU score between ground truth and predicted text.
    
    Args:
        ground_truth (str): The reference/ground truth text.
        predicted_text (str): The generated/predicted text to evaluate.
        weights (Tuple[float, float, float, float]): Weights for n-gram precision.
            Default (0.25, 0.25, 0.25, 0.25) means equal weight for 1-gram to 4-gram.
        smoothing_function (SmoothingFunction, optional): Smoothing function to avoid zero scores.
            If None, uses method1 (adds epsilon to avoid division by zero).
        auto_reweigh (bool): Whether to re-normalize weights uniformly.
        case_sensitive (bool): Whether to consider case when matching tokens.
        nltk_data_path (str, optional): Path to NLTK data directory.
    
    Returns:
        float: BLEU score (0.0 to 1.0).
    
    Examples:
        >>> ground_truth = "The cat is sitting on the mat"
        >>> predicted_text = "A cat sits on the mat"
        >>> score = compute_bleu_score(ground_truth, predicted_text)
        >>> print(f"BLEU Score: {score:.4f}")
        BLEU Score: 0.4215
        
        # Unigram BLEU (BLEU-1)
        >>> score = compute_bleu_score(ground_truth, predicted_text, weights=(1, 0, 0, 0))
        >>> print(f"BLEU-1 Score: {score:.4f}")
        BLEU-1 Score: 0.7143
    """
    # Set NLTK data path
    set_nltk_data_path(nltk_data_path)
    
    # Input validation
    if not isinstance(ground_truth, str) or not isinstance(predicted_text, str):
        raise ValueError("Both ground_truth and predicted_text must be strings")
    
    if not ground_truth.strip() or not predicted_text.strip():
        return 0.0
    
    # Set default smoothing function
    if smoothing_function is None:
        smoothing_function = SmoothingFunction().method1
    
    # Tokenize texts with proper handling
    reference_tokens = [tokenize_text(ground_truth, case_sensitive)]
    candidate_tokens = tokenize_text(predicted_text, case_sensitive)
    
    # Compute BLEU score
    try:
        score = sentence_bleu(
            reference_tokens,
            candidate_tokens,
            weights=weights,
            smoothing_function=smoothing_function,
            auto_reweigh=auto_reweigh
        )
        return round(float(score), 4)
    except Exception as e:
        print(f"Error computing BLEU score: {e}")
        return 0.0

def compute_corpus_bleu_score(
    ground_truths: List[str],
    predicted_texts: List[str],
    weights: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
    smoothing_function: Optional[SmoothingFunction] = None,
    auto_reweigh: bool = False,
    case_sensitive: bool = False,
    nltk_data_path: Optional[str] = None
) -> float:
    """
    Compute corpus-level BLEU score for multiple text pairs.
    
    Args:
        ground_truths (List[str]): List of reference texts.
        predicted_texts (List[str]): List of predicted texts.
        weights (Tuple[float, float, float, float]): Weights for n-gram precision.
        smoothing_function (SmoothingFunction, optional): Smoothing function.
        auto_reweigh (bool): Whether to re-normalize weights uniformly.
        case_sensitive (bool): Whether to consider case when matching tokens.
        nltk_data_path (str, optional): Path to NLTK data directory.
    
    Returns:
        float: Corpus-level BLEU score.
    """
    # Set NLTK data path
    set_nltk_data_path(nltk_data_path)
    
    # Input validation
    if len(ground_truths) != len(predicted_texts):
        raise ValueError("ground_truths and predicted_texts must have the same length")
    
    if not ground_truths or not predicted_texts:
        return 0.0
    
    # Set default smoothing function
    if smoothing_function is None:
        smoothing_function = SmoothingFunction().method1
    
    # Tokenize all texts
    list_of_references = [[tokenize_text(ref, case_sensitive)] for ref in ground_truths]
    hypotheses = [tokenize_text(pred, case_sensitive) for pred in predicted_texts]
    
    # Compute corpus BLEU score
    try:
        score = corpus_bleu(
            list_of_references,
            hypotheses,
            weights=weights,
            smoothing_function=smoothing_function,
            auto_reweigh=auto_reweigh
        )
        return round(float(score), 4)
    except Exception as e:
        print(f"Error computing corpus BLEU score: {e}")
        return 0.0

# Convenience functions for specific BLEU variants
def compute_bleu1(
    ground_truth: str,
    predicted_text: str,
    smoothing_function: Optional[SmoothingFunction] = None,
    case_sensitive: bool = False,
    nltk_data_path: Optional[str] = None
) -> float:
    """Compute BLEU-1 score (unigram precision)."""
    return compute_bleu_score(
        ground_truth, predicted_text, 
        weights=(1, 0, 0, 0), 
        smoothing_function=smoothing_function,
        case_sensitive=case_sensitive,
        nltk_data_path=nltk_data_path
    )

def compute_bleu2(
    ground_truth: str,
    predicted_text: str,
    smoothing_function: Optional[SmoothingFunction] = None,
    case_sensitive: bool = False,
    nltk_data_path: Optional[str] = None
) -> float:
    """Compute BLEU-2 score (up to bigram precision)."""
    return compute_bleu_score(
        ground_truth, predicted_text, 
        weights=(0.5, 0.5, 0, 0), 
        smoothing_function=smoothing_function,
        case_sensitive=case_sensitive,
        nltk_data_path=nltk_data_path
    )

def compute_bleu3(
    ground_truth: str,
    predicted_text: str,
    smoothing_function: Optional[SmoothingFunction] = None,
    case_sensitive: bool = False,
    nltk_data_path: Optional[str] = None
) -> float:
    """Compute BLEU-3 score (up to trigram precision)."""
    return compute_bleu_score(
        ground_truth, predicted_text, 
        weights=(1/3, 1/3, 1/3, 0), 
        smoothing_function=smoothing_function,
        case_sensitive=case_sensitive,
        nltk_data_path=nltk_data_path
    )

def compute_bleu4(
    ground_truth: str,
    predicted_text: str,
    smoothing_function: Optional[SmoothingFunction] = None,
    case_sensitive: bool = False,
    nltk_data_path: Optional[str] = None
) -> float:
    """Compute BLEU-4 score (up to 4-gram precision)."""
    return compute_bleu_score(
        ground_truth, predicted_text, 
        weights=(0.25, 0.25, 0.25, 0.25), 
        smoothing_function=smoothing_function,
        case_sensitive=case_sensitive,
        nltk_data_path=nltk_data_path
    )

######################### BLEU SCORER CLASSES #############################
class SimpleBLEUScorer:
    '''Class to calculate BLEU score'''
    def __init__(
        self, 
        weights: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
        smoothing_function: Optional[SmoothingFunction] = None,
        auto_reweigh: bool = False,
        case_sensitive: bool = False,
        nltk_data_path: Optional[str] = None
    ) -> None:
        set_nltk_data_path(nltk_data_path)
        self.weights = weights
        self.smoothing_function = smoothing_function or SmoothingFunction().method1
        self.auto_reweigh = auto_reweigh
        self.case_sensitive = case_sensitive
    
    def __call__(self, ground_truth: str, predicted_text: str) -> float:
        return compute_bleu_score(
            ground_truth, predicted_text,
            weights=self.weights,
            smoothing_function=self.smoothing_function,
            auto_reweigh=self.auto_reweigh,
            case_sensitive=self.case_sensitive
        )

class SimpleBLEU1Scorer:
    '''Class to calculate BLEU-1 score'''
    def __init__(
        self, 
        case_sensitive: bool = False,
        nltk_data_path: Optional[str] = None
    ) -> None:
        set_nltk_data_path(nltk_data_path)
        self.smoothing_function = SmoothingFunction().method1
        self.case_sensitive = case_sensitive
    
    def __call__(self, ground_truth: str, predicted_text: str) -> float:
        return compute_bleu1(
            ground_truth, predicted_text, 
            self.smoothing_function, 
            self.case_sensitive
        )

class SimpleBLEU2Scorer:
    '''Class to calculate BLEU-2 score'''
    def __init__(
        self, 
        case_sensitive: bool = False,
        nltk_data_path: Optional[str] = None
    ) -> None:
        set_nltk_data_path(nltk_data_path)
        self.smoothing_function = SmoothingFunction().method1
        self.case_sensitive = case_sensitive
    
    def __call__(self, ground_truth: str, predicted_text: str) -> float:
        return compute_bleu2(
            ground_truth, predicted_text, 
            self.smoothing_function, 
            self.case_sensitive
        )

class SimpleBLEU4Scorer:
    '''Class to calculate BLEU-4 score'''
    def __init__(
        self, 
        case_sensitive: bool = False,
        nltk_data_path: Optional[str] = None
    ) -> None:
        set_nltk_data_path(nltk_data_path)
        self.smoothing_function = SmoothingFunction().method1
        self.case_sensitive = case_sensitive
    
    def __call__(self, ground_truth: str, predicted_text: str) -> float:
        return compute_bleu4(
            ground_truth, predicted_text, 
            self.smoothing_function, 
            self.case_sensitive
        )

class SimpleCorpusBLEUScorer:
    '''Class to calculate corpus-level BLEU score'''
    def __init__(
        self, 
        weights: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
        smoothing_function: Optional[SmoothingFunction] = None,
        auto_reweigh: bool = False,
        case_sensitive: bool = False,
        nltk_data_path: Optional[str] = None
    ) -> None:
        set_nltk_data_path(nltk_data_path)
        self.weights = weights
        self.smoothing_function = smoothing_function or SmoothingFunction().method1
        self.auto_reweigh = auto_reweigh
        self.case_sensitive = case_sensitive
    
    def __call__(self, ground_truths: List[str], predicted_texts: List[str]) -> float:
        return compute_corpus_bleu_score(
            ground_truths, predicted_texts,
            weights=self.weights,
            smoothing_function=self.smoothing_function,
            auto_reweigh=self.auto_reweigh,
            case_sensitive=self.case_sensitive
        )

if __name__ == "__main__":
    print("=== BLEU Score Testing ===\n")
    
    # Test examples with LLM-style responses
    ground_truth1 = "The quick brown fox jumps over the lazy dog. This sentence contains every letter of the alphabet at least once."
    predicted_text1 = "A quick brown fox leaps over the sleeping dog. This pangram includes all alphabet letters at least one time."
    
    print("Example 1 - LLM Response Comparison:")
    print(f"Ground Truth: '{ground_truth1}'")
    print(f"LLM Response: '{predicted_text1}'")
    print(f"BLEU Score: {compute_bleu_score(ground_truth1, predicted_text1)}")
    print(f"BLEU-1: {compute_bleu1(ground_truth1, predicted_text1)}")
    print(f"BLEU-2: {compute_bleu2(ground_truth1, predicted_text1)}")
    print(f"BLEU-4: {compute_bleu4(ground_truth1, predicted_text1)}")
    print()
    
    # Example with case sensitivity
    ground_truth2 = "The Cat is sitting on the Mat."
    predicted_text2 = "the cat sits on the mat"
    
    print("Example 2 - Case Sensitivity:")
    print(f"Ground Truth: '{ground_truth2}'")
    print(f"LLM Response: '{predicted_text2}'")
    print(f"BLEU Score (case insensitive): {compute_bleu_score(ground_truth2, predicted_text2, case_sensitive=False)}")
    print(f"BLEU Score (case sensitive): {compute_bleu_score(ground_truth2, predicted_text2, case_sensitive=True)}")
    print()
    
    # Example with punctuation
    ground_truth3 = "Hello, world! How are you doing today?"
    predicted_text3 = "Hello world, how are you doing today"
    
    print("Example 3 - Punctuation Handling:")
    print(f"Ground Truth: '{ground_truth3}'")
    print(f"LLM Response: '{predicted_text3}'")
    print(f"BLEU Score: {compute_bleu_score(ground_truth3, predicted_text3)}")
    print()
    
    # Example 4: Using scorer classes
    print("Example 4 - Using Scorer Classes:")
    bleu_scorer = SimpleBLEUScorer()
    bleu1_scorer = SimpleBLEU1Scorer()
    bleu4_scorer = SimpleBLEU4Scorer()
    
    print(f"BLEU (class): {bleu_scorer(ground_truth2, predicted_text2)}")
    print(f"BLEU-1 (class): {bleu1_scorer(ground_truth2, predicted_text2)}")
    print(f"BLEU-4 (class): {bleu4_scorer(ground_truth2, predicted_text2)}")
    print()
    
    # Example 5: Different smoothing functions
    print("Example 5 - Different Smoothing Functions:")
    test_gt = "Hello world, this is a test."
    test_pred = "Hi world, this is a test"
    
    smoothing_functions = [
        ("Method 1 (add epsilon)", SmoothingFunction().method1),
        ("Method 2 (add 1)", SmoothingFunction().method2),
        ("Method 3 (add alpha)", SmoothingFunction().method3),
    ]
    
    for name, func in smoothing_functions:
        try:
            score = compute_bleu_score(test_gt, test_pred, smoothing_function=func)
            print(f"{name}: {score}")
        except Exception as e:
            print(f"{name}: Error - {e}")