"""
METEOR Score Implementation using NLTK
"""
import os
import nltk
from nltk.translate.meteor_score import meteor_score
from nltk.corpus import wordnet
from nltk.tokenize import word_tokenize
from typing import List, Union, Tuple, Optional
import re

# Use your existing NLTK setup
DEFAULT_NLTK_DATA_PATH = './models/nltk_data'

def set_nltk_data_path(nltk_data_path=None) -> bool:
    '''Set nltk data path and return success status'''
    _nltk_data_path = DEFAULT_NLTK_DATA_PATH
    if nltk_data_path:
        _nltk_data_path = nltk_data_path
    
    # Check if path exists
    if not os.path.exists(_nltk_data_path):
        return False
        
    if _nltk_data_path not in nltk.data.path:
        nltk.data.path.append(_nltk_data_path)
    
    # Test if NLTK resources are available
    try:
        word_tokenize("test")
        return True
    except:
        return False

def tokenize_text(text: str, case_sensitive: bool = False) -> List[str]:
    """
    Tokenize text with proper handling of punctuation and case.
    """
    try:
        tokens = word_tokenize(text)
    except:
        text = re.sub(r'[^\w\s]', ' ', text)
        tokens = text.split()
    
    if not case_sensitive:
        tokens = [token.lower() for token in tokens if token.strip()]
    else:
        tokens = [token for token in tokens if token.strip()]
    return tokens

def compute_meteor_score(
    ground_truth: str,
    predicted_text: str,
    case_sensitive: bool = False,
    nltk_data_path: Optional[str] = None
) -> float:
    """Compute METEOR score using NLTK implementation."""
    # Set up NLTK data path
    if not set_nltk_data_path(nltk_data_path):
        print("Warning: NLTK setup failed, results may be inaccurate")
    
    # Input validation
    if not ground_truth.strip() or not predicted_text.strip():
        return 0.0
    
    # Tokenize
    try:
        reference_tokens = word_tokenize(ground_truth.lower() if not case_sensitive else ground_truth)
        candidate_tokens = word_tokenize(predicted_text.lower() if not case_sensitive else predicted_text)
    except Exception:
        reference_tokens = ground_truth.split()
        candidate_tokens = predicted_text.split()
        if not case_sensitive:
            reference_tokens = [t.lower() for t in reference_tokens]
            candidate_tokens = [t.lower() for t in candidate_tokens]
    
    # Compute METEOR score
    try:
        score = meteor_score([reference_tokens], candidate_tokens)
        return round(float(score), 4)
    except Exception as e:
        print(f"NLTK METEOR failed: {e}")
        print("Falling back to simple word overlap metric (not true METEOR)")
        return compute_simple_meteor_fallback(reference_tokens, candidate_tokens)

def compute_simple_meteor_fallback(reference: List[str], candidate: List[str]) -> float:
    """Simple word overlap score (NOT true METEOR)."""
    if not reference or not candidate:
        return 0.0
    
    ref_set = set(reference)
    cand_set = set(candidate)
    matches = len(ref_set.intersection(cand_set))
    
    precision = matches / len(cand_set) if cand_set else 0.0
    recall = matches / len(ref_set) if ref_set else 0.0
    
    if precision + recall == 0:
        return 0.0
    
    f_score = (2 * precision * recall) / (precision + recall)  # FIXED
    return round(f_score, 4)

def compute_corpus_meteor_score(
    ground_truths: List[str],
    predicted_texts: List[str],
    case_sensitive: bool = False,
    nltk_data_path: Optional[str] = None
) -> float:
    """Compute average METEOR score for multiple text pairs."""
    set_nltk_data_path(nltk_data_path)
    
    if len(ground_truths) != len(predicted_texts):
        raise ValueError("ground_truths and predicted_texts must have the same length")
    if not ground_truths or not predicted_texts:
        return 0.0
    
    scores = []
    for gt, pred in zip(ground_truths, predicted_texts):
        score = compute_meteor_score(gt, pred, case_sensitive, nltk_data_path)
        scores.append(score)
    return round(sum(scores) / len(scores), 4)

######################### METEOR SCORER CLASSES #############################

class SimpleMETEORScorer:
    '''Class to calculate METEOR score'''
    def __init__(  # FIXED: was **init**
        self,
        case_sensitive: bool = False,
        nltk_data_path: Optional[str] = None
    ) -> None:
        set_nltk_data_path(nltk_data_path)
        self.case_sensitive = case_sensitive
        self.nltk_data_path = nltk_data_path

    def __call__(self, ground_truth: str, predicted_text: str) -> float:  # FIXED: was **call**
        return compute_meteor_score(
            ground_truth, predicted_text,
            case_sensitive=self.case_sensitive,
            nltk_data_path=self.nltk_data_path
        )

class SimpleCorpusMETEORScorer:
    '''Class to calculate corpus-level METEOR score'''
    def __init__(  # FIXED: was **init**
        self,
        case_sensitive: bool = False,
        nltk_data_path: Optional[str] = None
    ) -> None:
        set_nltk_data_path(nltk_data_path)
        self.case_sensitive = case_sensitive
        self.nltk_data_path = nltk_data_path

    def __call__(self, ground_truths: List[str], predicted_texts: List[str]) -> float:  # FIXED: was **call**
        return compute_corpus_meteor_score(
            ground_truths, predicted_texts,
            case_sensitive=self.case_sensitive,
            nltk_data_path=self.nltk_data_path
        )

if __name__ == "__main__":  # FIXED: was **name**
    print("=== METEOR Score Testing ===\n")
    
    # Test examples with LLM-style responses
    ground_truth1 = "The quick brown fox jumps over the lazy dog. This sentence contains every letter of the alphabet at least once."
    predicted_text1 = "A quick brown fox leaps over the sleeping dog. This pangram includes all alphabet letters at least one time."
    print("Example 1 - LLM Response Comparison:")
    print(f"Ground Truth: '{ground_truth1}'")
    print(f"LLM Response: '{predicted_text1}'")
    print(f"METEOR Score: {compute_meteor_score(ground_truth1, predicted_text1)}")
    print()

    # Example with case sensitivity
    ground_truth2 = "The Cat is sitting on the Mat."
    predicted_text2 = "the cat sits on the mat"
    print("Example 2 - Case Sensitivity:")
    print(f"Ground Truth: '{ground_truth2}'")
    print(f"LLM Response: '{predicted_text2}'")
    print(f"METEOR Score (case insensitive): {compute_meteor_score(ground_truth2, predicted_text2, case_sensitive=False)}")
    print(f"METEOR Score (case sensitive): {compute_meteor_score(ground_truth2, predicted_text2, case_sensitive=True)}")
    print()

    # Example with punctuation
    ground_truth3 = "Hello, world! How are you doing today?"
    predicted_text3 = "Hello world, how are you doing today"
    print("Example 3 - Punctuation Handling:")
    print(f"Ground Truth: '{ground_truth3}'")
    print(f"LLM Response: '{predicted_text3}'")
    print(f"METEOR Score: {compute_meteor_score(ground_truth3, predicted_text3)}")
    print()

    # Example 4: Using scorer classes
    print("Example 4 - Using Scorer Classes:")
    meteor_scorer = SimpleMETEORScorer()
    meteor_custom_scorer = SimpleMETEORScorer(case_sensitive=True)
    print(f"METEOR (default): {meteor_scorer(ground_truth2, predicted_text2)}")
    print(f"METEOR (case sensitive): {meteor_custom_scorer(ground_truth2, predicted_text2)}")
    print()

    # Example 5: Corpus-level METEOR
    print("Example 5 - Corpus METEOR:")
    ground_truths = [
        "The cat sat on the mat",
        "It is raining today",
        "Machine learning is interesting"
    ]
    predicted_texts = [
        "A cat sits on the mat",
        "Today it rains",
        "ML is fascinating"
    ]
    corpus_score = compute_corpus_meteor_score(ground_truths, predicted_texts)
    print(f"Corpus METEOR Score: {corpus_score}")
    
    # Individual sentence scores for comparison
    print("Individual METEOR scores:")
    for i, (gt, pred) in enumerate(zip(ground_truths, predicted_texts)):
        score = compute_meteor_score(gt, pred)
        print(f"  Sentence {i+1}: {score}")

    # Example 6: Simple test to debug
    print("\nExample 6 - Simple Test:")
    simple_gt = "The cat sits"
    simple_pred = "A cat sits"
    print(f"Simple Ground Truth: '{simple_gt}'")
    print(f"Simple Prediction: '{simple_pred}'")
    score = compute_meteor_score(simple_gt, simple_pred)
    print(f"METEOR Score: {score}")