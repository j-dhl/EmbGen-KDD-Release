"""
Embedding Similarity Function
"""
from sentence_transformers import SentenceTransformer, util
import numpy as np
import torch
from typing import Union, Optional

DEFAULT_EMBEDDING_MODEL_PATH = './models/all-mpnet-base-v2'

def compute_embedding_similarity(
    ground_truth: str,
    predicted_text: str,
    model_path: Optional[str] = None,
    normalization: str = "none"  # "none", "linear", "positive_only"
) -> float:
    """
    Compute semantic similarity between ground truth and predicted text using embeddings.
    
    Args:
        ground_truth (str): The reference/ground truth text
        predicted_text (str): The generated/predicted text to evaluate
        model_path (str, optional): Path to the embedding model
        normalization (str): How to normalize the similarity score:
            - "none": Keep original cosine similarity [-1,1]
            - "linear": Scale to [0,1] using (sim+1)/2
            - "positive_only": Clamp negative values to 0
        
    Returns:
        float: Similarity score (range depends on normalization)
    """
    # Set default model path
    if model_path is None:
        model_path = DEFAULT_EMBEDDING_MODEL_PATH
    
    # Input validation
    if not isinstance(ground_truth, str) or not isinstance(predicted_text, str):
        raise ValueError("Both ground_truth and predicted_text must be strings")
    
    if not ground_truth.strip() or not predicted_text.strip():
        return 0.0
    
    try:
        # Load the embedding model
        model = SentenceTransformer(model_path)
        
        # Generate embeddings for both texts
        ground_truth_embedding = model.encode(ground_truth, convert_to_tensor=True)
        predicted_embedding = model.encode(predicted_text, convert_to_tensor=True)
        
        # Compute cosine similarity
        similarity = util.cos_sim(ground_truth_embedding, predicted_embedding).item()
        
        # Apply normalization
        if normalization == "linear":
            # Scale [-1,1] to [0,1]
            similarity = (similarity + 1.0) / 2.0
        elif normalization == "positive_only":
            # Clamp negative values to 0
            similarity = max(0.0, similarity)
        elif normalization == "none":
            # Keep original range, just ensure bounds
            similarity = max(-1.0, min(1.0, similarity))
        else:
            raise ValueError("normalization must be 'none', 'linear', or 'positive_only'")
        
        return round(float(similarity), 4)
        
    except Exception as e:
        print(f"Error computing embedding similarity: {e}")
        return 0.0 if normalization == "positive_only" else (0.5 if normalization == "linear" else 0.0)
    
def compute_corpus_embedding_similarity(
    ground_truths: list[str],
    predicted_texts: list[str],
    model_path: Optional[str] = None,
    normalization: str = "none"  # Add this parameter
) -> float:
    """
    Compute average embedding similarity for multiple text pairs.
    
    Args:
        ground_truths (List[str]): List of reference texts
        predicted_texts (List[str]): List of predicted texts
        model_path (str, optional): Path to the embedding model
        normalization (str): How to normalize similarity scores
        
    Returns:
        float: Average embedding similarity across all pairs
    """
    # Input validation
    if len(ground_truths) != len(predicted_texts):
        raise ValueError("ground_truths and predicted_texts must have the same length")
    
    if not ground_truths or not predicted_texts:
        return 0.0
    
    # Compute similarity for each pair and average
    similarities = []
    for gt, pred in zip(ground_truths, predicted_texts):
        similarity = compute_embedding_similarity(
            gt, pred, 
            model_path, 
            normalization  # Pass the normalization parameter here!
        )
        similarities.append(similarity)
    
    return round(sum(similarities) / len(similarities), 4)

# Example usage and testing
if __name__ == "__main__":
    print("=== Embedding Similarity Testing ===\n")
    
    # Test examples
    ground_truth1 = "The cat is sitting on the mat"
    predicted_text1 = "A cat sits on the mat"
    
    print("Example 1 - Basic Similarity:")
    print(f"Ground Truth: '{ground_truth1}'")
    print(f"Predicted: '{predicted_text1}'")
    similarity1 = compute_embedding_similarity(ground_truth1, predicted_text1, normalization="none")
    print(f"Embedding Similarity: {similarity1}")
    print()
    
    # Test with synonyms
    ground_truth2 = "The automobile is fast"
    predicted_text2 = "The car is quick"
    
    print("Example 2 - Synonym Detection:")
    print(f"Ground Truth: '{ground_truth2}'")
    print(f"Predicted: '{predicted_text2}'")
    similarity2 = compute_embedding_similarity(ground_truth2, predicted_text2, normalization="none")
    print(f"Embedding Similarity: {similarity2}")
    print()
    
    # Test with different meanings
    ground_truth3 = "I love programming computers"
    predicted_text3 = "I hate cooking food"
    
    print("Example 3 - Different Meanings:")
    print(f"Ground Truth: '{ground_truth3}'")
    print(f"Predicted: '{predicted_text3}'")
    similarity3 = compute_embedding_similarity(ground_truth3, predicted_text3, normalization="none")
    print(f"Embedding Similarity: {similarity3}")
    print()
    
    # Test corpus-level similarity
    print("Example 4 - Corpus Similarity:")
    ground_truths = [
        "The cat sat on the mat",
        "It is raining today",
        "Machine learning is interesting"
    ]
    predicted_texts = [
        "A cat sits on the mat",
        "Today it rains",
        "AI is fascinating"
    ]
    
    # Fix: Pass the normalization parameter
    corpus_similarity = compute_corpus_embedding_similarity(
        ground_truths, 
        predicted_texts,
        normalization="none"  # Add this parameter
    )
    print(f"Corpus Embedding Similarity: {corpus_similarity}")
    
    # Individual similarities for comparison
    print("Individual similarities:")
    for i, (gt, pred) in enumerate(zip(ground_truths, predicted_texts)):
        sim = compute_embedding_similarity(gt, pred, normalization="none")  # Add normalization parameter
        print(f"  Pair {i+1}: {sim}")
    
    # Test different normalization methods
    print("\nExample 5 - Different Normalization Methods:")
    test_gt = "The cat is sleeping"
    test_pred = "A cat sleeps"
    
    none_sim = compute_embedding_similarity(test_gt, test_pred, normalization="none")
    linear_sim = compute_embedding_similarity(test_gt, test_pred, normalization="linear")
    positive_sim = compute_embedding_similarity(test_gt, test_pred, normalization="positive_only")
    
    print(f"Ground Truth: '{test_gt}'")
    print(f"Predicted: '{test_pred}'")
    print(f"None normalization [-1,1]: {none_sim}")
    print(f"Linear normalization [0,1]: {linear_sim}")
    print(f"Positive only [0,1]: {positive_sim}")