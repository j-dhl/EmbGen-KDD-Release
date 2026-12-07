import pandas as pd
import numpy as np
import os
import re
import time
import sys
import json
import yaml
import asyncio
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import nest_asyncio
from tqdm.asyncio import tqdm as async_tqdm
from tqdm import tqdm
from aiolimiter import AsyncLimiter
import threading

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Import only required metric modules. These four are siblings in this
# directory: relative imports resolve them when the module is imported as
# evals.pipeline, while running this file as a script puts its own directory on
# sys.path and needs the absolute form.
if __package__:
    from .bleu import compute_bleu1, compute_bleu2, compute_bleu4, set_nltk_data_path as set_bleu_nltk_path
    from .meteor import compute_meteor_score, set_nltk_data_path as set_meteor_nltk_path
    from .rouge import compute_rouge_scores, set_nltk_data_path as set_rouge_nltk_path
    from .EmbeddingSimilarity import compute_embedding_similarity
else:
    from bleu import compute_bleu1, compute_bleu2, compute_bleu4, set_nltk_data_path as set_bleu_nltk_path
    from meteor import compute_meteor_score, set_nltk_data_path as set_meteor_nltk_path
    from rouge import compute_rouge_scores, set_nltk_data_path as set_rouge_nltk_path
    from EmbeddingSimilarity import compute_embedding_similarity
from utils.llm_utils import query_llm_with_retry
from utils.data_utils import load_config
from utils.eval_utils import extract_question_content, extract_answer_content, extract_experiment_name_from_s3_path, construct_parquet_filename, download_from_s3_async, read_parquet_file
from prompts.evaluation import AnswerQualityJudge

# Enable nested asyncio
nest_asyncio.apply()

# ============================================================================
# CONFIGURATION
# ============================================================================
def load_eval_config(config_path: str) -> Dict[str, Any]:
    """Load evaluation configuration from YAML file"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        raise RuntimeError(f"Failed to load config from {config_path}: {e}")

def get_pipeline_config(eval_config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract pipeline configuration from eval config"""
    params = eval_config.get('parameters', {})
    
    return {
        'model': params.get('model', 'gpt-4o'),
        'batch_size': params.get('batch_size', 10),
        'max_concurrent_files': params.get('max_concurrent_files', 5),
        'rate_limit_per_second': params.get('rate_limit_per_second', 2),
        'max_retries': params.get('max_retries', 100),
        'timeout': params.get('timeout', 90.0),
        'temperature': params.get('temperature', 0.001),
        'max_tokens': params.get('max_tokens', 4000),
        'reps': params.get('reps', 1)  
    }

def get_nltk_data_path(eval_config: Dict[str, Any]) -> str:
    """Extract NLTK data path from eval config"""
    embeddings_config = eval_config.get('parameters', {}).get('embeddings_model', {})
    return embeddings_config.get('nltk_data', './models/nltk_data')

def get_dataset_name(eval_config: Dict[str, Any]) -> str:
    """Extract dataset name from eval config"""
    paths = eval_config.get('paths', {})
    return paths.get('dataset_name', 'squad')

def get_output_path(eval_config: Dict[str, Any]) -> str:
    """Extract output path from eval config"""
    paths = eval_config.get('paths', {})
    output_path = paths.get('output', None)
    return output_path

# Global lock for NLTK operations to ensure thread safety
NLTK_LOCK = threading.Lock()

# ============================================================================
# NLTK INITIALIZATION
# ============================================================================

def initialize_nltk_globally(nltk_data_path: Optional[str] = None):
    """Initialize NLTK data path globally"""
    _path = nltk_data_path or './models/nltk_data'
    
    # Set for all modules
    set_bleu_nltk_path(_path)
    set_meteor_nltk_path(_path)
    set_rouge_nltk_path(_path)
    
    try:
        from nltk.tokenize import word_tokenize
        test_tokens = word_tokenize("test sentence")
        print(f"✓ NLTK initialized: {_path}")
        return True
    except Exception as e:
        print(f"⚠ NLTK initialization warning: {e}")
        return False

# ============================================================================
# LLM EVALUATOR
# ============================================================================

@dataclass
class EvaluationResult:
    """Lightweight evaluation result container"""
    overall_score: Optional[int] = None
    factual_accuracy_score: Optional[str] = None
    completeness_score: Optional[str] = None
    relevance_score: Optional[str] = None
    clarity_score: Optional[str] = None
    provides_extra_context: Optional[bool] = None
    richer_than_ground_truth: Optional[bool] = None
    error: Optional[str] = None

class SimpleLLMEvaluator:
    """LLM evaluator using AnswerQualityJudge prompt"""
    
    def __init__(self, api_base: str, api_key: str, config: dict):
        self.api_base = api_base
        self.api_key = api_key
        self.model = config.get('model', 'gpt-4o')
        self.temperature = config.get('temperature', 0.1)
        self.max_tokens = config.get('max_tokens', 4000)
        self.max_retries = config.get('max_retries', 50)
        self.timeout = config.get('timeout', 90.0)
        self.limiter = AsyncLimiter(config.get('rate_limit_per_second', 5), 1)
        self.reps = config.get('reps', 1)  # NEW: Store reps
        
        # Initialize the judge prompt
        self.judge = AnswerQualityJudge()
        self.system_prompt = self.judge.system_prompt()
        self.max_parse_retries = 3
    
    def _is_valid_result(self, result: EvaluationResult) -> bool:
        """Check if the evaluation result has all required fields"""
        if result.error is not None:
            return False
        
        required_fields = [
            result.overall_score,
            result.factual_accuracy_score,
            result.completeness_score,
            result.relevance_score,
            result.clarity_score,
            result.provides_extra_context,
            result.richer_than_ground_truth
        ]
        
        return all(field is not None for field in required_fields)
    
    def _parse_response(self, response: str) -> EvaluationResult:
        """Parse LLM response into EvaluationResult"""
        try:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(0))
                
                result = EvaluationResult(
                    overall_score=parsed.get('overall_assessment', {}).get('score'),
                    factual_accuracy_score=parsed.get('factual_accuracy', {}).get('score'),
                    completeness_score=parsed.get('completeness', {}).get('score'),
                    relevance_score=parsed.get('relevance', {}).get('score'),
                    clarity_score=parsed.get('clarity', {}).get('score'),
                    provides_extra_context=parsed.get('additional_value', {}).get('provides_extra_context'),
                    richer_than_ground_truth=parsed.get('additional_value', {}).get('richer_than_ground_truth')
                )
                
                return result
        except Exception as e:
            return EvaluationResult(error=f"parse_error: {str(e)}")
        
        return EvaluationResult(error="json_not_found")
    
    async def evaluate_async(self, question: str, ground_truth: str, predicted: str) -> EvaluationResult:
        """Evaluate a single answer asynchronously with retry logic"""
        user_prompt = self.judge.user_prompt(question, ground_truth, predicted)
        
        for attempt in range(self.max_parse_retries):
            try:
                async with self.limiter:
                    response = await query_llm_with_retry(
                        api_base=self.api_base,
                        api_key=self.api_key,
                        system_prompt=self.system_prompt,
                        user_prompt=user_prompt,
                        model=self.model,
                        timeout=self.timeout,
                        max_retries=self.max_retries,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens
                    )
                    
                    if not response:
                        if attempt < self.max_parse_retries - 1:
                            continue
                        return EvaluationResult(error="empty_response_after_retries")
                    
                    result = self._parse_response(response)
                    
                    if self._is_valid_result(result):
                        return result
                    else:
                        if attempt < self.max_parse_retries - 1:
                            # Only print on last retry for cleaner output
                            if attempt == self.max_parse_retries - 2:
                                missing = []
                                if result.overall_score is None: missing.append("overall")
                                if result.provides_extra_context is None: missing.append("extra_context")
                                if result.richer_than_ground_truth is None: missing.append("richer")
                                print(f"    ⚠ Retrying incomplete response (missing: {', '.join(missing)})")
                            continue
                        else:
                            return EvaluationResult(error="incomplete_response_after_retries")
                    
            except Exception as e:
                if attempt < self.max_parse_retries - 1:
                    continue
                return EvaluationResult(error=f"api_error: {str(e)}")
        
        return EvaluationResult(error="max_retries_exceeded")
        
    async def evaluate_async_with_repetition(
        self, 
        question: str, 
        ground_truth: str, 
        predicted: str
    ) -> EvaluationResult:
        """
        Evaluate a single answer multiple times and return averaged result.
        """
        if self.reps <= 1:
            # If reps is 1, use normal evaluation
            return await self.evaluate_async(question, ground_truth, predicted)
        
        # Collect multiple evaluations
        all_results = []
        for rep in range(self.reps):
            result = await self.evaluate_async(question, ground_truth, predicted)
            if self._is_valid_result(result):
                all_results.append(result)
        
        # If no valid results, return error
        if not all_results:
            return EvaluationResult(error=f"no_valid_results_after_{self.reps}_reps")
        
        # Average numeric scores
        avg_result = EvaluationResult()
        
        # Average overall_score
        overall_scores = [r.overall_score for r in all_results if r.overall_score is not None]
        if overall_scores:
            avg_result.overall_score = sum(overall_scores) / len(overall_scores)
        
        # Average factual_accuracy (convert Strong/Adequate/Weak to numbers, then back)
        score_mapping = {"Strong": 3, "Adequate": 2, "Weak": 1}
        reverse_mapping = {3: "Strong", 2: "Adequate", 1: "Weak"}
        
        factual_scores = [score_mapping.get(r.factual_accuracy_score) 
                         for r in all_results if r.factual_accuracy_score]
        if factual_scores:
            avg_factual = sum(factual_scores) / len(factual_scores)
            avg_result.factual_accuracy_score = reverse_mapping.get(round(avg_factual))
        
        completeness_scores = [score_mapping.get(r.completeness_score) 
                              for r in all_results if r.completeness_score]
        if completeness_scores:
            avg_completeness = sum(completeness_scores) / len(completeness_scores)
            avg_result.completeness_score = reverse_mapping.get(round(avg_completeness))
        
        relevance_scores = [score_mapping.get(r.relevance_score) 
                           for r in all_results if r.relevance_score]
        if relevance_scores:
            avg_relevance = sum(relevance_scores) / len(relevance_scores)
            avg_result.relevance_score = reverse_mapping.get(round(avg_relevance))
        
        clarity_scores = [score_mapping.get(r.clarity_score) 
                         for r in all_results if r.clarity_score]
        if clarity_scores:
            avg_clarity = sum(clarity_scores) / len(clarity_scores)
            avg_result.clarity_score = reverse_mapping.get(round(avg_clarity))
        
        # Majority vote for boolean fields
        extra_context_votes = [r.provides_extra_context for r in all_results 
                              if r.provides_extra_context is not None]
        if extra_context_votes:
            avg_result.provides_extra_context = sum(extra_context_votes) / len(extra_context_votes) >= 0.5
        
        richer_votes = [r.richer_than_ground_truth for r in all_results 
                       if r.richer_than_ground_truth is not None]
        if richer_votes:
            avg_result.richer_than_ground_truth = sum(richer_votes) / len(richer_votes) >= 0.5
        
        return avg_result


# ============================================================================
# CORE METRIC CALCULATION
# ============================================================================

def calculate_metrics_single_row_threadsafe(ground_truth: str, predicted_text: str) -> Dict[str, Any]:
    """Thread-safe metric calculation with NLTK lock"""
    clean_ground_truth = extract_answer_content(ground_truth)
    clean_ground_truth = str(clean_ground_truth) if clean_ground_truth is not None else ""
    predicted_text = str(predicted_text) if predicted_text is not None else ""
    
    if not clean_ground_truth.strip() or not predicted_text.strip():
        return {
            'BLEU-1': 0.0, 'BLEU-2': 0.0, 'BLEU-4': 0.0,
            'ROUGE-1': 0.0, 'ROUGE-2': 0.0, 'ROUGE-L': 0.0,
            'METEOR': 0.0, 'Embedding_Similarity': 0.0,
        }
    
    with NLTK_LOCK:
        try:
            bleu1_score = compute_bleu1(clean_ground_truth, predicted_text)
            bleu2_score = compute_bleu2(clean_ground_truth, predicted_text)
            bleu4_score = compute_bleu4(clean_ground_truth, predicted_text)
        except Exception as e:
            bleu1_score = bleu2_score = bleu4_score = 0.0
        
        try:
            rouge_scores = compute_rouge_scores(clean_ground_truth, predicted_text, rouge_types=["rouge1", "rouge2", "rougeL"])
            rouge1_score = rouge_scores.get("rouge1", 0.0)
            rouge2_score = rouge_scores.get("rouge2", 0.0)
            rouge_l_score = rouge_scores.get("rougeL", 0.0)
        except Exception as e:
            rouge1_score = rouge2_score = rouge_l_score = 0.0
        
        try:
            meteor_score = compute_meteor_score(clean_ground_truth, predicted_text)
        except Exception as e:
            meteor_score = 0.0
    
    try:
        embedding_sim = compute_embedding_similarity(clean_ground_truth, predicted_text, normalization="linear")
    except Exception as e:
        embedding_sim = 0.0
    
    return {
        'BLEU-1': bleu1_score, 'BLEU-2': bleu2_score, 'BLEU-4': bleu4_score,
        'ROUGE-1': rouge1_score, 'ROUGE-2': rouge2_score, 'ROUGE-L': rouge_l_score,
        'METEOR': meteor_score, 'Embedding_Similarity': embedding_sim,
    }

def calculate_traditional_metrics_batch_sequential(batch_data: List[Tuple[str, str]]) -> List[Dict[str, float]]:
    """Calculate traditional metrics sequentially"""
    results = []
    for ground_truth, predicted in batch_data:
        metrics = calculate_metrics_single_row_threadsafe(ground_truth, predicted)
        results.append(metrics)
    return results

async def calculate_llm_metrics_batch(
    batch_data: List[Tuple[str, str, str]],
    llm_evaluator: Optional[SimpleLLMEvaluator]
) -> List[Dict[str, Any]]:
    """Calculate LLM metrics for a batch asynchronously"""
    if not llm_evaluator:
        return [{
            'LLM_Overall_Score': None, 'LLM_Factual_Accuracy': None,
            'LLM_Completeness': None, 'LLM_Relevance': None, 'LLM_Clarity': None,
            'LLM_Provides_Extra_Context': None, 'LLM_Richer_Than_Ground_Truth': None,
            'LLM_Error': 'no_evaluator'
        } for _ in batch_data]
    
    # MODIFIED: Use the new method with repetition
    tasks = [
        llm_evaluator.evaluate_async_with_repetition(question, extract_answer_content(gt), pred)
        for question, gt, pred in batch_data
    ]
    
    llm_results = await asyncio.gather(*tasks)
    
    score_mapping = {"Strong": 3, "Adequate": 2, "Weak": 1}
    results = []
    
    for llm_result in llm_results:
        if llm_result.error is None:
            result = {
                'LLM_Overall_Score': llm_result.overall_score,
                'LLM_Factual_Accuracy': score_mapping.get(llm_result.factual_accuracy_score),
                'LLM_Completeness': score_mapping.get(llm_result.completeness_score),
                'LLM_Relevance': score_mapping.get(llm_result.relevance_score),
                'LLM_Clarity': score_mapping.get(llm_result.clarity_score),
                'LLM_Provides_Extra_Context': llm_result.provides_extra_context,
                'LLM_Richer_Than_Ground_Truth': llm_result.richer_than_ground_truth,
                'LLM_Error': None
            }
        else:
            result = {
                'LLM_Overall_Score': None, 'LLM_Factual_Accuracy': None,
                'LLM_Completeness': None, 'LLM_Relevance': None, 'LLM_Clarity': None,
                'LLM_Provides_Extra_Context': None, 'LLM_Richer_Than_Ground_Truth': None,
                'LLM_Error': llm_result.error
            }
        results.append(result)
    
    return results

async def calculate_all_metrics_batch(
    batch_data: List[Tuple[str, str, str]],  # Now includes question
    llm_evaluator: Optional[SimpleLLMEvaluator]
) -> List[Dict[str, Any]]:
    """Calculate all metrics for a batch"""
    # Extract just ground truth and predicted for traditional metrics
    traditional_batch = [(gt, pred) for question, gt, pred in batch_data]
    traditional_metrics_list = calculate_traditional_metrics_batch_sequential(traditional_batch)
    
    llm_metrics_list = await calculate_llm_metrics_batch(batch_data, llm_evaluator)
    
    combined_results = []
    for trad_metrics, llm_metrics in zip(traditional_metrics_list, llm_metrics_list):
        combined = {**trad_metrics}
        combined.update(llm_metrics)
        combined_results.append(combined)
    
    return combined_results

# ============================================================================
# FILE PROCESSING
# ============================================================================

async def process_single_file_async(
    input_file_path: str,
    experiment_name: str,
    output_folder_path: str,
    s3_path: Optional[str],
    llm_evaluator: Optional[SimpleLLMEvaluator],
    batch_size: int = 10
) -> Optional[Dict[str, Any]]:
    """Process a single file with batched metric calculation"""
    # Read data
    try:
        df = read_parquet_file(input_file_path)
    except Exception as e:
        print(f"  ✗ {experiment_name}: Failed to read file - {e}")
        return None
    
    # Validate columns
    required_columns = ['original_assistant', 'generated_text', 'user_prompt']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"  ✗ {experiment_name}: Missing required columns: {missing_columns}")
        return None
    
    batch_data_list = [
        (
            extract_question_content(row['user_prompt']),  
            row['original_assistant'],
            row['generated_text']
        )
        for _, row in df.iterrows()
    ]
    
    batches = [batch_data_list[i:i + batch_size]
               for i in range(0, len(batch_data_list), batch_size)]
    
    # Process all batches with progress bar
    all_metrics = []
    with tqdm(total=len(batch_data_list), desc=f"  {experiment_name[:55]}", leave=False, ncols=100) as pbar:
        for batch in batches:
            batch_metrics = await calculate_all_metrics_batch(batch, llm_evaluator)
            all_metrics.extend(batch_metrics)
            pbar.update(len(batch))
    
    # Save detailed results
    save_detailed_results(df, all_metrics, input_file_path, output_folder_path, experiment_name)
    
    # Calculate averages
    metrics_df = pd.DataFrame(all_metrics)
    avg_metrics = {}
    
    # Count LLM errors
    llm_error_count = 0
    if 'LLM_Error' in metrics_df.columns:
        llm_error_count = metrics_df['LLM_Error'].notna().sum()
    
    for col in metrics_df.columns:
        if col.startswith('LLM_') and col not in ['LLM_Provides_Extra_Context', 'LLM_Richer_Than_Ground_Truth', 'LLM_Error']:
            valid_values = metrics_df[col].dropna()
            avg_metrics[col] = valid_values.mean() if len(valid_values) > 0 else None
        elif col not in ['LLM_Provides_Extra_Context', 'LLM_Richer_Than_Ground_Truth', 'LLM_Error']:
            avg_metrics[col] = metrics_df[col].mean()
    
    # Calculate boolean rates
    provides_extra_context_rate = 0.0
    richer_than_ground_truth_rate = 0.0
    
    if 'LLM_Provides_Extra_Context' in metrics_df.columns:
        context_col = metrics_df['LLM_Provides_Extra_Context']
        valid_context = context_col[context_col.notna()]
        if len(valid_context) > 0:
            true_count = (valid_context == True).sum()
            provides_extra_context_rate = float(true_count) / len(valid_context)
    
    if 'LLM_Richer_Than_Ground_Truth' in metrics_df.columns:
        richer_col = metrics_df['LLM_Richer_Than_Ground_Truth']
        valid_richer = richer_col[richer_col.notna()]
        if len(valid_richer) > 0:
            true_count = (valid_richer == True).sum()
            richer_than_ground_truth_rate = float(true_count) / len(valid_richer)
    
    # Prepare result row
    result_row = {
        'inference_path': s3_path if s3_path else input_file_path,
        'experiment_name': experiment_name,
        'BLEU-1': round(avg_metrics['BLEU-1'], 4),
        'BLEU-2': round(avg_metrics['BLEU-2'], 4),
        'BLEU-4': round(avg_metrics['BLEU-4'], 4),
        'ROUGE-1': round(avg_metrics['ROUGE-1'], 4),
        'ROUGE-2': round(avg_metrics['ROUGE-2'], 4),
        'ROUGE-L': round(avg_metrics['ROUGE-L'], 4),
        'METEOR': round(avg_metrics['METEOR'], 4),
        'Embedding_Similarity': round(avg_metrics['Embedding_Similarity'], 4),
        'LLM_Overall_Score': round(avg_metrics['LLM_Overall_Score'], 4) if avg_metrics.get('LLM_Overall_Score') else None,
        'LLM_Factual_Accuracy': round(avg_metrics['LLM_Factual_Accuracy'], 4) if avg_metrics.get('LLM_Factual_Accuracy') else None,
        'LLM_Completeness': round(avg_metrics['LLM_Completeness'], 4) if avg_metrics.get('LLM_Completeness') else None,
        'LLM_Relevance': round(avg_metrics['LLM_Relevance'], 4) if avg_metrics.get('LLM_Relevance') else None,
        'LLM_Clarity': round(avg_metrics['LLM_Clarity'], 4) if avg_metrics.get('LLM_Clarity') else None,
        'LLM_Provides_Extra_Context_Rate': round(provides_extra_context_rate, 4),
        'LLM_Richer_Than_Ground_Truth_Rate': round(richer_than_ground_truth_rate, 4),
        'LLM_Error_Count': llm_error_count,
        'num_samples': len(df)
    }
    
    metrics_summary = f"BLEU-4: {result_row['BLEU-4']:.3f} | ROUGE-L: {result_row['ROUGE-L']:.3f} | METEOR: {result_row['METEOR']:.3f}"
    if result_row['LLM_Overall_Score'] is not None:
        metrics_summary += f" | LLM: {result_row['LLM_Overall_Score']:.2f}"
    if llm_error_count > 0:
        metrics_summary += f" | Errors: {llm_error_count}"
    
    print(f"  ✓ {experiment_name[:55]}: {metrics_summary}")
    
    return result_row
    
def save_detailed_results(df: pd.DataFrame, metrics_list: List[Dict], input_filename: str, output_folder_path: str, experiment_name: str):
    """Save detailed row-by-row results"""
    intermediate_folder = Path(output_folder_path) / "intermediate"
    intermediate_folder.mkdir(parents=True, exist_ok=True)
    
    detailed_df = df.copy()
    metrics_df = pd.DataFrame(metrics_list)
    
    for col in metrics_df.columns:
        detailed_df[col] = metrics_df[col]
    
    detailed_df['cleaned_ground_truth'] = detailed_df['original_assistant'].apply(extract_answer_content)
    
    csv_filename = Path(input_filename).stem + '.csv'
    output_csv_path = intermediate_folder / csv_filename
    detailed_df.to_csv(output_csv_path, index=False)

def save_summary_results(all_results: List[Dict], output_folder_path: str):
    """Save summary results to Excel"""
    Path(output_folder_path).mkdir(parents=True, exist_ok=True)
    output_file_path = Path(output_folder_path) / "metrics.xlsx"
    
    column_order = [
        'inference_path', 'experiment_name', 'BLEU-1', 'BLEU-2', 'BLEU-4',
        'ROUGE-1', 'ROUGE-2', 'ROUGE-L', 'METEOR', 'Embedding_Similarity',
        'LLM_Overall_Score', 'LLM_Factual_Accuracy', 'LLM_Completeness',
        'LLM_Relevance', 'LLM_Clarity',
        'LLM_Provides_Extra_Context_Rate', 'LLM_Richer_Than_Ground_Truth_Rate',
        'LLM_Error_Count', 'num_samples'
    ]
    
    results_df = pd.DataFrame(all_results)
    available_columns = [col for col in column_order if col in results_df.columns]
    results_df = results_df[available_columns]
    
    results_df.to_excel(output_file_path, index=False)
    print(f"\n✓ Summary saved: {output_file_path}")

# ============================================================================
# MAIN ORCHESTRATION
# ============================================================================

async def process_experiment_from_s3(
    s3_directory_path: str,
    experiment_name: str,
    output_folder_path: str,
    llm_evaluator: Optional[SimpleLLMEvaluator],
    batch_size: int
) -> Optional[Dict[str, Any]]:
    """Download and process a single experiment from S3"""
    
    local_file_path, extracted_name = await download_from_s3_async(s3_directory_path, output_folder_path)
    
    if not local_file_path or not Path(local_file_path).exists():
        print(f"  ✗ {experiment_name}: Download failed")
        return None
    
    parquet_filename = construct_parquet_filename(extracted_name)
    s3_parquet_path = f"{s3_directory_path.rstrip('/')}/{parquet_filename}"
    
    return await process_single_file_async(
        local_file_path,
        experiment_name,
        output_folder_path,
        s3_parquet_path,
        llm_evaluator,
        batch_size
    )

async def process_multiple_experiments(
    experiments: List[Dict[str, str]],
    output_folder_path: str,
    config: Dict[str, Any]  
):
    """Process multiple experiments"""
    print(f"\n{'='*80}")
    print(f"BATCH EVALUATION PIPELINE")
    print(f"{'='*80}")
    print(f"Model: {config['model']}")
    print(f"Experiments: {len(experiments)} | Batch size: {config['batch_size']} | Concurrent: {config['max_concurrent_files']}")
    print(f"Rate limit: {config['rate_limit_per_second']}/s | Max retries: {config['max_retries']} | Timeout: {config['timeout']}s")
    print(f"LLM Repetitions: {config['reps']}")
    
    # Initialize LLM evaluator
    llm_evaluator = None
    try:
        api_key = os.getenv("API_KEY")
        api_base = os.getenv("API_BASE")
        if api_key and api_base:
            llm_evaluator = SimpleLLMEvaluator(api_base, api_key, config)
            print(f"✓ LLM evaluator ready")
        else:
            print("⚠ No API credentials - skipping LLM metrics")
    except Exception as e:
        print(f"⚠ LLM evaluator failed: {e}")
    
    print(f"{'='*80}\n")
    
    # Process experiments
    successful_results = []
    failed_experiments = []
    
    semaphore = asyncio.Semaphore(config['max_concurrent_files'])
    
    async def process_with_semaphore(exp):
        async with semaphore:
            try:
                result = await process_experiment_from_s3(
                    exp['inference_path'],
                    exp['experiment_name'],
                    output_folder_path,
                    llm_evaluator,
                    config['batch_size']
                )
                if result:
                    return ('success', result)
                else:
                    return ('failed', exp)
            except Exception as e:
                print(f"  ✗ {exp['experiment_name']}: {e}")
                return ('failed', exp)
    
    tasks = [process_with_semaphore(exp) for exp in experiments]
    
    with tqdm(total=len(experiments), desc="Overall Progress", position=0, ncols=100) as pbar:
        for coro in asyncio.as_completed(tasks):
            status, data = await coro
            if status == 'success':
                successful_results.append(data)
            else:
                failed_experiments.append(data)
            pbar.update(1)
    
    # Save summary
    if successful_results:
        save_summary_results(successful_results, output_folder_path)
    
    # Final summary
    print(f"\n{'='*80}")
    print(f"COMPLETED")
    print(f"{'='*80}")
    print(f"✅ Success: {len(successful_results)}/{len(experiments)}")
    
    if failed_experiments:
        print(f"❌ Failed: {len(failed_experiments)}")
        for exp in failed_experiments[:5]:  # Show first 5 failures
            print(f"   - {exp['experiment_name']}")
        if len(failed_experiments) > 5:
            print(f"   ... and {len(failed_experiments) - 5} more")
    
    print(f"\n📁 Output: {output_folder_path}/metrics.xlsx")
    print(f"{'='*80}\n")
    
    return {
        'total': len(experiments),
        'successful': len(successful_results),
        'failed': len(failed_experiments),
        'results': successful_results
    }
# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

async def main():
    """Main entry point"""
    start_time = time.time()
    
    # Load configuration
    current_dir = os.path.dirname(__file__)  
    relative_config_path = os.path.join(current_dir, '../config/eval.yaml')
    config_path = os.path.abspath(relative_config_path)
    
    try:
        eval_config = load_eval_config(config_path)
        print(f"✓ Loaded config from: {config_path}")
    except Exception as e:
        print(f"✗ Error loading config: {e}")
        return
    
    # Extract configuration components
    pipeline_config = get_pipeline_config(eval_config)
    nltk_data_path = get_nltk_data_path(eval_config)
    dataset_name = get_dataset_name(eval_config)
    
    # Get base output path from config
    base_output_path = get_output_path(eval_config)
    
    # Construct full output folder path with dataset name
    output_folder_path = os.path.join(base_output_path, dataset_name)
    
    # Initialize NLTK with path from config
    initialize_nltk_globally(nltk_data_path)
    
    # Set up paths
    json_file_path = os.path.join(output_folder_path, "inference_results.json")
    
    print(f"✓ Output folder: {output_folder_path}")
    print(f"✓ Looking for: {json_file_path}")
    
    # Load experiments
    try:
        with open(json_file_path, 'r') as f:
            experiments = json.load(f)
        print(f"✓ Loaded {len(experiments)} experiments from: {json_file_path}")
    except Exception as e:
        print(f"✗ Error loading experiments: {e}")
        return
    
    # Validate
    if not isinstance(experiments, list) or not experiments:
        print("✗ Invalid experiments file format")
        return
    
    if not all('inference_path' in exp and 'experiment_name' in exp for exp in experiments):
        print("✗ Experiments must have 'inference_path' and 'experiment_name'")
        return
    
    # Process
    results = await process_multiple_experiments(experiments, output_folder_path, pipeline_config)
    
    # Calculate elapsed time
    elapsed_time = time.time() - start_time
    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    seconds = int(elapsed_time % 60)
    
    # Format time string
    if hours > 0:
        time_str = f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        time_str = f"{minutes}m {seconds}s"
    else:
        time_str = f"{seconds}s"
    
    success_rate = 100 * results['successful'] / results['total'] if results['total'] > 0 else 0
    print(f"🏁 Pipeline complete: {success_rate:.1f}% success rate | Time: {time_str}")

if __name__ == "__main__":
    asyncio.run(main())