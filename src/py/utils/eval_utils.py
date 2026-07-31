# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
import pandas as pd
import numpy as np
import os
import re
import sys
import json
from typing import List, Dict, Any, Optional, Tuple
import asyncio
from pathlib import Path
import subprocess

def extract_question_content(user_prompt: str) -> str:
    """Extract question from user_prompt field"""
    if not user_prompt or not isinstance(user_prompt, str):
        return ""
    
    # Try to extract from <QUESTION>...</QUESTION> tags
    question_match = re.search(r'<QUESTION>(.*?)</QUESTION>', user_prompt, re.DOTALL)
    if question_match:
        return question_match.group(1).strip()
    
    # Fallback: return the whole user_prompt if no tags found
    return user_prompt.strip()
    
def extract_answer_content(text: str) -> str:
    """Extract content between <ANSWER> tags - EXACT COPY from reference"""
    if not isinstance(text, str):
        return str(text) if text is not None else ""
    
    pattern = r'<ANSWER>(.*?)</ANSWER>'
    matches = re.findall(pattern, text, re.DOTALL | re.IGNORECASE)
    return matches[0].strip() if matches else text.strip()

def extract_experiment_name_from_s3_path(s3_path: str) -> str:
    """Extract experiment name from S3 path - EXACT COPY from reference"""
    s3_path = s3_path.rstrip('/')
    path_parts = s3_path.split('/')
    for part in reversed(path_parts):
        if part.endswith('_inference'):
            return part[:-10]
    raise ValueError(f"Could not extract experiment name from: {s3_path}")

def construct_parquet_filename(experiment_name: str) -> str:
    """Construct parquet filename from experiment name - EXACT COPY from reference"""
    return f"generated_texts_{experiment_name}.parquet"

async def download_from_s3_async(s3_directory_path: str, local_output_folder: str) -> Tuple[Optional[str], Optional[str]]:
    """Download parquet file from S3 asynchronously - EXACT COPY from reference"""
    def _download():
        try:
            experiment_name = extract_experiment_name_from_s3_path(s3_directory_path)
            parquet_filename = construct_parquet_filename(experiment_name)
            s3_file_path = f"{s3_directory_path.rstrip('/')}/{parquet_filename}"
            
            Path(local_output_folder).mkdir(parents=True, exist_ok=True)
            local_file_path = Path(local_output_folder) / parquet_filename
            
            cmd = ["aws", "s3", "cp", s3_file_path, str(local_file_path)]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            
            return str(local_file_path), experiment_name
        except Exception as e:
            print(f"✗ Error downloading: {e}")
            return None, None
    
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _download)

def read_parquet_file(file_path: str) -> pd.DataFrame:
    """Read parquet file with fallback methods - EXACT COPY from reference"""
    engines = [None, 'pyarrow', 'fastparquet']
    
    for engine in engines:
        try:
            return pd.read_parquet(file_path, engine=engine)
        except:
            continue
    
    try:
        import pyarrow.parquet as pq
        table = pq.read_table(file_path)
        return table.to_pandas()
    except:
        pass
    
    raise Exception("Failed to read parquet file with all methods")