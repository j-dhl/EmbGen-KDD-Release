import warnings
import sys
import torch
import time
import re
import glob
import pandas as pd
import numpy as np
import yaml
import requests
import json
import aiohttp
import asyncio
from aiolimiter import AsyncLimiter
import nest_asyncio
import concurrent.futures
from openai import OpenAI, DefaultHttpxClient
from typing import Dict, List, Tuple, Optional

from dotenv import load_dotenv
import os, subprocess, platform


####################################################################################################

def parse_entigraph_json_with_fallbacks(response: str) -> Optional[Dict]:
    """
    Try multiple strategies to parse JSON from potentially malformed EntiGraph response.
    
    Args:
        response (str): Raw response from LLM
        
    Returns:
        Optional[Dict]: Parsed JSON dict or None if all strategies fail
    """
    # Clean up the response
    response = response.strip()
    if response.startswith('```json'):
        response = response[7:]
    if response.startswith('```'):
        response = response[3:]
    if response.endswith('```'):
        response = response[:-3]
    response = response.strip()
    
    # Strategy 1: Try parsing as-is
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        pass
    
    # Strategy 2: Try to fix incomplete JSON by adding missing closing braces/brackets
    try:
        fixed_response = _fix_incomplete_json(response)
        return json.loads(fixed_response)
    except json.JSONDecodeError:
        pass
    
    # Strategy 3: Extract partial valid entities using regex
    try:
        return _extract_entities_with_regex(response)
    except Exception:
        pass
    
    # Strategy 4: Try to find and extract just the entities array
    try:
        return _extract_entities_array(response)
    except Exception:
        pass
    
    print(f"All JSON parsing strategies failed for response: {response[:200]}...")
    return None

def _fix_incomplete_json(response: str) -> str:
    """
    Attempt to fix incomplete JSON by adding missing closing braces and brackets.
    
    Args:
        response (str): Potentially incomplete JSON string
        
    Returns:
        str: JSON string with added closing braces/brackets
    """
    # Count braces and brackets
    open_braces = response.count('{')
    close_braces = response.count('}')
    open_brackets = response.count('[')
    close_brackets = response.count(']')
    
    # Add missing closing brackets first (for arrays)
    missing_brackets = open_brackets - close_brackets
    for _ in range(missing_brackets):
        response += ']'
    
    # Add missing closing braces
    missing_braces = open_braces - close_braces
    for _ in range(missing_braces):
        response += '}'
    
    return response

def _extract_entities_with_regex(response: str) -> Optional[Dict]:
    """
    Use regex to extract entity objects from malformed JSON.
    
    Args:
        response (str): Malformed JSON response
        
    Returns:
        Optional[Dict]: Extracted entities in proper format or None
    """
    # Pattern to match complete entity objects
    entity_pattern = r'\{\s*"entity"\s*:\s*"([^"]*?)"\s*,\s*"entity_explanation"\s*:\s*"([^"]*?)"\s*\}'
    
    matches = re.findall(entity_pattern, response, re.DOTALL)
    
    if matches:
        entities = []
        for entity_name, explanation in matches:
            entities.append({
                "entity": entity_name.strip(),
                "entity_explanation": explanation.strip()
            })
        return {"entities": entities}
    
    return None

def _extract_entities_array(response: str) -> Optional[Dict]:
    """
    Try to find and extract just the entities array from the response.
    
    Args:
        response (str): Response containing entities array
        
    Returns:
        Optional[Dict]: Extracted entities in proper format or None
    """
    # Look for entities array start
    entities_start = response.find('"entities":')
    if entities_start == -1:
        return None
    
    # Extract from entities start to end
    entities_section = response[entities_start:]
    
    # Find the array start
    array_start = entities_section.find('[')
    if array_start == -1:
        return None
    
    # Try to find matching closing bracket
    bracket_count = 0
    array_end = -1
    
    for i, char in enumerate(entities_section[array_start:], array_start):
        if char == '[':
            bracket_count += 1
        elif char == ']':
            bracket_count -= 1
            if bracket_count == 0:
                array_end = i + 1
                break
    
    if array_end > 0:
        # Extract just the array part and try to parse
        array_part = entities_section[array_start:array_end]
        try:
            entities_list = json.loads(array_part)
            return {"entities": entities_list}
        except json.JSONDecodeError:
            pass
    
    return None


def load_data(path,column_name):
    fine_tuned_data=pd.read_csv(path)
    if fine_tuned_data[column_name].dtype == 'object':
        fine_tuned_data[column_name] = fine_tuned_data[column_name].apply(extract_curly_content)
    return fine_tuned_data

def load_config(path: str) -> dict:
    with open(path, 'r') as file:
        return yaml.safe_load(file)
#################################################################

