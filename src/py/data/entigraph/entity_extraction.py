import json
import os
from pathlib import Path
import time
from datetime import datetime, timedelta
from itertools import combinations
from typing import Dict, List, Tuple
from zoneinfo import ZoneInfo
import pandas as pd
from tqdm.asyncio import tqdm
import random
import requests
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
import aiohttp
import asyncio
from aiolimiter import AsyncLimiter
import nest_asyncio
import concurrent.futures
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from prompts.entigraph import *
from utils.llm_utils import openai_invoke_llm, query_llm_with_retry
from utils.data_utils import load_config, parse_entigraph_json_with_fallbacks 

class EntiGraph:
    def __init__(self, api_base: str, api_key: str, model: str = "gpt-4o", 
                 max_retries: int = 50, temperature: float = 0.1, max_tokens: int = 4000,
                 rate_limit_per_second: int = 5, processing_timeout: float = 90.0, 
                 max_concurrent: int = 1):
        """
        Initialize the EntiGraph class with the API base URL, API key, and model.
        Args:
            api_base (str): The base URL for the OpenAI API.
            api_key (str): The API key for authentication.
            model (str): The model identifier to use.
            max_retries (int): Maximum number of retries for rate limit errors.
            temperature (float): Temperature for LLM calls.
            max_tokens (int): Maximum tokens for LLM responses.
            rate_limit_per_second (int): API requests per second limit.
            processing_timeout (float): Timeout for individual API calls.
            max_concurrent (int): Maximum concurrent requests (usually 1 for extraction).
        """
        self.api_base = api_base
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.processing_timeout = processing_timeout
        self.entity_extractor = EntityExtraction()
        self.limiter = AsyncLimiter(rate_limit_per_second, 1)

    async def extract_entities_from_document(self, document_content: str) -> List[Tuple[str, str]]:
        """
        Extract entities from a document content.
        """
        system_prompt = self.entity_extractor.system_prompt()
        user_prompt = self.entity_extractor.user_prompt(document_content)
        try:
            async with self.limiter:
                response = await query_llm_with_retry(
                    api_base=self.api_base,
                    api_key=self.api_key,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model=self.model,
                    timeout=self.processing_timeout,
                    max_retries=self.max_retries,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens  
                )

                if not response:
                    return []
                
                # Use the utility function for JSON parsing
                parsed_response = parse_entigraph_json_with_fallbacks(response)
                
                if not parsed_response:
                    print(f"Could not parse JSON after all attempts")
                    return []
                    
                # Validate structure
                if not isinstance(parsed_response, dict):
                    print(f"Invalid response structure: {type(parsed_response)}")
                    return []
                    
                entities = parsed_response.get('entities', [])
                if not isinstance(entities, list):
                    print(f"Invalid entities structure: {type(entities)}")
                    return []
                
                # Convert to list of tuples
                entity_tuples = []
                for entity in entities:
                    if isinstance(entity, dict) and 'entity' in entity and 'entity_explanation' in entity:
                        entity_tuples.append((entity['entity'], entity['entity_explanation']))
                    else:
                        print(f"Invalid entity format: {entity}")
                        
                return entity_tuples
                
        except json.JSONDecodeError as e:
            print(f"JSON parsing error: {e}")
            print(f"Raw response: {response}")
            return []
        except Exception as e:
            print(f"Unexpected error: {e}")
            return []

    async def process_document(self, folder_name: str, doc_name: str, doc_content: str):
        """
        Process a single document asynchronously.
        Args:
            folder_name (str): The name of the folder containing the document.
            doc_name (str): The name of the document.
            doc_content (str): The content of the document.
        Returns:
            Tuple[str, str, List[Tuple[str, str]]]: Folder name, document name, and list of entity tuples.
        """
        try:
            entities = await self.extract_entities_from_document(doc_content)
            # Add a small delay between requests to be more conservative
            await asyncio.sleep(2)
            return folder_name, doc_name, entities
        except Exception as e:
            print(f"Error processing document {doc_name} in folder {folder_name}: {e}")
            return folder_name, doc_name, []

    async def process_json_dataset(self, json_data: Dict[str, Dict[str, str]]) -> Dict[str, Dict[str, List[Tuple[str, str]]]]:
        """
        Process JSON dataset with folder structure.
        Args:
            json_data (Dict[str, Dict[str, str]]): The JSON data with folder->document->content structure.
        Returns:
            Dict[str, Dict[str, List[Tuple[str, str]]]]: Processed data with folder->document->entities structure.
        """
        # Prepare all tasks
        tasks = []
        for folder_name, documents in json_data.items():
            for doc_name, doc_content in documents.items():
                tasks.append(self.process_document(folder_name, doc_name, doc_content))
        
        # Process all documents
        results = await tqdm.gather(*tasks, desc="Extracting entities from documents", total=len(tasks))
        
        # Organize results into the required structure
        output_data = {}
        for folder_name, doc_name, entities in results:
            if folder_name not in output_data:
                output_data[folder_name] = {}
            output_data[folder_name][doc_name] = entities
        
        return output_data

    def process_json_file(self, input_file_path: str, output_file_path: str = None):
        """
        Process a JSON file and save the results.
        Args:
            input_file_path (str): Path to the input JSON file.
            output_file_path (str): Path to save the output JSON file (optional).
        """
        # Load JSON data
        with open(input_file_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        
        # Process the data
        nest_asyncio.apply()  # Enable nested async
        output_data = asyncio.run(self.process_json_dataset(json_data))
        
        # Save the results
        if output_file_path:
            # Create output directory if it doesn't exist
            output_dir = os.path.dirname(output_file_path)
            if output_dir:  # Check if there's actually a directory part
                os.makedirs(output_dir, exist_ok=True)
            
            with open(output_file_path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            print(f"Results saved to {output_file_path}")
        
        return output_data

# Example usage
if __name__ == "__main__":
    current_dir = os.path.dirname(__file__)  
    relative_config_path = os.path.join(current_dir, '../../config/data_config.yaml')
    relative_config_path = os.path.abspath(relative_config_path)
    config = load_config(relative_config_path)
    print(config)
    
    # Get model from config
    model = config.get('parameters', {}).get('model', 'gpt-4o-mini')
    api_key = os.getenv("API_KEY")
    api_base = os.getenv("API_BASE")

    extractor = EntiGraph(
        api_base=api_base,
        api_key=api_key,
        model=model,
        max_retries=50,
        temperature=config['parameters']['temperature']
    )
    
    # Process a JSON file
    input_file = os.path.join(config['paths']['input'],"json",config['paths']['dataset_name'],f"{config['paths']['dataset_name']}.json" )
    output_file = os.path.join(config['paths']['output'], config['paths']['dataset_name'],config['paths']['dataset_name'],"entigraph.json" )
    result = extractor.process_json_file(input_file, output_file)