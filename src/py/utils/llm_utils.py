from openai import OpenAI, DefaultHttpxClient, OpenAIError
from typing import Optional

from dotenv import load_dotenv
import os, subprocess, platform
import random
import warnings
import sys
import warnings
import torch
import time
import re
import glob
import pandas as pd
import numpy as np
import requests
import json
import aiohttp
import asyncio
from aiolimiter import AsyncLimiter
import nest_asyncio
import concurrent.futures

load_dotenv()
api_key = os.getenv("API_KEY")
api_base = os.getenv("API_BASE")

async def query_llm_with_retry(
    api_base: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    model: str = "gpt-4o",
    timeout: float = 90.0,
    max_retries: int = 50,
    temperature: float = 0.001,
    max_tokens: int = 8192,
) -> str:
    retries = 0
    while retries < max_retries:
        try:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: openai_invoke_llm(
                    api_base=api_base,
                    api_key=api_key,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model=model,
                    timeout=timeout,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
            )
            return response
        except Exception as e:
            error_msg = str(e).lower()
            
            # Define retryable errors
            is_retryable = any([
                '429' in error_msg,
                '500' in error_msg,  # Internal Server Error
                '502' in error_msg,  # Bad Gateway
                '503' in error_msg,  # Service Unavailable
                '504' in error_msg,  # Gateway Timeout 
                'rate limit' in error_msg,
                'throttling' in error_msg,
                'ratelimiterror' in error_msg,
                'timeout' in error_msg,  # Generic timeouts
                'connection' in error_msg,  # Connection errors
            ])
            
            if is_retryable:
                retries += 1
                if retries >= max_retries:
                    print(f"Max retries ({max_retries}) exceeded. Error: {e}")
                    return ''
                
                # Exponential backoff
                wait_time = min((2 ** retries) + random.uniform(0, 1), 60)  # Cap at 60s
                print(f"Retryable error encountered. Retry {retries}/{max_retries} after {wait_time:.2f}s. Error: {e}")
                await asyncio.sleep(wait_time)
            else:
                # Non-retryable errors (4xx client errors except 429)
                print(f"Non-retryable API error: {e}")
                return ''
    
    print(f"Max retries exceeded after {max_retries} attempts")
    return ''

def openai_invoke_llm(
    api_base: str = api_base,
    api_key: str = api_key,
    system_prompt: str = "",
    user_prompt: str = "",
    model: str = "gpt-4o",
    timeout: Optional[float] = 90.0,
    temperature: float = 0.001,
    max_tokens: int = 4000,
) -> str:
    """
    Interact with the OpenAI API to generate a response for a given prompt.

    Args:
        api_base (str): The base URL for the OpenAI API.
        api_key (str): The API access key.
        system_prompt (str): Assistant system prompt.
        user_prompt (str): End-user input.
        model (str): LLM model identifier.
        timeout (float, optional): Number of seconds to wait for response.

    Returns:
        str: The response content from the API.

    Raises:
        ValueError: If required arguments are missing or invalid.
        openai.OpenAIError: For API errors.
    """
    if not api_base or not api_base.startswith("http"):
        raise ValueError("A valid api_base URL must be provided.")
    if not api_key:
        raise ValueError("API key must be provided.")
    if not user_prompt:
        raise ValueError("User prompt must not be empty.")

    client = OpenAI(
        base_url=api_base,
        api_key=api_key,
        timeout=timeout,
    )

    messages = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            stream=False,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort="low"
        )
        return response.choices[0].message.content.strip()
    except OpenAIError as e:
        # Log or re-raise; for now, just raise a detailed error
        raise RuntimeError(f"Failed to generate response: {str(e)}") from e