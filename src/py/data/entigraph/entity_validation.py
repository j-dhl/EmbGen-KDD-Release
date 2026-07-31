import json
import os
from pathlib import Path
import asyncio
import aiohttp
from typing import Dict, List, Tuple, Set
from collections import defaultdict
import pandas as pd
from tqdm.asyncio import tqdm as async_tqdm
from tqdm import tqdm
import nest_asyncio
from aiolimiter import AsyncLimiter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
from datetime import datetime
import time
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.llm_utils import openai_invoke_llm, query_llm_with_retry
from utils.data_utils import load_config
from prompts.entigraph import *

class EntityValidator:
    def __init__(self, api_base: str, api_key: str, model: str = "gpt-4o",
                 max_concurrent: int = 10, max_retries: int = 50, temperature: float = 0.3,
                 rate_limit_per_second: int = 5, processing_timeout: float = 90.0,
                 similarity_threshold: float = 0.85):
        """Initialize the EntityValidator with LLM endpoint details and efficiency parameters."""
        self.api_base = api_base
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self.temperature = temperature
        self.processing_timeout = processing_timeout
        self.similarity_threshold = similarity_threshold
        self.entity_consolidator = EntityConsolidation()
        self.entity_resolver = EntityContradiction()
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.limiter = AsyncLimiter(rate_limit_per_second, 1)
        # Progress tracking
        self.stats = {
            'total_llm_calls': 0,
            'successful_calls': 0,
            'failed_calls': 0,
            'start_time': None,
            'processing_times': []
        }

    async def call_llm_with_stats(self, user_prompt: str, system_prompt: str, context: str = "") -> str:
        """Call LLM with statistics tracking and validation."""
        # Validate inputs
        if not user_prompt or not user_prompt.strip():
            print(f"❌ Empty user prompt detected. Context: {context}")
            return ''
        
        if not system_prompt or not system_prompt.strip():
            print(f"❌ Empty system prompt detected. Context: {context}")
            return ''
        
        start_time = time.time()
        
        async with self.semaphore:
            async with self.limiter:
                self.stats['total_llm_calls'] += 1
                
                try:
                    response = await query_llm_with_retry(
                        api_base=self.api_base,
                        api_key=self.api_key,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        model=self.model,
                        timeout=self.processing_timeout,
                        max_retries=self.max_retries,
                        temperature=self.temperature
                    )
                    
                    if response and response.strip():
                        self.stats['successful_calls'] += 1
                    else:
                        self.stats['failed_calls'] += 1
                        print(f"❌ Empty response from LLM. Context: {context}")
                    
                    processing_time = time.time() - start_time
                    self.stats['processing_times'].append(processing_time)
                    return response
                    
                except Exception as e:
                    self.stats['failed_calls'] += 1
                    print(f"❌ LLM query failed. Context: {context}, Error: {e}")
                    return ''

    def preprocess_entities(self, entities_data: Dict[str, Dict[str, List[Tuple[str, str]]]]) -> Dict[str, List[Dict]]:
        """Preprocess entities with progress tracking."""
        print("🔄 Preprocessing entities...")
        entity_occurrences = defaultdict(list)
        
        # Count total entities for progress tracking
        total_entities = 0
        for folder, documents in entities_data.items():
            for doc_name, entities in documents.items():
                total_entities += len(entities)
        
        # Process with progress bar
        with tqdm(total=total_entities, desc="📊 Processing entities", unit="entity") as pbar:
            for folder, documents in entities_data.items():
                for doc_name, entities in documents.items():
                    for entity, explanation in entities:
                        normalized_entity = entity.lower().strip()
                        entity_occurrences[normalized_entity].append({
                            'original_entity': entity,
                            'explanation': explanation,
                            'source': f"{folder}/{doc_name}"
                        })
                        pbar.update(1)
        
        return dict(entity_occurrences)

    def find_similar_entities(self, entity_occurrences: Dict[str, List[Dict]],
                            similarity_threshold: float = None) -> List[Set[str]]:
        """Find groups of similar entities with progress tracking."""
        if similarity_threshold is None:
            similarity_threshold = self.similarity_threshold
        entities = list(entity_occurrences.keys())
        if len(entities) < 2:
            return []
        
        print(f"🔍 Finding similar entities among {len(entities)} entities...")
        
        # Create TF-IDF vectors with progress
        print("📈 Creating TF-IDF vectors...")
        vectorizer = TfidfVectorizer(ngram_range=(1, 3), analyzer='char_wb')
        tfidf_matrix = vectorizer.fit_transform(entities)
        
        # Calculate cosine similarity with progress
        print("📊 Calculating similarity matrix...")
        similarity_matrix = cosine_similarity(tfidf_matrix)
        
        # Find similar entity groups using Union-Find with progress
        print("🔗 Grouping similar entities...")
        parent = {entity: entity for entity in entities}
        
        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]
        
        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py
        
        # Union similar entities with progress tracking
        total_comparisons = len(entities) * (len(entities) - 1) // 2
        with tqdm(total=total_comparisons, desc="🔗 Finding similarities", unit="comparison") as pbar:
            for i in range(len(entities)):
                for j in range(i + 1, len(entities)):
                    if similarity_matrix[i][j] >= similarity_threshold:
                        union(entities[i], entities[j])
                    pbar.update(1)
        
        # Group entities by their root parent
        groups = defaultdict(set)
        for entity in entities:
            root = find(entity)
            groups[root].add(entity)
        
        similar_groups = [group for group in groups.values() if len(group) > 1]
        print(f"✅ Found {len(similar_groups)} groups of similar entities")
        return similar_groups

    async def consolidate_similar_entities(self, entity_group: Set[str],
                                         entity_occurrences: Dict[str, List[Dict]]) -> Tuple[str, str]:
        """Consolidate similar entities."""        
        # Collect all explanations from the group
        all_explanations = []
        entity_variations = []
        
        for entity in entity_group:
            if entity in entity_occurrences:
                for occ in entity_occurrences[entity]:
                    all_explanations.append(occ['explanation'])
                    entity_variations.append(occ['original_entity'])
        
        if not all_explanations:
            return list(entity_group)[0], "No explanation available"
        
        from collections import Counter
        entity_counter = Counter(entity_variations)
        main_entity = entity_counter.most_common(1)[0][0] if entity_variations else list(entity_group)[0]
        
        unique_explanations = list(set(all_explanations))
        if len(unique_explanations) == 1:
            return main_entity, unique_explanations[0]
        
        # Prepare explanations text with validation
        explanations_text = "\n\n".join([f"Explanation {i+1}: {exp}" for i, exp in enumerate(unique_explanations[:10]) if exp and exp.strip()])
        
        if not explanations_text.strip():
            print(f"⚠️ No valid explanations for entity group: {main_entity}")
            return main_entity, max(unique_explanations, key=len) if unique_explanations else "No explanation available"
        
        try:
            system_prompt = self.entity_consolidator.system_prompt()
            user_prompt = self.entity_consolidator.user_prompt(entity_variations, explanations_text)
            
            # Debug prompt generation
            if not user_prompt or not user_prompt.strip():
                print(f"⚠️ Empty user prompt generated for consolidation. Entity: {main_entity}")
                print(f"   Entity variations: {entity_variations[:5]}")
                print(f"   Explanations text length: {len(explanations_text)}")
                return main_entity, max(unique_explanations, key=len)
            
            response = await self.call_llm_with_stats(
                user_prompt, 
                system_prompt, 
                f"Consolidating {main_entity}"
            )
            
            if response and len(response.strip()) > 20:
                return main_entity, response.strip()
            else:
                longest_exp = max(unique_explanations, key=len)
                return main_entity, longest_exp
                
        except Exception as e:
            print(f"❌ Error consolidating entity group {main_entity}: {e}")
            longest_exp = max(unique_explanations, key=len) if unique_explanations else "No explanation available"
            return main_entity, longest_exp

    async def detect_and_resolve_contradictions(self, entity_name: str,
                                              explanations: List[str]) -> str:
        """Detect contradictions with better validation."""
        if not explanations:
            return "No explanation available"
        
        # Filter out empty explanations
        valid_explanations = [exp for exp in explanations if exp and exp.strip()]
        if not valid_explanations:
            return "No valid explanation available"
        
        unique_explanations = list(set(valid_explanations))
        if len(unique_explanations) == 1:
            return unique_explanations[0]
        
        # Prepare explanations text with validation
        explanations_text = "\n\n".join([f"Explanation {i+1}: {exp}" for i, exp in enumerate(unique_explanations[:10]) if exp and exp.strip()])
        
        if not explanations_text.strip():
            print(f"⚠️ No valid explanations text for entity: {entity_name}")
            return max(valid_explanations, key=len)
        
        if not entity_name or not entity_name.strip():
            print(f"⚠️ Empty entity name provided for contradiction resolution")
            return max(valid_explanations, key=len)
        
        try:
            system_prompt = self.entity_resolver.system_prompt()
            user_prompt = self.entity_resolver.user_prompt(entity_name.strip(), explanations_text)
            
            # Debug prompt generation
            if not user_prompt or not user_prompt.strip():
                print(f"⚠️ Empty user prompt generated for contradiction resolution. Entity: {entity_name}")
                print(f"   Explanations text length: {len(explanations_text)}")
                print(f"   System prompt length: {len(system_prompt) if system_prompt else 0}")
                return max(valid_explanations, key=len)
            
            response = await self.call_llm_with_stats(
                user_prompt, 
                system_prompt, 
                f"Resolving {entity_name}"
            )
            
            if response and len(response.strip()) > 20:
                return response.strip()
            else:
                return max(valid_explanations, key=len)
                
        except Exception as e:
            print(f"❌ Error resolving contradictions for {entity_name}: {e}")
            return max(valid_explanations, key=len)

    async def process_tasks_with_progress(self, tasks: List, description: str, unit: str = "task"):
        """Process async tasks with proper error handling and progress tracking."""
        if not tasks:
            return []
        
        print(f"🔄 Processing {len(tasks)} {unit}s...")
        
        results = []
        pbar = tqdm(total=len(tasks), desc=description, unit=unit)
        
        try:
            # Process tasks in smaller batches to show progress
            batch_size = max(1, len(tasks) // 20)  # 20 progress updates
            for i in range(0, len(tasks), batch_size):
                batch = tasks[i:i + batch_size]
                batch_results = await asyncio.gather(*batch, return_exceptions=True)
                results.extend(batch_results)
                pbar.update(len(batch))
        finally:
            pbar.close()
        
        return results

    async def process_non_grouped_entities_parallel(self, entity_occurrences: Dict,
                                                  processed_entities: Set[str]) -> Dict[str, str]:
        """Process non-grouped entities in parallel with progress tracking."""
        tasks = []
        entity_mapping = {}
        task_entity_mapping = []
        
        for entity, occurrences in entity_occurrences.items():
            if entity not in processed_entities:
                explanations = [occ['explanation'] for occ in occurrences if occ.get('explanation')]
                unique_explanations = list(set([exp for exp in explanations if exp and exp.strip()]))
                
                if not occurrences:
                    continue
                    
                original_entity = occurrences[0]['original_entity']
                
                if not original_entity or not original_entity.strip():
                    continue
                
                if len(unique_explanations) > 1:
                    task = self.detect_and_resolve_contradictions(original_entity, unique_explanations)
                    tasks.append(task)
                    task_entity_mapping.append(original_entity)
                elif len(unique_explanations) == 1:
                    entity_mapping[original_entity] = unique_explanations[0]
                else:
                    # No valid explanations
                    entity_mapping[original_entity] = "No explanation available"
        
        if tasks:
            results = await self.process_tasks_with_progress(
                tasks, "🔧 Resolving contradictions", "entity"
            )
            
            for entity_name, result in zip(task_entity_mapping, results):
                if isinstance(result, Exception):
                    print(f"❌ Error processing {entity_name}: {result}")
                    normalized = entity_name.lower().strip()
                    if normalized in entity_occurrences:
                        explanations = [occ['explanation'] for occ in entity_occurrences[normalized] if occ.get('explanation')]
                        valid_explanations = [exp for exp in explanations if exp and exp.strip()]
                        if valid_explanations:
                            entity_mapping[entity_name] = max(valid_explanations, key=len)
                        else:
                            entity_mapping[entity_name] = "No explanation available"
                else:
                    entity_mapping[entity_name] = result if result else "No explanation available"
        
        return entity_mapping

    async def process_similar_groups_parallel(self, similar_groups: List[Set[str]],
                                            entity_occurrences: Dict) -> Tuple[Dict[str, str], List[Dict]]:
        """Process similar entity groups in parallel with progress tracking."""
        if not similar_groups:
            return {}, []
        
        consolidation_tasks = [
            self.consolidate_similar_entities(group, entity_occurrences)
            for group in similar_groups
        ]
        
        results = await self.process_tasks_with_progress(
            consolidation_tasks, "🔗 Consolidating similar entities", "group"
        )
        
        consolidated_entities = {}
        similarity_analysis = []
        
        for group, result in zip(similar_groups, results):
            group_list = list(group)
            similarity_analysis.append({
                "entities": group_list,
                "samples": [entity_occurrences[e][0]['original_entity']
                           for e in group_list if e in entity_occurrences][:5]
            })
            
            if isinstance(result, Exception):
                print(f"❌ Error processing group {group_list[:3]}...: {result}")
                all_explanations = []
                for entity in group:
                    if entity in entity_occurrences:
                        all_explanations.extend([occ['explanation'] for occ in entity_occurrences[entity] if occ.get('explanation')])
                
                valid_explanations = [exp for exp in all_explanations if exp and exp.strip()]
                if valid_explanations:
                    main_entity = entity_occurrences[list(group)[0]][0]['original_entity']
                    consolidated_entities[main_entity] = max(valid_explanations, key=len)
            else:
                main_entity, consolidated_explanation = result
                consolidated_entities[main_entity] = consolidated_explanation
        
        return consolidated_entities, similarity_analysis

    def print_progress_summary(self):
        """Print a summary of processing progress and statistics."""
        if self.stats['start_time']:
            total_time = time.time() - self.stats['start_time']
            avg_processing_time = np.mean(self.stats['processing_times']) if self.stats['processing_times'] else 0
            
            print("\n" + "="*60)
            print("📊 PROCESSING SUMMARY")
            print("="*60)
            print(f"⏱️  Total Processing Time: {total_time:.2f} seconds")
            print(f"🔧 Total LLM Calls: {self.stats['total_llm_calls']}")
            print(f"✅ Successful Calls: {self.stats['successful_calls']}")
            print(f"❌ Failed Calls: {self.stats['failed_calls']}")
            if self.stats['total_llm_calls'] > 0:
                print(f"📈 Success Rate: {(self.stats['successful_calls']/self.stats['total_llm_calls']*100):.1f}%")
            print(f"⚡ Average Call Time: {avg_processing_time:.2f} seconds")
            if total_time > 0:
                print(f"🚀 Calls per Second: {self.stats['total_llm_calls']/total_time:.2f}")
            print("="*60)

    async def validate_and_clean_entities(self, entities_data: Dict, output_path: str = None,
                                        analysis_path: str = None):
        """Main validation and cleaning pipeline with comprehensive progress tracking."""
        self.stats['start_time'] = time.time()
        print("🚀 Starting Entity Validation and Cleaning Pipeline")
        print("="*60)
        
        # Step 1: Preprocessing
        entity_occurrences = self.preprocess_entities(entities_data)
        initial_count = len(entity_occurrences)
        print(f"✅ Found {initial_count} unique normalized entities")
        
        # Step 2: Find similarities
        similar_groups = self.find_similar_entities(entity_occurrences)
        
        # Step 3 & 4: Parallel processing with progress tracking
        processed_entities = set()
        for group in similar_groups:
            processed_entities.update(group)
        
        # Process in parallel with progress tracking
        print(f"\n🔄 Starting parallel processing...")
        consolidated_from_groups, similarity_analysis = await self.process_similar_groups_parallel(
            similar_groups, entity_occurrences
        )
        
        consolidated_from_singles = await self.process_non_grouped_entities_parallel(
            entity_occurrences, processed_entities
        )
        
        consolidated_entities = {**consolidated_from_groups, **consolidated_from_singles}
        
        # Prepare final output
        print("\n📝 Preparing final output...")
        final_entities = []
        with tqdm(total=len(consolidated_entities), desc="📋 Finalizing entities", unit="entity") as pbar:
            for entity, explanation in consolidated_entities.items():
                if entity and entity.strip() and explanation:
                    final_entities.append({
                        "entity": entity.strip(),
                        "entity_explanation": explanation
                    })
                pbar.update(1)
        
        final_entities.sort(key=lambda x: x['entity'].lower())
        
        # Save with progress tracking
        output_data = {"entities": final_entities}
        
        if output_path:
            print(f"💾 Saving cleaned entities to {output_path}...")
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        if analysis_path:
            print(f"📊 Saving analysis report to {analysis_path}...")
            os.makedirs(os.path.dirname(analysis_path), exist_ok=True)
            
            contradiction_count = sum(1 for entity, occurrences in entity_occurrences.items()
                                    if len(set(occ['explanation'] for occ in occurrences if occ.get('explanation'))) > 1)
            
            analysis_report = {
                "summary": {
                    "initial_unique_entities": initial_count,
                    "final_unique_entities": len(final_entities),
                    "reduction_percentage": round((1 - len(final_entities)/initial_count) * 100, 2) if initial_count > 0 else 0,
                    "similar_entity_groups": len(similar_groups),
                    "entities_with_contradictions": contradiction_count,
                    "processing_stats": self.stats
                },
                "timestamp": datetime.now().isoformat(),
                "similarity_groups": similarity_analysis
            }
            
            with open(analysis_path, 'w', encoding='utf-8') as f:
                json.dump(analysis_report, f, indent=2, ensure_ascii=False)
        
        # Print final summary
        self.print_progress_summary()
        print(f"🎉 Validation complete: {len(final_entities)} clean entities")
        return output_data

# Main execution
if __name__ == "__main__":
    current_dir = os.path.dirname(__file__)  
    relative_config_path = os.path.join(current_dir, '../../config/data_config.yaml')
    relative_config_path = os.path.abspath(relative_config_path)
    config = load_config(relative_config_path)
    
    # Get configuration values
    model = config.get('parameters', {}).get('model', 'gpt-4o-mini')
    api_key = os.getenv("API_KEY")
    api_base = os.getenv("API_BASE")
    
    input_file = os.path.join(config['paths']['output'], config['paths']['dataset_name'],"entigraph.json" )
    output_file = os.path.join(config['paths']['output'],config['paths']['dataset_name'], "entigraph_cleaned.json")
    analysis_file = os.path.join(config['paths']['intermediate'],config['paths']['dataset_name'], "entigraph_validation.json")
    
    with open(input_file, "r") as f:
        entities_data = json.load(f)
    
    # Initialize validator with controlled concurrency
    validator = EntityValidator(
        api_base=api_base,
        api_key=api_key,
        model=model,
        max_concurrent=5,  
        max_retries=50,
        temperature=config['parameters']['temperature']
    )
    
    # Run validation
    asyncio.run(
        validator.validate_and_clean_entities(
            entities_data,
            output_path=output_file,
            analysis_path=analysis_file
        )
    )
