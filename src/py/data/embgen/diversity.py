"""Diversity Q&A generation using cross-cluster proximity groups."""

import json
import asyncio
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
import sys
import random
import numpy as np
import time
from aiolimiter import AsyncLimiter

sys.path.append(str(Path(__file__).parent.parent.parent))

from utils.data_utils import load_config
from utils.llm_utils import query_llm_with_retry
from prompts.EmbGen import Proximity


@dataclass
class DiversityConfig:
    """Configuration for diversity Q&A generation."""
    clustering_folder_name: str
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_concurrent: int = 20
    rate_limit_per_second: int = 3
    processing_timeout: float = 90.0
    max_retries: int = 3
    retry_delay: float = 1.0
    n_proximity_groups: int = 2  # Number of proximity groups to sample (from different clusters)
    checkpoint_interval: int = 50


# class RateLimiter:
#     """Rate limiter to control API requests per second."""
    
#     def __init__(self, rate_per_second: int):
#         self.rate_per_second = rate_per_second
#         self.min_interval = 1.0 / rate_per_second
#         self.last_call_time = 0
#         self._lock = asyncio.Lock()
    
#     async def acquire(self):
#         async with self._lock:
#             current_time = time.time()
#             time_since_last = current_time - self.last_call_time
#             if time_since_last < self.min_interval:
#                 sleep_time = self.min_interval - time_since_last
#                 await asyncio.sleep(sleep_time)
#             self.last_call_time = time.time()


class DiversityQAGenerator:
    """Generate Q&A pairs using diversity sampling (cross-cluster proximity groups)."""
    
    def __init__(self, config: DiversityConfig, clustering_base_dir: str, target_qa_count: int, embgen_root: str = None):
        self.config = config
        self.clustering_base_dir = Path(clustering_base_dir)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.target_qa_count = target_qa_count
        self.rate_limiter = AsyncLimiter(
            max_rate=self.config.rate_limit_per_second, 
            time_period=1.0
        )
        
        # Find clustering directory
        clustering_path = self.clustering_base_dir / self.config.clustering_folder_name
        if not clustering_path.exists():
            cluster_base = self.clustering_base_dir / "cluster"
            if cluster_base.exists():
                cluster_dirs = list(cluster_base.glob(f"*{self.config.clustering_folder_name}*"))
                if cluster_dirs:
                    clustering_path = cluster_dirs[0]
        
        if not clustering_path.exists():
            raise ValueError(f"Clustering folder not found: {clustering_path}")
        
        self.clustering_dir = clustering_path
        self.groups_dir = self.clustering_dir / "proximity_groups"
        
        if not self.groups_dir.exists():
            raise ValueError(f"Proximity groups not found in: {self.groups_dir}")
        
        # Create diversity output directory
        if embgen_root:
            self.output_dir = Path(embgen_root) / "diversity"
        else:
            embgen_base_dir = self.clustering_base_dir / "EmbGen"
            embgen_base_dir.mkdir(exist_ok=True)
            embgen_root_dir = embgen_base_dir / f"EmbGen_{self.timestamp}"
            embgen_root_dir.mkdir(exist_ok=True)
            self.output_dir = embgen_root_dir / "diversity"
        
        self.output_dir.mkdir(exist_ok=True)
        self.qa_dir = self.output_dir / "qa_generated"
        self.qa_dir.mkdir(exist_ok=True)
        
        # Checkpoint path
        self.checkpoint_path = str(self.output_dir / "diversity_checkpoint.json")
        
        print(f"✅ Initialized Diversity Q&A Generator")
        print(f"   📂 Reading from: {self.clustering_dir.name}")
        print(f"   💾 Output directory: {self.output_dir}")
        print(f"   🎯 Target Q&A pairs: {self.target_qa_count}")
        print(f"   🌍 Proximity groups per sample: {self.config.n_proximity_groups} (cross-cluster)")
        print(f"   🤖 Model: {self.config.model}")

    def load_checkpoint(self) -> Tuple[Dict[str, Any], bool]:
        """Load checkpoint if exists."""
        if not os.path.exists(self.checkpoint_path):
            return {}, False
        
        try:
            with open(self.checkpoint_path, 'r', encoding='utf-8') as f:
                checkpoint_data = json.load(f)
            
            data = checkpoint_data['data']
            print(f"🔄 Resuming from checkpoint: {checkpoint_data['timestamp']}")
            return data, True
        
        except Exception as e:
            print(f"⚠️ Error loading checkpoint: {e}")
            return {}, False

    def save_checkpoint(self, data: Dict[str, Any]):
        """Save checkpoint."""
        checkpoint_data = {
            "timestamp": datetime.now().isoformat(),
            "generation_type": "diversity",
            "data": data,
            "configuration": self.config.__dict__
        }
        
        with open(self.checkpoint_path, 'w', encoding='utf-8') as f:
            json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Diversity checkpoint saved")

    def load_proximity_groups_by_cluster(self) -> Dict[str, List[Dict]]:
        """Load proximity groups organized by cluster."""
        consolidated_file = self.groups_dir / "all_proximity_groups.json"
        if not consolidated_file.exists():
            raise FileNotFoundError(f"Consolidated groups file not found: {consolidated_file}")
        
        with open(consolidated_file, 'r', encoding='utf-8') as f:
            consolidated_data = json.load(f)
        
        all_groups = consolidated_data['groups']
        
        # Organize by cluster
        groups_by_cluster = {}
        for group in all_groups:
            cluster_id = group['group_id'].split('_')[1] if '_' in group['group_id'] else 'unknown'
            if cluster_id not in groups_by_cluster:
                groups_by_cluster[cluster_id] = []
            groups_by_cluster[cluster_id].append(group)
        
        print(f"✅ Loaded proximity groups from {len(groups_by_cluster)} clusters")
        for cluster_id, groups in groups_by_cluster.items():
            print(f"   Cluster {cluster_id}: {len(groups)} proximity groups")
        
        return groups_by_cluster

    def create_stratified_group_sampler(self, groups_by_cluster: Dict[str, List[Dict]]) -> Tuple[List[str], List[float]]:
        """Create stratified sampler based on number of proximity groups per cluster."""
        cluster_ids = list(groups_by_cluster.keys())
        total_groups = sum(len(groups) for groups in groups_by_cluster.values())
        
        # Calculate cluster weights based on group count
        cluster_weights = []
        for cluster_id in cluster_ids:
            weight = len(groups_by_cluster[cluster_id]) / total_groups
            cluster_weights.append(weight)
        
        print(f"🌍 Stratified diversity sampling setup (proximity groups):")
        print(f"   Available clusters: {len(cluster_ids)}")
        for i, cluster_id in enumerate(cluster_ids):
            group_count = len(groups_by_cluster[cluster_id])
            print(f"   Cluster {cluster_id}: {group_count} proximity groups ({cluster_weights[i]:.2%} weight)")
        
        return cluster_ids, cluster_weights

    def calculate_diversity_target_from_proximity(self, proximity_results_dir: Path, proximity_ratio: float, diversity_ratio: float) -> int:
        """Calculate diversity target from proximity results."""
        print(f"📊 Calculating diversity target from proximity results...")
        print(f"   Using ratios - Proximity: {proximity_ratio}, Diversity: {diversity_ratio}")
        
        consolidated_file = proximity_results_dir / "consolidated_qa_dataset.json"
        if not consolidated_file.exists():
            raise FileNotFoundError(f"Proximity consolidated results not found: {consolidated_file}")
        
        with open(consolidated_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        actual_proximity_qa = data['metadata']['total_qa_pairs']
        diversity_target = int(actual_proximity_qa * (diversity_ratio / proximity_ratio))
        
        print(f"   Diversity target: {diversity_target} Q&A pairs (from {actual_proximity_qa} proximity Q&A)")
        
        return diversity_target

    def sample_cross_cluster_proximity_groups(
        self, 
        groups_by_cluster: Dict[str, List[Dict]],
        cluster_ids: List[str], 
        cluster_weights: List[float],
        diversity_group_id: str
    ) -> List[Dict]:
        """Sample proximity groups from DIFFERENT clusters for diversity."""
        sampled_groups = []
        
        if len(cluster_ids) >= self.config.n_proximity_groups:
            # Sample different clusters without replacement
            selected_clusters = np.random.choice(
                cluster_ids,
                size=self.config.n_proximity_groups,
                replace=False,
                p=cluster_weights
            )
            
            # Convert numpy strings to Python strings
            selected_clusters = [str(cid) for cid in selected_clusters]
            
            # Sample one proximity group from each selected cluster
            for cluster_id in selected_clusters:
                cluster_groups = groups_by_cluster[cluster_id]
                if cluster_groups:
                    selected_group = random.choice(cluster_groups)
                    sampled_groups.append({
                        'group_id': selected_group['group_id'],
                        'cluster_id': str(cluster_id),  # Ensure string
                        'entities': selected_group['entities']
                    })
        else:
            # Not enough clusters - sample with replacement
            for _ in range(self.config.n_proximity_groups):
                cluster_id = str(np.random.choice(cluster_ids, p=cluster_weights))  # Convert to string
                cluster_groups = groups_by_cluster[cluster_id]
                if cluster_groups:
                    selected_group = random.choice(cluster_groups)
                    sampled_groups.append({
                        'group_id': selected_group['group_id'],
                        'cluster_id': str(cluster_id),  # Ensure string
                        'entities': selected_group['entities']
                    })
        
        return sampled_groups

    def _parse_llm_response(self, response: str) -> Tuple[List[Dict], str]:
        """Parse LLM response to extract Q&A pairs."""
        if not response or not response.strip():
            return [], "Empty response"
        
        response = response.strip()
        
        # Strategy 1: Direct JSON parse
        try:
            qa_pairs = json.loads(response)
            if self._validate_qa_format(qa_pairs):
                return qa_pairs, ""
        except json.JSONDecodeError:
            pass
        
        # Strategy 2: Extract from code blocks
        import re
        json_match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', response, re.DOTALL | re.IGNORECASE)
        if json_match:
            try:
                qa_pairs = json.loads(json_match.group(1))
                if self._validate_qa_format(qa_pairs):
                    return qa_pairs, ""
            except json.JSONDecodeError:
                pass
        
        # Strategy 3: Find JSON array
        json_match = re.search(r'(\[.*?\])', response, re.DOTALL)
        if json_match:
            try:
                qa_pairs = json.loads(json_match.group(1))
                if self._validate_qa_format(qa_pairs):
                    return qa_pairs, ""
            except json.JSONDecodeError:
                pass
        
        return [], "Could not parse JSON from response"
    
    def _validate_qa_format(self, qa_pairs: Any) -> bool:
        """Validate Q&A pairs match expected format."""
        if not isinstance(qa_pairs, list) or not qa_pairs:
            return False
        
        # Check for new format (lowercase keys)
        required_fields = {'question', 'answer'}
        
        for qa in qa_pairs:
            if not isinstance(qa, dict):
                return False
            # Must have at least question and answer
            if not required_fields.issubset(qa.keys()):
                return False
        
        return True
        
    def _normalize_qa_pairs(self, qa_pairs: List[Dict]) -> List[Dict]:
        """Normalize Q&A pairs to ensure consistent field names and structure."""
        normalized = []
        
        for qa in qa_pairs:
            # Create normalized entry with all expected fields
            normalized_qa = {
                'question': qa.get('question', ''),
                'answer': qa.get('answer', ''),
                'primary_entity': qa.get('primary_entity'),
                'supporting_entities': qa.get('supporting_entities', []),
                'question_type': qa.get('question_type', 'unknown'),
                'rationale': qa.get('rationale', '')
            }
            
            # For multi-group (variety/diversity), add additional fields
            if 'primary_entities' in qa:
                normalized_qa['primary_entities'] = qa.get('primary_entities', [])
            if 'source_groups' in qa:
                normalized_qa['source_groups'] = qa.get('source_groups', [])
            if 'cross_group' in qa:
                normalized_qa['cross_group'] = qa.get('cross_group', False)
            
            normalized.append(normalized_qa)
        
        return normalized
        
    async def generate_qa_for_diversity_proximity_groups(self, proximity_groups: List[Dict], 
                                                        diversity_group_id: str, 
                                                        semaphore: asyncio.Semaphore) -> Dict[str, Any]:
        """Generate Q&A for multiple proximity groups from different clusters (diversity)."""
        async with semaphore:
            await self.rate_limiter.acquire()
            
            for attempt in range(self.config.max_retries + 1):
                try:
                    if attempt > 0:
                        delay = self.config.retry_delay * (2 ** (attempt - 1))
                        await asyncio.sleep(delay)
                    
                    # Use multi-group prompts
                    system_prompt = Proximity.get_multi_group_system_prompt()
                    user_prompt = Proximity.get_multi_group_user_prompt(proximity_groups)
                    
                    # Call LLM
                    response = await query_llm_with_retry(
                        api_base=os.getenv("API_BASE"),
                        api_key=os.getenv("API_KEY"),
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        model=self.config.model,
                        timeout=self.config.processing_timeout,
                        temperature=self.config.temperature
                    )
                    
                    if response and response.strip():
                        qa_pairs, parse_error = self._parse_llm_response(response)
                        if qa_pairs:
                            # Normalize Q&A pairs to consistent format
                            normalized_qa_pairs = self._normalize_qa_pairs(qa_pairs)
                            
                            all_entities = []
                            source_group_ids = []
                            source_cluster_ids = []
                            for group in proximity_groups:
                                all_entities.extend(group['entities'])
                                source_group_ids.append(group['group_id'])
                                source_cluster_ids.append(group['cluster_id'])
                            
                            return {
                                'group_id': diversity_group_id,
                                'proximity_groups': source_group_ids,
                                'source_clusters': source_cluster_ids,
                                'entities': all_entities,
                                'qa_pairs': normalized_qa_pairs,
                                'status': 'success',
                                'prompt_type': 'multi_group_diversity',
                                'qa_count': len(normalized_qa_pairs),
                                'entity_count': len(all_entities),
                                'proximity_group_count': len(proximity_groups),
                                'clusters_represented': len(set(source_cluster_ids)),
                                'generation_type': 'diversity',
                                'processing_time': datetime.now().isoformat(),
                                'retry_count': attempt + 1
                            }
                        else:
                            if attempt == self.config.max_retries:
                                return self._create_error_result(diversity_group_id, proximity_groups, 
                                                                f'Parse error: {parse_error}', attempt + 1)
                            continue
                    else:
                        if attempt == self.config.max_retries:
                            return self._create_error_result(diversity_group_id, proximity_groups, 
                                                            'Empty response from LLM', attempt + 1)
                        continue
                        
                except Exception as e:
                    if attempt == self.config.max_retries:
                        return self._create_error_result(diversity_group_id, proximity_groups, str(e), attempt + 1)
                    continue
            
            return self._create_error_result(diversity_group_id, proximity_groups, 
                                            'Max retries exceeded', self.config.max_retries + 1)

    def _create_error_result(self, diversity_group_id: str, proximity_groups: List[Dict], 
                            error: str, retry_count: int) -> Dict[str, Any]:
        """Create error result for diversity generation."""
        all_entities = []
        source_group_ids = []
        source_cluster_ids = []
        for group in proximity_groups:
            all_entities.extend(group['entities'])
            source_group_ids.append(group['group_id'])
            source_cluster_ids.append(group['cluster_id'])
        
        return {
            'group_id': diversity_group_id,
            'proximity_groups': source_group_ids,
            'source_clusters': source_cluster_ids,
            'entities': all_entities,
            'qa_pairs': [],
            'status': 'failed',
            'error': error,
            'prompt_type': 'multi_group_diversity',
            'qa_count': 0,
            'entity_count': len(all_entities),
            'proximity_group_count': len(proximity_groups),
            'clusters_represented': len(set(source_cluster_ids)),
            'generation_type': 'diversity',
            'retry_count': retry_count
        }

    async def process_diversity_groups_with_target(
        self, 
        groups_by_cluster: Dict[str, List[Dict]],
        cluster_ids: List[str], 
        cluster_weights: List[float],
        target_qa_count: int
    ) -> Dict[str, Any]:
        """Generate diversity Q&A until target reached with predictive buffering."""
        
        # Initialize state
        total_qa_pairs = 0
        pending_qa_estimate = 0
        avg_qa_per_group = 4.0
        all_results = []
        group_counter = 0
        
        # Resume from checkpoint
        checkpoint_data, has_checkpoint = self.load_checkpoint()
        if has_checkpoint:
            all_results = checkpoint_data.get('results', [])
            total_qa_pairs = sum(r['qa_count'] for r in all_results if r['status'] == 'success')
            group_counter = checkpoint_data.get('group_counter', 0)
            
            successful = [r for r in all_results if r['status'] == 'success']
            if successful:
                avg_qa_per_group = sum(r['qa_count'] for r in successful) / len(successful)
            print(f"🔄 Resumed: {len(all_results)} groups, {total_qa_pairs} Q&A, avg {avg_qa_per_group:.1f}/group")
        
        semaphore = asyncio.Semaphore(self.config.max_concurrent)
        active_tasks = []
        max_parallel_tasks = self.config.max_concurrent * 2
        checkpoint_counter = len(all_results)
        
        print(f"🎯 Target: {target_qa_count} | Max parallel: {max_parallel_tasks}")
        
        # Main loop
        while total_qa_pairs < target_qa_count:
            # Create tasks (predictive)
            while len(active_tasks) < max_parallel_tasks and total_qa_pairs < target_qa_count:
                # Predictive check
                if total_qa_pairs + pending_qa_estimate + avg_qa_per_group >= target_qa_count:
                    break
                
                # Sample cross-cluster proximity groups
                group_id = f"diversity_group_{group_counter}"
                proximity_groups = self.sample_cross_cluster_proximity_groups(
                    groups_by_cluster, cluster_ids, cluster_weights, group_id
                )
                
                # Create task
                task = asyncio.create_task(
                    self.generate_qa_for_diversity_proximity_groups(proximity_groups, group_id, semaphore)
                )
                active_tasks.append(task)
                group_counter += 1
                pending_qa_estimate += avg_qa_per_group
            
            if not active_tasks:
                break
            
            # Process completions
            done, pending = await asyncio.wait(active_tasks, return_when=asyncio.FIRST_COMPLETED)
            
            for task in done:
                r = await task
                all_results.append(r)
                checkpoint_counter += 1
                
                if r['status'] == 'success':
                    total_qa_pairs += r['qa_count']
                    pending_qa_estimate = max(0, pending_qa_estimate - avg_qa_per_group)
                    avg_qa_per_group = avg_qa_per_group * 0.9 + r['qa_count'] * 0.1
                    
                    print(f"   ✅ {r['group_id']}: {r['qa_count']} Q&A "
                          f"(total: {total_qa_pairs}/{target_qa_count}) "
                          f"(clusters: {r['source_clusters']})")
                    
                    if total_qa_pairs >= target_qa_count:
                        print(f"🎯 Diversity target REACHED: {total_qa_pairs}/{target_qa_count}")
                        for pending_task in pending:
                            pending_task.cancel()
                        active_tasks = []
                        break
                else:
                    pending_qa_estimate = max(0, pending_qa_estimate - avg_qa_per_group)
                    print(f"   ❌ {r['group_id']}: {r['error']}")
            
            # Checkpoint
            if checkpoint_counter % self.config.checkpoint_interval == 0:
                self.save_checkpoint({'target_qa_count': target_qa_count, 'total_qa_pairs': total_qa_pairs,
                                    'group_counter': group_counter, 'avg_qa_per_group': avg_qa_per_group,
                                    'results': all_results})
            
            active_tasks = list(pending)
        
        # Finalize remaining
        if active_tasks:
            for r in await asyncio.gather(*active_tasks, return_exceptions=True):
                if isinstance(r, dict):
                    all_results.append(r)
                    if r['status'] == 'success':
                        total_qa_pairs += r['qa_count']
        
        # Summary
        overshoot = total_qa_pairs - target_qa_count
        print(f"\n🎉 Diversity: {total_qa_pairs}/{target_qa_count} Q&A pairs "
              f"({overshoot:+d} {overshoot/target_qa_count*100:+.1f}%)" if target_qa_count > 0 else "")
        
        # Calculate cluster diversity stats
        cluster_diversity_stats = {}
        for r in [r for r in all_results if r['status'] == 'success']:
            key = f"{len(r['source_clusters'])}_clusters"
            cluster_diversity_stats[key] = cluster_diversity_stats.get(key, 0) + 1
        
        # Save results
        successful = [r for r in all_results if r['status'] == 'success']
        with open(self.qa_dir / "diversity_qa_results.json", 'w') as f:
            json.dump({
                'metadata': {'generation_type': 'diversity', 'created_at': datetime.now().isoformat(),
                            'total_groups': len(all_results), 'successful_groups': len(successful),
                            'total_qa_pairs': total_qa_pairs, 'target_qa_count': target_qa_count,
                            'sampling_method': 'stratified_cross_cluster_2_proximity_groups_per_sample',
                            'cluster_diversity_stats': cluster_diversity_stats},
                'qa_results': all_results
            }, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Saved diversity: {total_qa_pairs} Q&A pairs | Stats: {cluster_diversity_stats}")
        
        return {
            'metadata': {'generation_type': 'diversity', 'created_at': datetime.now().isoformat(),
                        'target_qa_count': target_qa_count, 'actual_qa_count': total_qa_pairs,
                        'output_directory': str(self.output_dir), 'cluster_diversity_stats': cluster_diversity_stats,
                        'config': self.config.__dict__},
            'results': {'total_groups': len(all_results), 'successful_groups': len(successful),
                       'total_qa_pairs': total_qa_pairs, 'success_rate': len(successful) / len(all_results) if all_results else 0},
            'all_results': all_results
        }
    
    async def _create_diversity_results(self, all_results: List[Dict], total_qa_pairs: int, target_qa_count: int) -> Dict[str, Any]:
        """Create final diversity results."""
        successful_results = [r for r in all_results if r['status'] == 'success']
        
        # Calculate cluster diversity statistics
        cluster_diversity_stats = {}
        for result in successful_results:
            clusters = result['source_clusters']
            diversity_key = f"{len(clusters)}_clusters"
            if diversity_key not in cluster_diversity_stats:
                cluster_diversity_stats[diversity_key] = 0
            cluster_diversity_stats[diversity_key] += 1
        
        # Save consolidated diversity results
        diversity_file = self.qa_dir / "diversity_qa_results.json"
        diversity_data = {
            'metadata': {
                'generation_type': 'diversity',
                'created_at': datetime.now().isoformat(),
                'total_groups': len(all_results),
                'successful_groups': len(successful_results),
                'total_qa_pairs': total_qa_pairs,
                'target_qa_count': target_qa_count,
                'sampling_method': f'stratified_cross_cluster_{self.config.n_proximity_groups}_proximity_groups_per_sample',
                'cluster_diversity_stats': cluster_diversity_stats
            },
            'all_results': all_results
        }
        
        with open(diversity_file, 'w', encoding='utf-8') as f:
            json.dump(diversity_data, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Saved diversity results: {total_qa_pairs} Q&A pairs from {len(successful_results)} successful groups")
        print(f"   Cluster diversity: {cluster_diversity_stats}")
        
        return {
            'metadata': {
                'generation_type': 'diversity',
                'created_at': datetime.now().isoformat(),
                'target_qa_count': target_qa_count,
                'actual_qa_count': total_qa_pairs,
                'output_directory': str(self.output_dir),
                'cluster_diversity_stats': cluster_diversity_stats,
                'config': self.config.__dict__
            },
            'results': {
                'total_groups': len(all_results),
                'successful_groups': len(successful_results),
                'total_qa_pairs': total_qa_pairs,
                'success_rate': len(successful_results) / len(all_results) if all_results else 0
            },
            'all_results': all_results
        }

    async def generate_diversity_qa_with_ratios(self, proximity_ratio: float, diversity_ratio: float) -> Dict[str, Any]:
        """Main diversity generation using cross-cluster proximity groups."""
        print(f"🌍 Starting cross-cluster diversity Q&A generation with proximity groups")
        
        groups_by_cluster = self.load_proximity_groups_by_cluster()
        
        proximity_qa_dir = Path(self.output_dir).parent / "proximity" / "qa_generated"
        try:
            target_qa_count = self.calculate_diversity_target_from_proximity(proximity_qa_dir, proximity_ratio, diversity_ratio)
        except FileNotFoundError as e:
            print(f"⚠️ Proximity results not found: {e}")
            print(f"🧪 Switching to TEST MODE with fixed target")
            target_qa_count = self.target_qa_count
            print(f"   Using test target: {target_qa_count} Q&A pairs")
        
        # Create stratified sampler
        cluster_ids, cluster_weights = self.create_stratified_group_sampler(groups_by_cluster)
        
        # Process with cross-cluster proximity groups
        results = await self.process_diversity_groups_with_target(
            groups_by_cluster, cluster_ids, cluster_weights, target_qa_count
        )
        
        # Save final results
        final_file = self.qa_dir / "diversity_qa_complete.json"
        with open(final_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Clear checkpoint
        if os.path.exists(self.checkpoint_path):
            os.remove(self.checkpoint_path)
            print("🗑️ Diversity checkpoint cleared")
        
        return results


def generate_diversity_qa_with_ratios(clustering_base_dir: str, clustering_folder_name: str, target_qa_count: int,
                                     model: str = "gpt-4o-mini", temperature: float = 0.001,
                                     n_entities: int = 2, embgen_root: str = None, proximity_ratio: float = 0.6,
                                     diversity_ratio: float = 0.1, max_concurrent: int = 20,
                                     rate_limit_per_second: int = 3, processing_timeout: float = 90.0,
                                     max_retries: int = 3, retry_delay: float = 1.0,
                                     checkpoint_interval: int = 50) -> Dict[str, Any]:
    """Main function to generate diversity Q&A pairs with controlled ratios."""
    config = DiversityConfig(
        clustering_folder_name=clustering_folder_name,
        model=model,
        temperature=temperature,
        n_proximity_groups=2,  # Fixed: always sample 2 proximity groups from different clusters
        max_concurrent=max_concurrent,
        rate_limit_per_second=rate_limit_per_second,
        processing_timeout=processing_timeout,
        max_retries=max_retries,
        retry_delay=retry_delay,
        checkpoint_interval=checkpoint_interval
    )
    
    generator = DiversityQAGenerator(config, clustering_base_dir, target_qa_count, embgen_root)
    return asyncio.run(generator.generate_diversity_qa_with_ratios(proximity_ratio, diversity_ratio))