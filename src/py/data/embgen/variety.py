"""Variety Q&A generation using random proximity groups within clusters."""
import json
import asyncio
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Tuple
from dataclasses import dataclass
import sys
import random
import time
from aiolimiter import AsyncLimiter

sys.path.append(str(Path(__file__).parent.parent.parent))

from utils.data_utils import load_config
from utils.llm_utils import query_llm_with_retry
from prompts.EmbGen import Proximity


@dataclass
class VarietyConfig:
    """Configuration for variety Q&A generation."""
    clustering_folder_name: str
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_concurrent: int = 20
    rate_limit_per_second: int = 3
    processing_timeout: float = 90.0
    max_retries: int = 3
    retry_delay: float = 1.0
    n_proximity_groups: int = 2
    checkpoint_interval: int = 50
    max_parallel_tasks: int = 40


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


class VarietyQAGenerator:
    """Generate Q&A pairs using variety sampling (random proximity groups within clusters)."""
    
    def __init__(self, config: VarietyConfig, clustering_base_dir: str, target_qa_count: int, embgen_root: str = None):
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
        
        # Create variety output directory
        if embgen_root:
            self.output_dir = Path(embgen_root) / "variety"
        else:
            embgen_base_dir = self.clustering_base_dir / "EmbGen"
            embgen_base_dir.mkdir(exist_ok=True)
            embgen_root_dir = embgen_base_dir / f"EmbGen_{self.timestamp}"
            embgen_root_dir.mkdir(exist_ok=True)
            self.output_dir = embgen_root_dir / "variety"
        
        self.output_dir.mkdir(exist_ok=True)
        self.qa_dir = self.output_dir / "qa_generated"
        self.qa_dir.mkdir(exist_ok=True)
        self.cluster_qa_dir = self.qa_dir / "by_cluster"
        self.cluster_qa_dir.mkdir(exist_ok=True)
        
        self.checkpoint_path = str(self.output_dir / "variety_checkpoint.json")
        
        print(f"✅ Initialized Variety Q&A Generator")
        print(f"   📂 Reading from: {self.clustering_dir.name}")
        print(f"   💾 Output directory: {self.output_dir}")
        print(f"   🎯 Target Q&A pairs: {self.target_qa_count}")
        print(f"   🎲 Proximity groups per sample: {self.config.n_proximity_groups}")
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
            "generation_type": "variety",
            "data": data,
            "configuration": self.config.__dict__
        }
        with open(self.checkpoint_path, 'w', encoding='utf-8') as f:
            json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)
        print(f"💾 Variety checkpoint saved")
    
    def load_proximity_groups_by_cluster(self) -> Dict[str, List[Dict]]:
        """Load proximity groups organized by cluster."""
        consolidated_file = self.groups_dir / "all_proximity_groups.json"
        if not consolidated_file.exists():
            raise FileNotFoundError(f"Consolidated groups file not found: {consolidated_file}")
        
        with open(consolidated_file, 'r', encoding='utf-8') as f:
            consolidated_data = json.load(f)
        
        all_groups = consolidated_data['groups']
        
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
    
    def calculate_variety_targets_by_cluster(self, proximity_results_dir: Path, 
                                            proximity_ratio: float, variety_ratio: float) -> Dict[str, int]:
        """Calculate variety targets based on proximity Q&A counts per cluster."""
        print(f"📊 Calculating variety targets from proximity results...")
        print(f"   Using ratios - Proximity: {proximity_ratio}, Variety: {variety_ratio}")
        
        cluster_targets = {}
        proximity_cluster_dir = proximity_results_dir / "by_cluster"
        
        if not proximity_cluster_dir.exists():
            raise FileNotFoundError(f"Proximity cluster results not found: {proximity_cluster_dir}")
        
        for cluster_file in proximity_cluster_dir.glob("cluster_*_qa.json"):
            with open(cluster_file, 'r', encoding='utf-8') as f:
                cluster_data = json.load(f)
            
            cluster_id = cluster_data['metadata']['cluster_id']
            actual_proximity_qa = cluster_data['metadata']['total_qa_pairs']
            variety_target = int(actual_proximity_qa * (variety_ratio / proximity_ratio))
            
            cluster_targets[cluster_id] = variety_target
            print(f"   Cluster {cluster_id}: {actual_proximity_qa} proximity Q&A → {variety_target} variety target")
        
        total_variety_target = sum(cluster_targets.values())
        print(f"   📝 Total variety target: {total_variety_target} Q&A pairs")
        
        return cluster_targets
    
    def sample_proximity_groups(self, cluster_id: str, groups_by_cluster: Dict[str, List[Dict]]) -> List[Dict]:
        """Sample n_proximity_groups random proximity groups from the same cluster."""
        cluster_groups = groups_by_cluster[cluster_id]
        
        if len(cluster_groups) < self.config.n_proximity_groups:
            sampled_groups = random.choices(cluster_groups, k=self.config.n_proximity_groups)
        else:
            sampled_groups = random.sample(cluster_groups, self.config.n_proximity_groups)
        
        formatted_groups = []
        for group in sampled_groups:
            formatted_groups.append({
                'group_id': group['group_id'],
                'cluster_id': cluster_id,
                'entities': group['entities']
            })
        
        return formatted_groups
    
    def _validate_qa_format(self, qa_pairs: Any) -> bool:
        """Validate Q&A pairs match expected format."""
        if not isinstance(qa_pairs, list) or not qa_pairs:
            return False
        
        required_fields = {'question', 'answer'}
        
        for qa in qa_pairs:
            if not isinstance(qa, dict):
                return False
            if not required_fields.issubset(qa.keys()):
                return False
        
        return True
    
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
    
    async def generate_qa_for_proximity_groups(self, proximity_groups: List[Dict], 
                                               variety_group_id: str, 
                                               semaphore: asyncio.Semaphore) -> Dict[str, Any]:
        """Generate Q&A for multiple proximity groups (variety)."""
        async with semaphore:
            await self.rate_limiter.acquire()
            
            for attempt in range(self.config.max_retries + 1):
                try:
                    if attempt > 0:
                        delay = self.config.retry_delay * (2 ** (attempt - 1))
                        await asyncio.sleep(delay)
                    
                    system_prompt = Proximity.get_multi_group_system_prompt()
                    user_prompt = Proximity.get_multi_group_user_prompt(proximity_groups)
                    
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
                            all_entities = []
                            source_group_ids = []
                            for group in proximity_groups:
                                all_entities.extend(group['entities'])
                                source_group_ids.append(group['group_id'])
                            
                            return {
                                'group_id': variety_group_id,
                                'proximity_groups': source_group_ids,
                                'entities': all_entities,
                                'qa_pairs': qa_pairs,
                                'status': 'success',
                                'prompt_type': 'multi_group_variety',
                                'qa_count': len(qa_pairs),
                                'entity_count': len(all_entities),
                                'proximity_group_count': len(proximity_groups),
                                'generation_type': 'variety',
                                'processing_time': datetime.now().isoformat(),
                                'retry_count': attempt + 1
                            }
                        else:
                            if attempt == self.config.max_retries:
                                return self._create_error_result(variety_group_id, proximity_groups, 
                                                                f'Parse error: {parse_error}', attempt + 1)
                            continue
                    else:
                        if attempt == self.config.max_retries:
                            return self._create_error_result(variety_group_id, proximity_groups, 
                                                            'Empty response from LLM', attempt + 1)
                        continue
                
                except Exception as e:
                    if attempt == self.config.max_retries:
                        return self._create_error_result(variety_group_id, proximity_groups, str(e), attempt + 1)
                    continue
            
            return self._create_error_result(variety_group_id, proximity_groups, 
                                            'Max retries exceeded', self.config.max_retries + 1)
    
    def _create_error_result(self, variety_group_id: str, proximity_groups: List[Dict], 
                            error: str, retry_count: int) -> Dict[str, Any]:
        """Create error result for variety generation."""
        all_entities = []
        source_group_ids = []
        for group in proximity_groups:
            all_entities.extend(group['entities'])
            source_group_ids.append(group['group_id'])
        
        return {
            'group_id': variety_group_id,
            'proximity_groups': source_group_ids,
            'entities': all_entities,
            'qa_pairs': [],
            'status': 'failed',
            'error': error,
            'prompt_type': 'multi_group_variety',
            'qa_count': 0,
            'entity_count': len(all_entities),
            'proximity_group_count': len(proximity_groups),
            'generation_type': 'variety',
            'retry_count': retry_count
        }
        
    async def process_variety_groups_with_cluster_targets(
        self,
        groups_by_cluster: Dict[str, List[Dict]],
        cluster_targets: Dict[str, int]
    ) -> Dict[str, Any]:
        """Generate variety Q&A until cluster targets met with predictive buffering."""
        
        # Initialize state
        cluster_qa_counts = {cid: 0 for cid in cluster_targets}
        cluster_group_counters = {cid: 0 for cid in cluster_targets}
        cluster_pending_qa = {cid: 0 for cid in cluster_targets}
        avg_qa_per_group = 4.0
        all_results = []
        
        # Resume from checkpoint
        checkpoint_data, has_checkpoint = self.load_checkpoint()
        if has_checkpoint:
            all_results = checkpoint_data.get('results', [])
            for r in all_results:
                if r['status'] == 'success':
                    cid = r['group_id'].split('_')[1]
                    cluster_qa_counts[cid] = cluster_qa_counts.get(cid, 0) + r['qa_count']
                    cluster_group_counters[cid] = max(cluster_group_counters.get(cid, 0), 
                                                       int(r['group_id'].split('_')[2]) + 1)
            successful = [r for r in all_results if r['status'] == 'success']
            if successful:
                avg_qa_per_group = sum(r['qa_count'] for r in successful) / len(successful)
            print(f"🔄 Resumed: {len(all_results)} groups, {sum(cluster_qa_counts.values())} Q&A, "
                  f"avg {avg_qa_per_group:.1f}/group")
        
        semaphore = asyncio.Semaphore(self.config.max_concurrent)
        active_tasks = []
        active_clusters = {cid for cid, tgt in cluster_targets.items() 
                          if cluster_qa_counts[cid] < tgt}
        checkpoint_counter = len(all_results)
        
        print(f"🎯 Targets: {cluster_targets} | Active: {len(active_clusters)}")
        
        # Only stop creating tasks when we're OVER target + buffer
        buffer_multiplier = 1.5  # Allow 50% overshoot buffer
        
        # Main loop
        while active_clusters:
            # Create tasks with adjusted predictive check
            while len(active_tasks) < self.config.max_parallel_tasks and active_clusters:
                created = False
                for cid in list(active_clusters):
                    if len(active_tasks) >= self.config.max_parallel_tasks:
                        break
                    
                    # ✅ FIXED: More lenient predictive check
                    current_total = cluster_qa_counts[cid] + cluster_pending_qa[cid]
                    target_with_buffer = cluster_targets[cid] * buffer_multiplier
                    
                    # Only stop if we're significantly over target
                    if current_total >= target_with_buffer:
                        print(f"   ⏸️  Cluster {cid}: pausing (current={current_total:.0f}, "
                              f"target={cluster_targets[cid]})")
                        continue
                    
                    # Validate cluster has groups
                    if len(groups_by_cluster.get(cid, [])) < 2:
                        print(f"   ⚠️ Cluster {cid}: insufficient groups")
                        active_clusters.discard(cid)
                        continue
                    
                    # Sample proximity groups
                    try:
                        prox_groups = self.sample_proximity_groups(cid, groups_by_cluster)
                    except Exception as e:
                        print(f"   ❌ Cluster {cid}: sampling failed - {e}")
                        active_clusters.discard(cid)
                        continue
                    
                    if not prox_groups:
                        print(f"   ⚠️ Cluster {cid}: no groups sampled")
                        active_clusters.discard(cid)
                        continue
                    
                    # Create task
                    gid = f"variety_{cid}_{cluster_group_counters[cid]}"
                    task = asyncio.create_task(
                        self.generate_qa_for_proximity_groups(prox_groups, gid, semaphore)
                    )
                    task.cluster_id = cid
                    active_tasks.append(task)
                    
                    cluster_group_counters[cid] += 1
                    cluster_pending_qa[cid] += avg_qa_per_group
                    created = True
                
                if not created:
                    break
            
            if not active_tasks:
                print(f"   ⚠️ No active tasks, checking cluster status:")
                for cid in cluster_targets:
                    print(f"      Cluster {cid}: {cluster_qa_counts[cid]}/{cluster_targets[cid]} "
                          f"(pending: {cluster_pending_qa[cid]:.1f})")
                break
            
            # Process completions
            done, pending = await asyncio.wait(active_tasks, return_when=asyncio.FIRST_COMPLETED)
            
            for task in done:
                r = await task
                cid = task.cluster_id
                all_results.append(r)
                checkpoint_counter += 1
                
                if r['status'] == 'success':
                    cluster_qa_counts[cid] += r['qa_count']
                    cluster_pending_qa[cid] = max(0, cluster_pending_qa[cid] - avg_qa_per_group)
                    
                    # Update average (exponential moving average)
                    avg_qa_per_group = avg_qa_per_group * 0.9 + r['qa_count'] * 0.1
                    
                    print(f"   ✅ {r['group_id']}: {r['qa_count']} Q&A "
                          f"(cluster: {cluster_qa_counts[cid]}/{cluster_targets[cid]})")
                    
                    # Only mark complete if we've reached target
                    if cluster_qa_counts[cid] >= cluster_targets[cid]:
                        active_clusters.discard(cid)
                        print(f"🎯 Cluster {cid} reached: {cluster_qa_counts[cid]}/{cluster_targets[cid]}")
                else:
                    cluster_pending_qa[cid] = max(0, cluster_pending_qa[cid] - avg_qa_per_group)
                    print(f"   ❌ {r['group_id']}: {r.get('error', 'Unknown error')}")
            
            # Checkpoint
            if checkpoint_counter % self.config.checkpoint_interval == 0:
                self.save_checkpoint({
                    'cluster_targets': cluster_targets,
                    'cluster_qa_counts': cluster_qa_counts,
                    'avg_qa_per_group': avg_qa_per_group,
                    'results': all_results
                })
            
            active_tasks = list(pending)
        
        # ✅ IMPORTANT: Process remaining tasks
        if active_tasks:
            print(f"   ⏳ Waiting for {len(active_tasks)} remaining tasks...")
            remaining_results = await asyncio.gather(*active_tasks, return_exceptions=True)
            
            for r in remaining_results:
                if isinstance(r, dict) and r.get('status') == 'success':
                    cid = r['group_id'].split('_')[1]
                    cluster_qa_counts[cid] += r['qa_count']
                    all_results.append(r)
                    print(f"   ✅ {r['group_id']}: {r['qa_count']} Q&A (final batch)")
        
        # ============================================
        # Save results by cluster
        # ============================================
        cluster_results = {}
        for r in all_results:
            cid = r['group_id'].split('_')[1]
            cluster_results.setdefault(cid, []).append(r)
        
        # ✅ CRITICAL: Actually save the cluster files!
        for cid, results in cluster_results.items():
            successful = [r for r in results if r['status'] == 'success']
            total_qa = sum(r['qa_count'] for r in successful)
            
            cluster_file = self.cluster_qa_dir / f"variety_cluster_{cid}_qa.json"
            
            with open(cluster_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'metadata': {
                        'cluster_id': cid,
                        'generation_type': 'variety',
                        'created_at': datetime.now().isoformat(),
                        'total_groups': len(results),
                        'successful_groups': len(successful),
                        'total_qa_pairs': total_qa,
                        'sampling_method': 'random_2_proximity_groups_per_sample'
                    },
                    'qa_results': results
                }, f, indent=2, ensure_ascii=False)
            
            print(f"💾 Saved variety cluster {cid}: {total_qa} Q&A")
        
        # Return results
        successful = [r for r in all_results if r['status'] == 'success']
        total_qa = sum(r['qa_count'] for r in successful)
        
        print(f"\n🎉 Variety: {total_qa}/{sum(cluster_targets.values())} Q&A pairs")
        for cid in cluster_qa_counts:
            if cluster_targets[cid] > 0:
                print(f"   Cluster {cid}: {cluster_qa_counts[cid]}/{cluster_targets[cid]} "
                      f"({cluster_qa_counts[cid]/cluster_targets[cid]*100:.1f}%)")
        
        return {
            'metadata': {
                'generation_type': 'variety',
                'created_at': datetime.now().isoformat(),
                'target_qa_count': sum(cluster_targets.values()),
                'actual_qa_count': total_qa,
                'output_directory': str(self.output_dir),
                'cluster_targets': cluster_targets,
                'cluster_achieved': cluster_qa_counts,
                'config': self.config.__dict__
            },
            'results': {
                'total_groups': len(all_results),
                'successful_groups': len(successful),
                'total_qa_pairs': total_qa,
                'success_rate': len(successful) / len(all_results) if all_results else 0
            },
            'all_results': all_results
        }
    
    def _create_results(self, all_results: List[Dict], cluster_qa_counts: Dict[str, int], 
                       cluster_targets: Dict[str, int]) -> Dict[str, Any]:
        """Create final variety results."""
        successful_results = [r for r in all_results if r['status'] == 'success']
        total_qa_pairs = sum(r['qa_count'] for r in successful_results)
        
        # Organize by cluster
        cluster_results = {}
        for result in all_results:
            group_id = result['group_id']
            cluster_id = group_id.split('_')[1] if '_' in group_id else 'unknown'
            if cluster_id not in cluster_results:
                cluster_results[cluster_id] = []
            cluster_results[cluster_id].append(result)
        
        # Save cluster results
        for cluster_id, results in cluster_results.items():
            cluster_file = self.cluster_qa_dir / f"variety_cluster_{cluster_id}_qa.json"
            successful_results_cluster = [r for r in results if r['status'] == 'success']
            total_qa_pairs_cluster = sum(r['qa_count'] for r in successful_results_cluster)
            
            cluster_data = {
                'metadata': {
                    'cluster_id': cluster_id,
                    'generation_type': 'variety',
                    'created_at': datetime.now().isoformat(),
                    'total_groups': len(results),
                    'successful_groups': len(successful_results_cluster),
                    'total_qa_pairs': total_qa_pairs_cluster,
                    'sampling_method': f'random_{self.config.n_proximity_groups}_proximity_groups_per_sample',
                    'qa_format_version': '2.0',
                    'has_rationale': True,
                    'has_question_types': True
                },
                'qa_results': results
            }
            
            with open(cluster_file, 'w', encoding='utf-8') as f:
                json.dump(cluster_data, f, indent=2, ensure_ascii=False)
            
            print(f"💾 Saved variety cluster {cluster_id}: {total_qa_pairs_cluster} Q&A pairs")
        
        return {
            'metadata': {
                'generation_type': 'variety',
                'created_at': datetime.now().isoformat(),
                'target_qa_count': self.target_qa_count,
                'actual_qa_count': total_qa_pairs,
                'output_directory': str(self.output_dir),
                'cluster_targets': cluster_targets,
                'cluster_achieved': cluster_qa_counts,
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
    
    async def generate_variety_qa_with_ratios(self, proximity_ratio: float, variety_ratio: float) -> Dict[str, Any]:
        """Main variety generation using proximity groups."""
        print(f"🎲 Starting variety Q&A generation with proximity groups")
        
        groups_by_cluster = self.load_proximity_groups_by_cluster()
        proximity_qa_dir = Path(self.output_dir).parent / "proximity" / "qa_generated"
        
        try:
            cluster_targets = self.calculate_variety_targets_by_cluster(proximity_qa_dir, proximity_ratio, variety_ratio)
        except FileNotFoundError as e:
            print(f"⚠️ Proximity results not found: {e}")
            print(f"🧪 Switching to TEST MODE with proportional targets")
            
            total_groups = sum(len(groups) for groups in groups_by_cluster.values())
            cluster_targets = {}
            for cluster_id, groups in groups_by_cluster.items():
                proportion = len(groups) / total_groups
                cluster_target = max(1, int(self.target_qa_count * proportion))
                cluster_targets[cluster_id] = cluster_target
                print(f"   Test Cluster {cluster_id}: {cluster_target} Q&A pairs")
        
        results = await self.process_variety_groups_with_cluster_targets(groups_by_cluster, cluster_targets)
        
        final_file = self.qa_dir / "variety_qa_complete.json"
        with open(final_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        if os.path.exists(self.checkpoint_path):
            os.remove(self.checkpoint_path)
            print("🗑️ Variety checkpoint cleared")
        
        return results


def generate_variety_qa_with_ratios(clustering_base_dir: str, clustering_folder_name: str, target_qa_count: int,
                                   model: str = "gpt-4o-mini", temperature: float = 0.001,
                                   embgen_root: str = None, proximity_ratio: float = 0.6,
                                   variety_ratio: float = 0.3, max_concurrent: int = 20,
                                   rate_limit_per_second: int = 3, processing_timeout: float = 90.0,
                                   max_retries: int = 3, retry_delay: float = 1.0,
                                   checkpoint_interval: int = 50, max_parallel_tasks: int = 40) -> Dict[str, Any]:
    """Main function to generate variety Q&A pairs with controlled ratios."""
    config = VarietyConfig(
        clustering_folder_name=clustering_folder_name,
        model=model,
        temperature=temperature,
        n_proximity_groups=2,
        max_concurrent=max_concurrent,
        rate_limit_per_second=rate_limit_per_second,
        processing_timeout=processing_timeout,
        max_retries=max_retries,
        retry_delay=retry_delay,
        checkpoint_interval=checkpoint_interval,
        max_parallel_tasks=max_parallel_tasks
    )
    
    generator = VarietyQAGenerator(config, clustering_base_dir, target_qa_count, embgen_root)
    return asyncio.run(generator.generate_variety_qa_with_ratios(proximity_ratio, variety_ratio))