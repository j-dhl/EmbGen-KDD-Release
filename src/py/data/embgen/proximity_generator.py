"""Proximity Q&A generation from proximity groups."""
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

sys.path.append(str(Path(__file__).parent.parent.parent))

from utils.data_utils import load_config
from utils.llm_utils import query_llm_with_retry
from prompts.EmbGen import Proximity


@dataclass
class QAGenerationConfig:
    """Configuration for Q&A generation from proximity groups."""
    clustering_folder_name: str
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_concurrent: int = 5
    rate_limit_per_second: int = 3
    processing_timeout: float = 90.0
    max_groups_to_process: Optional[int] = None
    prioritize_multi_entity: bool = True
    max_retries: int = 3
    retry_delay: float = 1.0
    checkpoint_path: Optional[str] = None
    checkpoint_interval: int = 50
    proximity: float = 0.6
    variety: float = 0.3
    diversity: float = 0.1


class RateLimiter:
    """Rate limiter to control API requests per second."""
    
    def __init__(self, rate_per_second: int):
        self.rate_per_second = rate_per_second
        self.min_interval = 1.0 / rate_per_second
        self.last_call_time = 0
        self._lock = asyncio.Lock()
    
    async def acquire(self):
        async with self._lock:
            current_time = time.time()
            time_since_last = current_time - self.last_call_time
            if time_since_last < self.min_interval:
                sleep_time = self.min_interval - time_since_last
                await asyncio.sleep(sleep_time)
            self.last_call_time = time.time()


class QAGenerator:
    """Generate Q&A pairs from proximity groups using LLM."""
    
    def __init__(self, config: QAGenerationConfig, clustering_base_dir: str):
        self.config = config
        self.clustering_base_dir = Path(clustering_base_dir)
        self.rate_limiter = RateLimiter(self.config.rate_limit_per_second)
        
        # Validate ratios
        total_ratio = self.config.proximity + self.config.variety + self.config.diversity
        if abs(total_ratio - 1.0) > 0.001:
            raise ValueError(f"Proximity, variety, and diversity ratios must sum to 1.0, got {total_ratio}")
        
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
        
        # Create or find EmbGen directory
        embgen_base_dir = self.clustering_base_dir / "EmbGen"
        embgen_base_dir.mkdir(exist_ok=True)
        
        existing_embgen_dirs = list(embgen_base_dir.glob("EmbGen_*"))
        self.embgen_root = None
        
        for existing_dir in sorted(existing_embgen_dirs, reverse=True):
            master_checkpoint_file = existing_dir / "master_checkpoint.json"
            if master_checkpoint_file.exists():
                print(f"🔍 Found existing EmbGen directory with checkpoint: {existing_dir.name}")
                self.embgen_root = existing_dir
                break
        
        if self.embgen_root is None:
            self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.embgen_root = embgen_base_dir / f"EmbGen_{self.timestamp}"
            self.embgen_root.mkdir(exist_ok=True)
            print(f"🆕 Created new EmbGen directory: {self.embgen_root.name}")
        else:
            print(f"♻️  Reusing existing EmbGen directory: {self.embgen_root.name}")
        
        # Create proximity subdirectory
        self.embgen_dir = self.embgen_root / "proximity"
        self.embgen_dir.mkdir(exist_ok=True)
        
        self.qa_dir = self.embgen_dir / "qa_generated"
        self.qa_dir.mkdir(exist_ok=True)
        self.cluster_qa_dir = self.qa_dir / "by_cluster"
        self.cluster_qa_dir.mkdir(exist_ok=True)
        self.analysis_dir = self.qa_dir / "analysis"
        self.analysis_dir.mkdir(exist_ok=True)
        
        if self.config.checkpoint_path is None:
            self.config.checkpoint_path = str(self.embgen_dir / "qa_generation_checkpoint.json")
        else:
            checkpoint_filename = os.path.basename(self.config.checkpoint_path)
            self.config.checkpoint_path = str(self.embgen_dir / checkpoint_filename)
        
        self.master_checkpoint_path = str(self.embgen_root / "master_checkpoint.json")
        self.master_checkpoint_manager = MasterCheckpointManager(self.master_checkpoint_path)
        
        print(f"✅ Initialized Proximity Q&A Generator")
        print(f"   📂 Reading from clustering directory: {self.clustering_dir.name}")
        print(f"   📂 Proximity groups source: {self.groups_dir}")
        print(f"   💾 Q&A output root: {self.embgen_root.name}")
        print(f"   📂 Proximity output: {self.embgen_dir.name}")
        print(f"   📁 Q&A results will be saved to: {self.qa_dir}")
        print(f"   🤖 Model: {self.config.model}")
        print(f"   💾 Checkpoint: {self.config.checkpoint_path}")
        print(f"   💾 Master checkpoint: {self.master_checkpoint_path}")
    
    def save_checkpoint(self, data: Dict[str, Any], step: str = "progress"):
        """Save checkpoint with detailed progress information."""
        if not self.config.checkpoint_path:
            return
        
        checkpoint_dir = os.path.dirname(self.config.checkpoint_path)
        if checkpoint_dir:
            os.makedirs(checkpoint_dir, exist_ok=True)
        
        cluster_results = data.get('cluster_results', {})
        total_processed = 0
        total_successful = 0
        total_qa_pairs = 0
        
        for cluster_id, results in cluster_results.items():
            if isinstance(results, list):
                total_processed += len(results)
                successful = [r for r in results if r.get('status') == 'success']
                total_successful += len(successful)
                total_qa_pairs += sum(r.get('qa_count', 0) for r in successful)
        
        checkpoint_data = {
            "timestamp": datetime.now().isoformat(),
            "step": step,
            "data": data,
            "configuration": self.config.__dict__,
            "progress": {
                "clusters_completed": len([k for k, v in data.get('completed_clusters', {}).items() if v]),
                "total_clusters": data.get('total_clusters', 0),
                "groups_processed": total_processed,
                "successful_groups": total_successful,
                "total_qa_pairs": total_qa_pairs,
                "completion_percentage": round(
                    (len([k for k, v in data.get('completed_clusters', {}).items() if v]) /
                     max(1, data.get('total_clusters', 1))) * 100, 2
                ) if data.get('total_clusters', 0) > 0 else 0
            }
        }
        
        with open(self.config.checkpoint_path, 'w', encoding='utf-8') as f:
            json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)
        
        progress = checkpoint_data['progress']
        print(f"💾 Checkpoint saved: {step}")
        print(f"   📊 Clusters: {progress['clusters_completed']}/{progress['total_clusters']} ({progress['completion_percentage']}%)")
        print(f"   📝 Groups processed: {progress['groups_processed']} ({progress['successful_groups']} successful)")
        print(f"   💬 Q&A pairs: {progress['total_qa_pairs']}")
    
    def load_checkpoint(self) -> Tuple[Dict[str, Any], bool]:
        """Load checkpoint with detailed status information."""
        if not self.config.checkpoint_path or not os.path.exists(self.config.checkpoint_path):
            print("🆕 No checkpoint found - starting fresh")
            return {}, False
        
        try:
            with open(self.config.checkpoint_path, 'r', encoding='utf-8') as f:
                checkpoint_data = json.load(f)
            
            data = checkpoint_data['data']
            progress = checkpoint_data.get('progress', {})
            
            print(f"🔄 Checkpoint loaded: {checkpoint_data['step']} from {checkpoint_data['timestamp']}")
            print(f"   📊 Previous progress: {progress.get('clusters_completed', 0)}/{progress.get('total_clusters', 0)} clusters ({progress.get('completion_percentage', 0)}%)")
            print(f"   📝 Groups processed: {progress.get('groups_processed', 0)} ({progress.get('successful_groups', 0)} successful)")
            print(f"   💬 Existing Q&A pairs: {progress.get('total_qa_pairs', 0)}")
            
            return data, True
        except Exception as e:
            print(f"⚠️ Error loading checkpoint: {e}")
            return {}, False
    
    def clear_checkpoint(self):
        """Clear checkpoint file after successful completion."""
        if self.config.checkpoint_path and os.path.exists(self.config.checkpoint_path):
            os.remove(self.config.checkpoint_path)
            print("🗑️ Checkpoint cleared after successful completion")
    
    def load_proximity_groups(self) -> Dict[str, Any]:
        """Load proximity groups from the saved files."""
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
        
        for cluster_id in groups_by_cluster:
            cluster_groups = groups_by_cluster[cluster_id]
            if self.config.prioritize_multi_entity:
                cluster_groups.sort(key=lambda x: (x['is_single_entity'], -x['group_size']))
            else:
                cluster_groups.sort(key=lambda x: -x['group_size'])
            groups_by_cluster[cluster_id] = cluster_groups
        
        multi_entity_count = len([g for g in all_groups if not g['is_single_entity']])
        single_entity_count = len([g for g in all_groups if g['is_single_entity']])
        
        print(f"✅ Loaded proximity groups:")
        print(f"   📊 Total groups: {len(all_groups)}")
        print(f"   🔗 Multi-entity groups: {multi_entity_count}")
        print(f"   📄 Single-entity groups: {single_entity_count}")
        print(f"   🗂️ Clusters: {len(groups_by_cluster)}")
        
        return {
            'all_groups': all_groups,
            'groups_by_cluster': groups_by_cluster,
            'overall_stats': consolidated_data.get('overall_stats', {})
        }
    
    def select_groups_for_processing(self, groups_by_cluster: Dict[str, List[Dict]],
                                    completed_clusters: Dict[str, bool] = None) -> Dict[str, List[Dict]]:
        """Select groups for processing, organized by cluster, excluding completed ones."""
        completed_clusters = completed_clusters or {}
        selected_by_cluster = {}
        total_selected = 0
        
        remaining_clusters = {k: v for k, v in groups_by_cluster.items()
                             if not completed_clusters.get(k, False)}
        
        if self.config.max_groups_to_process is None:
            selected_by_cluster = remaining_clusters.copy()
            total_selected = sum(len(groups) for groups in remaining_clusters.values())
        else:
            remaining_quota = self.config.max_groups_to_process
            for cluster_id, groups in remaining_clusters.items():
                if remaining_quota <= 0:
                    break
                groups_to_take = min(len(groups), remaining_quota)
                selected_by_cluster[cluster_id] = groups[:groups_to_take]
                remaining_quota -= groups_to_take
                total_selected += groups_to_take
        
        total_multi = 0
        total_single = 0
        for groups in selected_by_cluster.values():
            for group in groups:
                if group['is_single_entity']:
                    total_single += 1
                else:
                    total_multi += 1
        
        print(f"📋 Selected {total_selected} groups for Q&A generation:")
        print(f"   🔗 Multi-entity groups: {total_multi}")
        print(f"   📄 Single-entity groups: {total_single}")
        print(f"   🗂️ Clusters to process: {len(selected_by_cluster)}")
        
        return selected_by_cluster
    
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
    
    async def generate_qa_for_group_with_retry(self, group: Dict, semaphore: asyncio.Semaphore) -> Dict[str, Any]:
        """Generate Q&A for a single proximity group with retry mechanism."""
        async with semaphore:
            await self.rate_limiter.acquire()
            
            group_id = group['group_id']
            last_error = None
            
            for attempt in range(self.config.max_retries + 1):
                try:
                    if attempt > 0:
                        delay = self.config.retry_delay * (2 ** (attempt - 1))
                        await asyncio.sleep(delay)
                    
                    result = await self._generate_qa_for_group(group)
                    result['retry_count'] = attempt + 1
                    
                    if result['status'] == 'success':
                        return result
                    else:
                        last_error = result.get('error', 'Unknown error')
                        if attempt == self.config.max_retries:
                            return result
                
                except Exception as e:
                    last_error = str(e)
                    if attempt == self.config.max_retries:
                        return {
                            'group_id': group_id,
                            'group': group,
                            'qa_pairs': [],
                            'status': 'failed',
                            'error': f'Final attempt failed: {last_error}',
                            'prompt_type': 'unknown',
                            'qa_count': 0,
                            'entity_count': group.get('group_size', 0),
                            'retry_count': attempt + 1
                        }
    
    async def _generate_qa_for_group(self, group: Dict) -> Dict[str, Any]:
        """Generate Q&A for a single proximity group using LLM."""
        try:
            group_id = group['group_id']
            entities = group['entities']
            group_size = group['group_size']
            
            entity_group_data = []
            for entity in entities:
                entity_group_data.append({
                    'entity_name': entity['entity_name'],
                    'entity_explanation': entity['entity_explanation']
                })
            
            if group_size == 1:
                system_prompt, user_prompt = Proximity.get_single_entity_prompt(entity_group_data[0])
                prompt_type = "single_entity"
            else:
                system_prompt = Proximity.get_system_prompt()
                user_prompt = Proximity.get_user_prompt(entity_group_data)
                prompt_type = "multi_entity"
            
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
                    return {
                        'group_id': group_id,
                        'group': group,
                        'qa_pairs': qa_pairs,
                        'status': 'success',
                        'prompt_type': prompt_type,
                        'qa_count': len(qa_pairs),
                        'entity_count': group_size,
                        'avg_similarity': group.get('avg_similarity', 1.0),
                        'processing_time': datetime.now().isoformat()
                    }
                else:
                    return {
                        'group_id': group_id,
                        'group': group,
                        'qa_pairs': [],
                        'status': 'failed',
                        'error': f'Parse error: {parse_error}',
                        'prompt_type': prompt_type,
                        'qa_count': 0,
                        'entity_count': group_size
                    }
            else:
                return {
                    'group_id': group_id,
                    'group': group,
                    'qa_pairs': [],
                    'status': 'failed',
                    'error': 'Empty response from LLM',
                    'prompt_type': prompt_type,
                    'qa_count': 0,
                    'entity_count': group_size
                }
        
        except Exception as e:
            return {
                'group_id': group.get('group_id', 'unknown'),
                'group': group,
                'qa_pairs': [],
                'status': 'failed',
                'error': str(e),
                'prompt_type': 'unknown',
                'qa_count': 0,
                'entity_count': group.get('group_size', 0)
            }
    
    async def process_cluster_groups(self, cluster_id: str, groups: List[Dict]) -> List[Dict]:
        """Process all groups in a single cluster with concurrency control."""
        print(f"\n🔄 Processing Cluster {cluster_id}: {len(groups)} groups")
        
        semaphore = asyncio.Semaphore(self.config.max_concurrent)
        tasks = [self.generate_qa_for_group_with_retry(group, semaphore) for group in groups]
        
        results = []
        completed = 0
        successful = 0
        failed = 0
        total_qa_pairs = 0
        start_time = time.time()
        
        for coro in asyncio.as_completed(tasks):
            try:
                result = await coro
                results.append(result)
                completed += 1
                
                if result['status'] == 'success':
                    successful += 1
                    total_qa_pairs += result['qa_count']
                else:
                    failed += 1
                
                if completed % self.config.checkpoint_interval == 0 or completed == len(tasks):
                    success_rate = (successful / completed) * 100 if completed > 0 else 0
                    elapsed_time = time.time() - start_time
                    avg_time_per_group = elapsed_time / completed if completed > 0 else 0
                    remaining_time = avg_time_per_group * (len(tasks) - completed)
                    
                    print(f"   📊 Cluster {cluster_id}: {completed}/{len(tasks)} | "
                          f"Success: {successful} | Failed: {failed} | "
                          f"Success Rate: {success_rate:.1f}% | "
                          f"Q&A: {total_qa_pairs} | "
                          f"ETA: {remaining_time:.0f}s")
            
            except Exception as e:
                print(f"❌ Unexpected error in cluster {cluster_id}: {e}")
                failed += 1
                completed += 1
        
        total_time = time.time() - start_time
        print(f"✅ Cluster {cluster_id} completed in {total_time:.1f}s: "
              f"{successful} successful, {failed} failed, {total_qa_pairs} Q&A pairs")
        
        return results
    
    async def save_cluster_results(self, cluster_id: str, cluster_results: List[Dict]):
        """Save results for a single cluster immediately after processing."""
        cluster_qa_file = self.cluster_qa_dir / f"cluster_{cluster_id}_qa.json"
        
        successful_results = [r for r in cluster_results if r['status'] == 'success']
        failed_results = [r for r in cluster_results if r['status'] == 'failed']
        multi_entity_results = [r for r in successful_results if r['entity_count'] > 1]
        single_entity_results = [r for r in successful_results if r['entity_count'] == 1]
        
        total_qa_pairs = sum(r['qa_count'] for r in successful_results)
        total_entities = sum(r['entity_count'] for r in cluster_results)
        
        cluster_data = {
            'metadata': {
                'cluster_id': cluster_id,
                'created_at': datetime.now().isoformat(),
                'total_groups_processed': len(cluster_results),
                'successful_groups': len(successful_results),
                'failed_groups': len(failed_results),
                'success_rate': len(successful_results) / len(cluster_results) if cluster_results else 0,
                'total_qa_pairs': total_qa_pairs,
                'total_entities_processed': total_entities,
                'multi_entity_groups': len(multi_entity_results),
                'single_entity_groups': len(single_entity_results),
                'avg_qa_per_successful_group': total_qa_pairs / len(successful_results) if successful_results else 0,
                'qa_format_version': '2.0',
                'has_rationale': True,
                'has_question_types': True
            },
            'qa_results': cluster_results
        }
        
        with open(cluster_qa_file, 'w', encoding='utf-8') as f:
            json.dump(cluster_data, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Saved cluster {cluster_id}: {total_qa_pairs} Q&A pairs from {len(successful_results)} successful groups")
    
    async def generate_qa_for_all_clusters_with_checkpoint(self, selected_by_cluster: Dict[str, List[Dict]]) -> Dict[str, List[Dict]]:
        """Process all clusters with checkpoint support."""
        print(f"\n🤖 Starting Q&A generation for {len(selected_by_cluster)} clusters...")
        
        checkpoint_data, has_checkpoint = self.load_checkpoint()
        completed_clusters = checkpoint_data.get('completed_clusters', {})
        all_results = checkpoint_data.get('cluster_results', {})
        
        remaining_clusters = {k: v for k, v in selected_by_cluster.items()
                             if not completed_clusters.get(k, False)}
        
        if not remaining_clusters:
            print("✅ All clusters already processed!")
            return all_results
        
        print(f"📋 Processing status:")
        print(f"   📊 Total clusters: {len(selected_by_cluster)}")
        print(f"   ✅ Already completed: {len(completed_clusters)}")
        print(f"   ⏳ Remaining to process: {len(remaining_clusters)}")
        
        total_groups = sum(len(groups) for groups in selected_by_cluster.values())
        total_processed = sum(len(results) for results in all_results.values() if isinstance(results, list))
        total_successful = sum(len([r for r in results if r.get('status') == 'success'])
                              for results in all_results.values() if isinstance(results, list))
        total_failed = total_processed - total_successful
        total_qa_pairs = sum(sum(r.get('qa_count', 0) for r in results if r.get('status') == 'success')
                            for results in all_results.values() if isinstance(results, list))
        
        overall_start_time = time.time()
        
        for cluster_id, groups in remaining_clusters.items():
            print(f"\n{'='*60}")
            print(f"🗂️ Processing Cluster {cluster_id} ({len(groups)} groups)")
            
            try:
                cluster_results = await self.process_cluster_groups(cluster_id, groups)
                all_results[cluster_id] = cluster_results
                completed_clusters[cluster_id] = True
                
                cluster_successful = len([r for r in cluster_results if r['status'] == 'success'])
                cluster_failed = len([r for r in cluster_results if r['status'] == 'failed'])
                cluster_qa_pairs = sum(r['qa_count'] for r in cluster_results if r['status'] == 'success')
                
                total_processed += len(cluster_results)
                total_successful += cluster_successful
                total_failed += cluster_failed
                total_qa_pairs += cluster_qa_pairs
                
                await self.save_cluster_results(cluster_id, cluster_results)
                
                checkpoint_data = {
                    'completed_clusters': completed_clusters,
                    'cluster_results': all_results,
                    'total_clusters': len(selected_by_cluster)
                }
                self.save_checkpoint(checkpoint_data, f"cluster_{cluster_id}_completed")
                
                overall_progress = len(completed_clusters) / len(selected_by_cluster) * 100
                overall_success_rate = total_successful / total_processed * 100 if total_processed > 0 else 0
                elapsed_time = time.time() - overall_start_time
                
                print(f"🎯 Overall Progress: {len(completed_clusters)}/{len(selected_by_cluster)} clusters "
                      f"({overall_progress:.1f}%) | "
                      f"Success Rate: {overall_success_rate:.1f}% | "
                      f"Total Q&A: {total_qa_pairs} | "
                      f"Time: {elapsed_time:.1f}s")
            
            except Exception as e:
                print(f"❌ Error processing cluster {cluster_id}: {e}")
                continue
        
        total_time = time.time() - overall_start_time
        print(f"\n🎉 All clusters completed in {total_time:.1f}s!")
        print(f"📊 Final results: {total_successful} successful, {total_failed} failed")
        print(f"📝 Total Q&A pairs generated: {total_qa_pairs}")
        
        return all_results
    
    def create_consolidated_dataset(self, all_results: Dict[str, List[Dict]]) -> str:
        """Create consolidated Q&A dataset from all cluster results."""
        consolidated_qa = []
        total_successful = 0
        total_failed = 0
        
        for cluster_id, cluster_results in all_results.items():
            for result in cluster_results:
                if result['status'] == 'success':
                    total_successful += 1
                    for qa_pair in result['qa_pairs']:
                        qa_entry = {
                            'question': qa_pair.get('question', ''),
                            'answer': qa_pair.get('answer', ''),
                            'primary_entity': qa_pair.get('primary_entity', ''),
                            'supporting_entities': qa_pair.get('supporting_entities', []),
                            'question_type': qa_pair.get('question_type', 'unknown'),
                            'rationale': qa_pair.get('rationale', ''),
                            'source_group_id': result['group_id'],
                            'source_cluster': cluster_id,
                            'group_size': result['entity_count'],
                            'group_avg_similarity': result['avg_similarity'],
                            'prompt_type': result['prompt_type'],
                            'entities_in_group': [e['entity_name'] for e in result['group']['entities']],
                            'processing_time': result.get('processing_time', ''),
                            'retry_count': result.get('retry_count', 1)
                        }
                        consolidated_qa.append(qa_entry)
                else:
                    total_failed += 1
        
        consolidated_file = self.qa_dir / "consolidated_qa_dataset.json"
        consolidated_data = {
            'metadata': {
                'created_at': datetime.now().isoformat(),
                'generation_type': 'proximity_based_qa',
                'model_used': self.config.model,
                'total_qa_pairs': len(consolidated_qa),
                'total_groups_processed': total_successful + total_failed,
                'successful_groups': total_successful,
                'failed_groups': total_failed,
                'qa_format_version': '2.0',
                'config_used': self.config.__dict__
            },
            'qa_pairs': consolidated_qa
        }
        
        with open(consolidated_file, 'w', encoding='utf-8') as f:
            json.dump(consolidated_data, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Saved consolidated dataset: {len(consolidated_qa)} Q&A pairs")
        return str(consolidated_file)
    
    def generate_final_analysis(self, all_results: Dict[str, List[Dict]]) -> str:
        """Generate comprehensive analysis of all Q&A generation results."""
        all_qa_results = []
        cluster_stats = {}
        
        for cluster_id, cluster_results in all_results.items():
            all_qa_results.extend(cluster_results)
            
            successful = [r for r in cluster_results if r['status'] == 'success']
            failed = [r for r in cluster_results if r['status'] == 'failed']
            total_qa = sum(r['qa_count'] for r in successful)
            
            cluster_stats[cluster_id] = {
                'total_groups': len(cluster_results),
                'successful_groups': len(successful),
                'failed_groups': len(failed),
                'success_rate': len(successful) / len(cluster_results) if cluster_results else 0,
                'total_qa_pairs': total_qa,
                'avg_qa_per_successful_group': total_qa / len(successful) if successful else 0
            }
        
        successful_results = [r for r in all_qa_results if r['status'] == 'success']
        failed_results = [r for r in all_qa_results if r['status'] == 'failed']
        
        multi_entity_results = [r for r in successful_results if r['entity_count'] > 1]
        single_entity_results = [r for r in successful_results if r['entity_count'] == 1]
        
        total_qa_pairs = sum(r['qa_count'] for r in successful_results)
        group_sizes = [r['entity_count'] for r in successful_results]
        qa_counts = [r['qa_count'] for r in successful_results]
        retry_counts = [r.get('retry_count', 1) for r in all_qa_results]
        
        analysis_data = {
            'metadata': {
                'created_at': datetime.now().isoformat(),
                'analysis_type': 'qa_generation_analysis'
            },
            'overall_performance': {
                'total_groups_processed': len(all_qa_results),
                'successful_groups': len(successful_results),
                'failed_groups': len(failed_results),
                'success_rate': len(successful_results) / len(all_qa_results) if all_qa_results else 0,
                'total_qa_pairs_generated': total_qa_pairs,
                'avg_qa_per_successful_group': total_qa_pairs / len(successful_results) if successful_results else 0
            },
            'cluster_breakdown': cluster_stats,
            'group_type_analysis': {
                'multi_entity_groups': {
                    'count': len(multi_entity_results),
                    'qa_pairs_generated': sum(r['qa_count'] for r in multi_entity_results),
                    'avg_qa_per_group': sum(r['qa_count'] for r in multi_entity_results) / len(multi_entity_results) if multi_entity_results else 0
                },
                'single_entity_groups': {
                    'count': len(single_entity_results),
                    'qa_pairs_generated': sum(r['qa_count'] for r in single_entity_results),
                    'avg_qa_per_group': sum(r['qa_count'] for r in single_entity_results) / len(single_entity_results) if single_entity_results else 0
                }
            },
            'quality_metrics': {
                'avg_group_size': float(np.mean(group_sizes)) if group_sizes else 0,
                'max_group_size': int(max(group_sizes)) if group_sizes else 0,
                'min_group_size': int(min(group_sizes)) if group_sizes else 0,
                'avg_qa_count': float(np.mean(qa_counts)) if qa_counts else 0,
                'max_qa_count': int(max(qa_counts)) if qa_counts else 0,
                'min_qa_count': int(min(qa_counts)) if qa_counts else 0
            },
            'retry_analysis': {
                'avg_retries_per_group': float(np.mean(retry_counts)) if retry_counts else 0,
                'max_retries': int(max(retry_counts)) if retry_counts else 0,
                'groups_requiring_retries': len([r for r in retry_counts if r > 1])
            },
            'error_analysis': {
                'total_failures': len(failed_results),
                'error_types': {}
            }
        }
        
        for result in failed_results:
            error = result.get('error', 'Unknown error')
            analysis_data['error_analysis']['error_types'][error] = analysis_data['error_analysis']['error_types'].get(error, 0) + 1
        
        analysis_file = self.analysis_dir / "qa_generation_analysis.json"
        with open(analysis_file, 'w', encoding='utf-8') as f:
            json.dump(analysis_data, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Saved comprehensive analysis to: {analysis_file}")
        return str(analysis_file)
    
    async def generate_qa_from_proximity_groups(self) -> Dict[str, Any]:
        """Main pipeline for generating Q&A from proximity groups with checkpoint support."""
        print(f"🚀 Starting Q&A generation from proximity groups")
        print(f"🤖 Model: {self.config.model}")
        print(f"🔧 Max concurrent: {self.config.max_concurrent}")
        print(f"🔄 Max retries: {self.config.max_retries}")
        print(f"💾 Checkpoint enabled: {bool(self.config.checkpoint_path)}")
        
        groups_data = self.load_proximity_groups()
        checkpoint_data, has_checkpoint = self.load_checkpoint()
        completed_clusters = checkpoint_data.get('completed_clusters', {})
        
        selected_by_cluster = self.select_groups_for_processing(
            groups_data['groups_by_cluster'],
            completed_clusters
        )
        
        all_results = await self.generate_qa_for_all_clusters_with_checkpoint(selected_by_cluster)
        
        consolidated_path = self.create_consolidated_dataset(all_results)
        analysis_path = self.generate_final_analysis(all_results)
        
        total_groups = sum(len(results) for results in all_results.values())
        successful_groups = sum(len([r for r in results if r['status'] == 'success']) for results in all_results.values())
        total_qa_pairs = sum(sum(r['qa_count'] for r in results if r['status'] == 'success') for results in all_results.values())
        
        file_paths = {
            'consolidated_dataset': consolidated_path,
            'analysis': analysis_path
        }
        
        for cluster_id in all_results.keys():
            file_paths[f'cluster_{cluster_id}'] = str(self.cluster_qa_dir / f"cluster_{cluster_id}_qa.json")
        
        final_results = {
            'metadata': {
                'created_at': datetime.now().isoformat(),
                'process_type': 'qa_generation_from_proximity_groups',
                'config': self.config.__dict__,
                'output_directory': str(self.qa_dir)
            },
            'processing_results': {
                'clusters_processed': len(all_results),
                'groups_loaded': len(groups_data['all_groups']),
                'groups_processed': total_groups,
                'successful_generations': successful_groups,
                'failed_generations': total_groups - successful_groups,
                'total_qa_pairs_generated': total_qa_pairs,
                'success_rate': successful_groups / total_groups if total_groups > 0 else 0,
                'avg_qa_per_successful_group': total_qa_pairs / successful_groups if successful_groups > 0 else 0
            },
            'file_paths': file_paths,
            'cluster_results': all_results
        }
        
        final_results_file = self.qa_dir / "qa_generation_complete.json"
        with open(final_results_file, 'w', encoding='utf-8') as f:
            json.dump(final_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n🎉 Q&A generation completed successfully!")
        print(f"📊 Generated {total_qa_pairs} Q&A pairs from {successful_groups} successful groups")
        print(f"📁 Results saved to: {self.qa_dir}")
        
        self.clear_checkpoint()
        
        return final_results


@dataclass
class MasterCheckpoint:
    """Master checkpoint for tracking all three generation phases."""
    proximity_complete: bool = False
    variety_complete: bool = False
    diversity_complete: bool = False
    proximity_qa_count: int = 0
    variety_qa_count: int = 0
    diversity_qa_count: int = 0
    embgen_root: Optional[str] = None
    ratios: Optional[Dict[str, float]] = None
    targets: Optional[Dict[str, int]] = None
    last_updated: Optional[str] = None


class MasterCheckpointManager:
    """Manages the master checkpoint for all generation phases."""
    
    def __init__(self, checkpoint_path: str):
        self.checkpoint_path = checkpoint_path
    
    def load_checkpoint(self) -> Tuple[MasterCheckpoint, bool]:
        """Load master checkpoint."""
        if not os.path.exists(self.checkpoint_path):
            return MasterCheckpoint(), False
        
        try:
            with open(self.checkpoint_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            checkpoint = MasterCheckpoint(
                proximity_complete=data.get('proximity_complete', False),
                variety_complete=data.get('variety_complete', False),
                diversity_complete=data.get('diversity_complete', False),
                proximity_qa_count=data.get('proximity_qa_count', 0),
                variety_qa_count=data.get('variety_qa_count', 0),
                diversity_qa_count=data.get('diversity_qa_count', 0),
                embgen_root=data.get('embgen_root'),
                ratios=data.get('ratios'),
                targets=data.get('targets'),
                last_updated=data.get('last_updated')
            )
            
            print(f"📋 Master checkpoint loaded:")
            print(f"   Proximity: {'✅' if checkpoint.proximity_complete else '⏳'} ({checkpoint.proximity_qa_count} Q&A)")
            print(f"   Variety: {'✅' if checkpoint.variety_complete else '⏳'} ({checkpoint.variety_qa_count} Q&A)")
            print(f"   Diversity: {'✅' if checkpoint.diversity_complete else '⏳'} ({checkpoint.diversity_qa_count} Q&A)")
            
            return checkpoint, True
        
        except Exception as e:
            print(f"⚠️ Error loading master checkpoint: {e}")
            return MasterCheckpoint(), False
    
    def save_checkpoint(self, checkpoint: MasterCheckpoint):
        """Save master checkpoint."""
        checkpoint.last_updated = datetime.now().isoformat()
        
        data = {
            'proximity_complete': checkpoint.proximity_complete,
            'variety_complete': checkpoint.variety_complete,
            'diversity_complete': checkpoint.diversity_complete,
            'proximity_qa_count': checkpoint.proximity_qa_count,
            'variety_qa_count': checkpoint.variety_qa_count,
            'diversity_qa_count': checkpoint.diversity_qa_count,
            'embgen_root': checkpoint.embgen_root,
            'ratios': checkpoint.ratios,
            'targets': checkpoint.targets,
            'last_updated': checkpoint.last_updated
        }
        
        os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)
        
        with open(self.checkpoint_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Master checkpoint saved - P:{'✅' if checkpoint.proximity_complete else '⏳'} "
              f"V:{'✅' if checkpoint.variety_complete else '⏳'} "
              f"D:{'✅' if checkpoint.diversity_complete else '⏳'}")
    
    def clear_checkpoint(self):
        """Clear master checkpoint."""
        if os.path.exists(self.checkpoint_path):
            os.remove(self.checkpoint_path)
            print("🗑️ Master checkpoint cleared")


def calculate_qa_targets(proximity_qa_count: int, proximity_ratio: float,
                        variety_ratio: float, diversity_ratio: float) -> Dict[str, int]:
    """Calculate targets where ratios represent percentages of final dataset."""
    total_qa_target = int(proximity_qa_count / proximity_ratio)
    variety_target = int(total_qa_target * variety_ratio)
    diversity_target = int(total_qa_target * diversity_ratio)
    
    print(f"📊 Percentage-based target calculation:")
    print(f"   Total dataset target: {total_qa_target} Q&A pairs")
    print(f"   Proximity (actual): {proximity_qa_count} ({proximity_ratio*100:.0f}%)")
    print(f"   Variety target: {variety_target} ({variety_ratio*100:.0f}%)")
    print(f"   Diversity target: {diversity_target} ({diversity_ratio*100:.0f}%)")
    print(f"   Final composition: {proximity_qa_count + variety_target + diversity_target} total")
    
    return {
        'proximity_actual': proximity_qa_count,
        'variety_target': variety_target,
        'diversity_target': diversity_target,
        'total_target': proximity_qa_count + variety_target + diversity_target,
        'total_dataset_target': total_qa_target,
        'ratios': {
            'proximity': proximity_ratio,
            'variety': variety_ratio,
            'diversity': diversity_ratio
        }
    }


def validate_environment():
    """Validate required environment variables."""
    api_base = os.getenv("API_BASE")
    api_key = os.getenv("API_KEY")
    
    if not api_base:
        print("❌ Error: API_BASE environment variable is not set")
        return False
    
    if not api_key:
        print("❌ Error: API_KEY environment variable is not set")
        return False
    
    if not (api_base.startswith('http://') or api_base.startswith('https://')):
        print(f"❌ Error: Invalid API_BASE URL: {api_base}")
        return False
    
    print(f"✅ Environment variables validated:")
    print(f"   API_BASE: {api_base}")
    print(f"   API_KEY: {'*' * (len(api_key) - 4) + api_key[-4:] if len(api_key) > 4 else '***'}")
    
    return True


if __name__ == "__main__":
    start_time = time.time()
    results = main()
    end_time = time.time()
    
    if results:
        total_qa_pairs = results['total_qa_pairs']
        print(f"\n🎯 Process completed successfully!")
        print(f"📈 Total: {total_qa_pairs:,} Q&A pairs")
        print(f"📁 All results saved in: {results['embgen_root']}")
    else:
        print(f"\n💥 Process failed or was interrupted")
        sys.exit(1)
    
    print(f"\n🏁 Q&A Generation session ended")
    print(f"⏱️  Time incurred: {(end_time - start_time)/60:.2f} minutes")