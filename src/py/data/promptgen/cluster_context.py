import asyncio
import json
import os
from pathlib import Path
from typing import Dict, List, Any, Tuple
import sys
import time
from dataclasses import dataclass
import logging
from contextlib import asynccontextmanager

# Add path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.llm_utils import query_llm_with_retry
from utils.data_utils import load_config
from prompts.PromptGen import ClusterContextCapture

@dataclass
class ProcessingConfig:
    """Configuration for parallel processing."""
    max_concurrent_clusters: int = 5
    max_concurrent_groups: int = 15
    max_concurrent_consolidations: int = 8
    rate_limit_per_second: int = 10
    processing_timeout: float = 120.0
    batch_size: int = 30
    max_retries: int = 3
    retry_delay: float = 1.0

class ClusterLogger:
    """Thread-safe logger for cluster-specific messages."""
    
    def __init__(self):
        self._lock = asyncio.Lock()
        self._cluster_progress = {}
    
    async def log_cluster_message(self, cluster_id: str, message: str, level: str = "INFO"):
        """Log a cluster-specific message with proper formatting."""
        async with self._lock:
            timestamp = time.strftime("%H:%M:%S")
            formatted_message = f"[{timestamp}] [Cluster {cluster_id}] {message}"
            print(formatted_message)
    
    async def log_batch_progress(self, cluster_id: str, batch_num: int, batch_start: int, batch_end: int):
        """Log batch progress for a specific cluster."""
        message = f"📦 Processing batch {batch_num}: groups {batch_start+1}-{batch_end}"
        await self.log_cluster_message(cluster_id, message)
    
    async def log_group_result(self, cluster_id: str, group_index: int, action: str, pattern_count: int):
        """Log individual group processing result."""
        if action == "ADDED":
            emoji = "✅"
        elif action == "MERGED":
            emoji = "🔄"
        else:  # REDUNDANT
            emoji = "⏭️ "
        
        message = f"   {emoji} Group {group_index+1}: {action} - now {pattern_count} patterns"
        await self.log_cluster_message(cluster_id, message)
    
    async def log_cluster_summary(self, cluster_id: str, total_time: float, pattern_count: int, groups_processed: int):
        """Log cluster completion summary."""
        message = f"✅ Complete in {total_time:.1f}s: {pattern_count} patterns (processed {groups_processed} groups)"
        await self.log_cluster_message(cluster_id, message)

class RateLimiter:
    """Advanced rate limiter with burst capability and per-cluster tracking."""
    
    def __init__(self, rate_per_second: int, burst_size: int = None):
        self.rate_per_second = rate_per_second
        self.burst_size = burst_size or rate_per_second * 2
        self.tokens = self.burst_size
        self.last_refill = time.time()
        self._lock = asyncio.Lock()
        
    async def acquire(self):
        """Acquire permission with token bucket algorithm."""
        async with self._lock:
            now = time.time()
            # Refill tokens
            time_passed = now - self.last_refill
            self.tokens = min(self.burst_size, 
                            self.tokens + (time_passed * self.rate_per_second))
            self.last_refill = now
            
            if self.tokens >= 1:
                self.tokens -= 1
                return
            
            # Need to wait
            wait_time = (1 - self.tokens) / self.rate_per_second
            await asyncio.sleep(wait_time)
            self.tokens = 0

class Phase1ClusterContextCapture:
    """Optimized Phase 1 with clean cluster-specific logging."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.clustering_base_dir = Path(config['paths']['output'])
        self.clustering_folder_name = config['parameters']['synthetic_generation']['clustering_folder_name']
        self.model = config['parameters']['model']
        self.temperature = config['parameters']['temperature']
        self.max_context_points = config['parameters']['prompt_generation']['max_patterns']
        
        # Get prompt generation parameters from config
        prompt_params = config['parameters'].get('prompt_generation', {})
        
        # Enhanced parallel processing configuration - ALL FROM CONFIG
        self.processing_config = ProcessingConfig(
            max_concurrent_clusters=prompt_params.get('max_concurrent_clusters', 5),
            max_concurrent_groups=prompt_params.get('max_concurrent_groups', 15),
            max_concurrent_consolidations=prompt_params.get('max_concurrent_consolidations', 8),
            rate_limit_per_second=prompt_params.get('rate_limit_per_second', 10),
            processing_timeout=prompt_params.get('processing_timeout', 120.0),
            batch_size=prompt_params.get('batch_size', 30),
            max_retries=prompt_params.get('max_retries', 3),
            retry_delay=prompt_params.get('retry_delay', 1.0)
        )
        
        # Advanced rate limiter with burst capability - FROM CONFIG
        burst_size = prompt_params.get('burst_size', self.processing_config.rate_limit_per_second * 2)
        self.rate_limiter = RateLimiter(
            self.processing_config.rate_limit_per_second,
            burst_size=burst_size
        )
        
        # Cluster-specific logger
        self.logger = ClusterLogger()
        
        # Find clustering directory
        self.clustering_dir = self._find_clustering_dir()
        
        print(f"✅ Optimized Phase 1 Context Capture initialized")
        print(f"   📂 Clustering: {self.clustering_dir.name}")
        print(f"   🤖 Model: {self.model}")
        print(f"   🎯 Max patterns per cluster: {self.max_context_points}")
        print(f"   🔄 Concurrent clusters: {self.processing_config.max_concurrent_clusters}")
        print(f"   🔄 Concurrent groups per cluster: {self.processing_config.max_concurrent_groups}")
        print(f"   ⚡ Rate limit: {self.processing_config.rate_limit_per_second} req/sec (burst: {burst_size})")

    def _find_clustering_dir(self):
        """Find the clustering directory."""
        clustering_path = self.clustering_base_dir / self.clustering_folder_name
        if not clustering_path.exists():
            cluster_base = self.clustering_base_dir / "cluster"
            if cluster_base.exists():
                cluster_dirs = list(cluster_base.glob(f"*{self.clustering_folder_name}*"))
                if cluster_dirs:
                    clustering_path = cluster_dirs[0]
        
        if not clustering_path.exists():
            raise ValueError(f"Clustering folder not found: {clustering_path}")
        
        return clustering_path

    def load_proximity_groups_by_cluster(self) -> Dict[str, List[Dict]]:
        """Load proximity groups organized by cluster."""
        print("📂 Loading proximity groups by cluster...")
        
        proximity_groups_dir = self.clustering_dir / "proximity_groups"
        consolidated_file = proximity_groups_dir / "all_proximity_groups.json"
        
        if not consolidated_file.exists():
            raise FileNotFoundError(f"Proximity groups file not found: {consolidated_file}")
        
        with open(consolidated_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        all_groups = data['groups']
        
        # Organize by cluster
        groups_by_cluster = {}
        for group in all_groups:
            cluster_id = group['group_id'].split('_')[1] if '_' in group['group_id'] else 'unknown'
            if cluster_id not in groups_by_cluster:
                groups_by_cluster[cluster_id] = []
            groups_by_cluster[cluster_id].append(group)
        
        # Sort by size (largest first)
        for cluster_id in groups_by_cluster:
            groups_by_cluster[cluster_id].sort(key=lambda x: x['group_size'], reverse=True)
        
        print(f"✅ Loaded proximity groups for {len(groups_by_cluster)} clusters")
        for cluster_id, groups in groups_by_cluster.items():
            print(f"   Cluster {cluster_id}: {len(groups)} proximity groups")
        
        return groups_by_cluster

    def format_group_for_analysis(self, group: Dict) -> str:
        """Format proximity group for analysis."""
        entities = group['entities'][:3]
        formatted_lines = []
        
        formatted_lines.append(f"PROXIMITY GROUP (Size: {group['group_size']}):")
        formatted_lines.append("")
        
        for i, entity in enumerate(entities, 1):
            name = entity.get('entity_name', 'Unknown')
            explanation = entity.get('entity_explanation', 'No explanation')
            if len(explanation) > 100:
                explanation = explanation[:100] + "..."
            
            formatted_lines.append(f"{i}. **{name}**")
            formatted_lines.append(f"   {explanation}")
            formatted_lines.append("")
        
        if len(group['entities']) > 3:
            formatted_lines.append(f"... and {len(group['entities']) - 3} more similar entities")
        
        return "\n".join(formatted_lines)

    def clean_json_response(self, response: str) -> str:
        """Clean JSON from LLM response."""
        if not response:
            return ""
        
        response = response.strip()
        
        # Remove markdown
        if response.startswith('```json'):
            response = response[7:]
        elif response.startswith('```'):
            response = response[3:]
        if response.endswith('```'):
            response = response[:-3]
        
        response = response.strip()
        
        # Find JSON boundaries
        start_idx = response.find('{')
        end_idx = response.rfind('}')
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            response = response[start_idx:end_idx + 1]
        
        return response

    async def extract_group_nature_with_retry(self, cluster_id: str, group: Dict, group_index: int,
                                            semaphore: asyncio.Semaphore) -> Tuple[int, str]:
        """Extract the nature/context of a proximity group with retry mechanism."""
        async with semaphore:
            await self.rate_limiter.acquire()
            
            last_error = None
            for attempt in range(self.processing_config.max_retries + 1):
                try:
                    if attempt > 0:
                        base_delay = self.processing_config.retry_delay * (2 ** (attempt - 1))
                        jitter = base_delay * 0.1 * (0.5 - asyncio.get_event_loop().time() % 1)
                        delay = base_delay + jitter
                        await asyncio.sleep(delay)
                    
                    result = await self._extract_group_nature(group, group_index)
                    if result[1]:
                        return result
                    else:
                        last_error = "Empty pattern returned"
                        if attempt == self.processing_config.max_retries:
                            return result
                            
                except Exception as e:
                    last_error = str(e)
                    if attempt == self.processing_config.max_retries:
                        await self.logger.log_cluster_message(
                            cluster_id, 
                            f"⚠️ Error extracting nature for group {group_index} after {attempt + 1} attempts: {last_error}"
                        )
                        return group_index, ''
            
            return group_index, ''

    async def _extract_group_nature(self, group: Dict, group_index: int) -> Tuple[int, str]:
        """Extract the nature/context of a proximity group."""
        group_text = self.format_group_for_analysis(group)
        
        system_prompt = ClusterContextCapture.get_nature_extraction_system_prompt()
        user_prompt = ClusterContextCapture.get_nature_extraction_prompt().format(
            group_size=group['group_size'],
            group_entities=group_text
        )
        
        response = await query_llm_with_retry(
            api_base=os.getenv("API_BASE"),
            api_key=os.getenv("API_KEY"),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=self.model,
            timeout=self.processing_config.processing_timeout,
            temperature=self.temperature
        )
        
        if response and response.strip():
            cleaned_response = self.clean_json_response(response)
            result = json.loads(cleaned_response)
            return group_index, result.get('pattern_nature', '')
        
        return group_index, ''

    async def simple_consolidate_with_semaphore(self, new_pattern: str, current_patterns: List[str],
                                              semaphore: asyncio.Semaphore) -> List[str]:
        """Simple consolidation with semaphore control."""
        async with semaphore:
            await self.rate_limiter.acquire()
            return await self._simple_consolidate(new_pattern, current_patterns)

    async def _simple_consolidate(self, new_pattern: str, current_patterns: List[str]) -> List[str]:
        """Simple consolidation: redundant/merge with ONE/add new."""
        if not new_pattern:
            return current_patterns
        
        current_list_text = "\n".join([f"{i}. {pattern}" for i, pattern in enumerate(current_patterns)]) if current_patterns else "None"
        
        system_prompt = ClusterContextCapture.get_consolidation_system_prompt()
        user_prompt = ClusterContextCapture.get_consolidation_prompt().format(
            current_list=current_list_text,
            new_pattern=new_pattern
        )
        
        try:
            response = await query_llm_with_retry(
                api_base=os.getenv("API_BASE"),
                api_key=os.getenv("API_KEY"),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=self.model,
                timeout=self.processing_config.processing_timeout,
                temperature=self.temperature
            )
            
            if response and response.strip():
                cleaned_response = self.clean_json_response(response)
                result = json.loads(cleaned_response)
                action = result.get('action', 'add_new')
                
                if action == 'redundant':
                    return current_patterns
                elif action == 'merge':
                    merge_index = result.get('merge_with_index')
                    merged_pattern = result.get('merged_pattern', new_pattern)
                    if merge_index is not None and 0 <= merge_index < len(current_patterns):
                        new_list = current_patterns.copy()
                        new_list[merge_index] = merged_pattern
                        return new_list
                    else:
                        return current_patterns + [new_pattern]
                else:  # add_new
                    return current_patterns + [new_pattern]
            
            return current_patterns + [new_pattern]
            
        except Exception as e:
            # Silent error handling for consolidation - just add the pattern
            return current_patterns + [new_pattern]

    async def process_cluster_parallel_optimized(self, cluster_id: str, proximity_groups: List[Dict]) -> List[str]:
        """Fully optimized parallel processing with clean cluster-specific logging."""
        await self.logger.log_cluster_message(cluster_id, f"🔍 Starting processing ({len(proximity_groups)} proximity groups)")
        
        current_patterns = []
        
        # Create semaphores for parallel processing
        extraction_semaphore = asyncio.Semaphore(self.processing_config.max_concurrent_groups)
        consolidation_semaphore = asyncio.Semaphore(self.processing_config.max_concurrent_consolidations)
        
        # Adaptive batch sizing
        base_batch_size = self.processing_config.batch_size
        if len(proximity_groups) > 200:
            batch_size = min(50, base_batch_size)
        elif len(proximity_groups) < 20:
            batch_size = max(10, len(proximity_groups))
        else:
            batch_size = base_batch_size
        
        total_processed = 0
        start_time = time.time()
        
        # Process groups in optimized batches
        for batch_start in range(0, len(proximity_groups), batch_size):
            batch_end = min(batch_start + batch_size, len(proximity_groups))
            current_batch = [(i, proximity_groups[i]) for i in range(batch_start, batch_end)]
            
            batch_num = batch_start // batch_size + 1
            await self.logger.log_batch_progress(cluster_id, batch_num, batch_start, batch_end)
            
            # Extract natures in parallel with timeout protection
            extraction_tasks = [
                self.extract_group_nature_with_retry(cluster_id, group, i, extraction_semaphore)
                for i, group in current_batch
            ]
            
            try:
                batch_results = await asyncio.wait_for(
                    asyncio.gather(*extraction_tasks, return_exceptions=True),
                    timeout=self.processing_config.processing_timeout * 2
                )
            except asyncio.TimeoutError:
                await self.logger.log_cluster_message(cluster_id, "⚠️ Batch timeout, processing partial results")
                batch_results = [None] * len(extraction_tasks)
            
            # Process consolidations
            valid_patterns = []
            for result in batch_results:
                if isinstance(result, Exception) or result is None:
                    continue
                    
                group_index, pattern_nature = result
                total_processed += 1
                
                if not pattern_nature:
                    continue
                
                if len(current_patterns) >= self.max_context_points:
                    await self.logger.log_cluster_message(
                        cluster_id, 
                        f"🛑 Reached max patterns ({self.max_context_points}), stopping at group {group_index+1}"
                    )
                    break
                
                valid_patterns.append((group_index, pattern_nature))
            
            # Sequential consolidation with logging
            for group_index, pattern_nature in valid_patterns:
                if len(current_patterns) >= self.max_context_points:
                    break
                
                old_count = len(current_patterns)
                current_patterns = await self.simple_consolidate_with_semaphore(
                    pattern_nature, current_patterns, consolidation_semaphore
                )
                new_count = len(current_patterns)
                
                # Determine action and log
                if new_count > old_count:
                    action = "ADDED"
                elif new_count == old_count and current_patterns:
                    action = "MERGED"
                else:
                    action = "REDUNDANT"
                
                await self.logger.log_group_result(cluster_id, group_index, action, new_count)
            
            # Break if max reached
            if len(current_patterns) >= self.max_context_points:
                break
            
            # Progress update every few batches
            if batch_num % 3 == 0:
                elapsed_time = time.time() - start_time
                await self.logger.log_cluster_message(
                    cluster_id, 
                    f"📈 Progress: {total_processed}/{len(proximity_groups)} groups, {elapsed_time:.1f}s elapsed"
                )
        
        total_time = time.time() - start_time
        await self.logger.log_cluster_summary(cluster_id, total_time, len(current_patterns), total_processed)
        
        # Show final patterns for this cluster
        if current_patterns:
            await self.logger.log_cluster_message(cluster_id, "📋 Final patterns:")
            for i, pattern in enumerate(current_patterns, 1):
                await self.logger.log_cluster_message(cluster_id, f"   {i}. {pattern}")
        
        return current_patterns

    async def capture_all_clusters_parallel(self) -> Dict[str, List[str]]:
        """Process all clusters in parallel with organized logging."""
        print(f"🚀 Starting Parallel Phase 1 Context Capture")
        
        groups_by_cluster = self.load_proximity_groups_by_cluster()
        
        # Create cluster processing semaphore
        cluster_semaphore = asyncio.Semaphore(self.processing_config.max_concurrent_clusters)
        
        async def process_single_cluster(cluster_id: str, proximity_groups: List[Dict]) -> Tuple[str, List[str]]:
            """Process a single cluster with semaphore control."""
            async with cluster_semaphore:
                try:
                    patterns = await self.process_cluster_parallel_optimized(cluster_id, proximity_groups)
                    return cluster_id, patterns
                except Exception as e:
                    await self.logger.log_cluster_message(cluster_id, f"❌ Processing error: {e}")
                    import traceback
                    traceback.print_exc()
                    return cluster_id, []
        
        total_start_time = time.time()
        
        # Process all clusters in parallel
        cluster_tasks = [
            process_single_cluster(cluster_id, proximity_groups)
            for cluster_id, proximity_groups in groups_by_cluster.items()
        ]
        
        print(f"🔄 Processing {len(cluster_tasks)} clusters in parallel (max concurrent: {self.processing_config.max_concurrent_clusters})")
        print(f"📋 Monitor individual cluster progress below:\n")
        
        # Execute all cluster processing tasks in parallel
        cluster_results = await asyncio.gather(*cluster_tasks, return_exceptions=True)
        
        # Collect results
        cluster_contexts = {}
        successful_clusters = 0
        failed_clusters = 0
        
        for result in cluster_results:
            if isinstance(result, Exception):
                print(f"❌ Cluster processing exception: {result}")
                failed_clusters += 1
                continue
            
            cluster_id, patterns = result
            cluster_contexts[cluster_id] = patterns
            if patterns:
                successful_clusters += 1
            else:
                failed_clusters += 1
        
        total_time = time.time() - total_start_time
        
        # Enhanced summary
        total_patterns = sum(len(patterns) for patterns in cluster_contexts.values())
        avg_patterns = total_patterns / len(cluster_contexts) if cluster_contexts else 0
        
        print(f"\n📊 PARALLEL PHASE 1 SUMMARY:")
        print(f"   Total clusters: {len(cluster_contexts)}")
        print(f"   Successful clusters: {successful_clusters}")
        print(f"   Failed clusters: {failed_clusters}")
        print(f"   Success rate: {successful_clusters/(successful_clusters+failed_clusters)*100:.1f}%")
        print(f"   Total patterns: {total_patterns}")
        print(f"   Average per cluster: {avg_patterns:.1f}")
        print(f"   Total processing time: {total_time:.1f}s ({total_time/60:.2f} minutes)")
        print(f"   Average time per cluster: {total_time/len(cluster_contexts):.1f}s")
        print(f"   Throughput: {len(cluster_contexts)/(total_time/60):.1f} clusters/minute")
        
        return cluster_contexts

    # Keep the old method for backward compatibility
    async def capture_all_clusters_simple(self) -> Dict[str, List[str]]:
        """Alias for the new parallel method."""
        return await self.capture_all_clusters_parallel()

async def run_phase1_simple():
    """Run optimized parallel Phase 1."""
    current_dir = os.path.dirname(__file__)
    config_path = os.path.join(current_dir, '../../config/data_config.yaml')
    config_path = os.path.abspath(config_path)
    
    config = load_config(config_path)
    
    phase1 = Phase1ClusterContextCapture(config)
    cluster_contexts = await phase1.capture_all_clusters_parallel()
    
    return cluster_contexts

if __name__ == "__main__":
    start_time = time.time()
    results = asyncio.run(run_phase1_simple())
    end_time = time.time()
    
    print("✅ Optimized Parallel Phase 1 Complete!")
    print(f"⏱️  Total execution time: {(end_time - start_time)/60:.2f} minutes")