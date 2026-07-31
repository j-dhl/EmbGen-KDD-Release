import json
import asyncio
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Tuple
import sys
import time

# Add path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.llm_utils import query_llm_with_retry
from utils.data_utils import load_config
from prompts.PromptGen import MainPrompt, PromptOptimization

# Import optimized cluster context functionality
from data.promptgen.cluster_context import Phase1ClusterContextCapture

class ClusterPromptGenerator:
    """Enhanced cluster prompt generator with full parallelization."""
        
    def __init__(self, config: Dict[str, Any], resume_dir: Path = None):
        """Enhanced cluster prompt generator with resumption support."""
        self.config = config
        self.clustering_base_dir = Path(config['paths']['output'])
        self.clustering_folder_name = config['parameters']['synthetic_generation']['clustering_folder_name']
        self.model = config['parameters']['model']
        self.temperature = config['parameters']['temperature']
        
        # Parallel processing configuration for Phase 2
        prompt_params = config['parameters'].get('prompt_generation', {})
        self.max_concurrent_prompt_optimizations = prompt_params.get('max_concurrent_prompt_optimizations', 8)
        self.prompt_optimization_timeout = prompt_params.get('prompt_optimization_timeout', 150.0)
        
        # Find clustering directory
        self.clustering_dir = self._find_clustering_dir()
        
        # Create output directory - with resumption support
        if resume_dir and resume_dir.exists():
            self.output_dir = resume_dir
            print(f"♻️ Resuming with existing directory: {self.output_dir}")
        else:
            self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.output_dir = self.clustering_base_dir / "PromptGen" / f"PromptGen_{self.timestamp}"
            self.output_dir.mkdir(parents=True, exist_ok=True)
            print(f"🆕 Created new directory: {self.output_dir}")
        
        # Get main prompt
        self.main_prompt = MainPrompt().system_prompt()
        
        print(f"✅ Enhanced Cluster Prompt Generator initialized")
        print(f"   📂 Clustering: {self.clustering_dir.name}")
        print(f"   💾 Output: {self.output_dir}")
        print(f"   🤖 Model: {self.model}")
        print(f"   🔄 Concurrent prompt optimizations: {self.max_concurrent_prompt_optimizations}")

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

    async def run_phase1_cluster_context(self) -> Dict[str, List[str]]:
        """Phase 1: Extract cluster contexts using optimized parallel functionality."""
        print(f"\n🔍 PHASE 1: Parallel Cluster Context Extraction")
        print(f"{'='*60}")
        
        # Initialize Phase 1 processor with enhanced parallelism
        phase1 = Phase1ClusterContextCapture(self.config)
        
        # Run parallel context extraction
        cluster_contexts = await phase1.capture_all_clusters_parallel()
        
        # Summary
        total_patterns = sum(len(patterns) for patterns in cluster_contexts.values())
        successful_clusters = len([c for c, p in cluster_contexts.items() if p])
        
        print(f"\n📊 PHASE 1 SUMMARY:")
        print(f"   Total clusters: {len(cluster_contexts)}")
        print(f"   Successful clusters: {successful_clusters}")
        print(f"   Total context patterns: {total_patterns}")
        print(f"   Average patterns per cluster: {total_patterns/len(cluster_contexts):.1f}")
        print(f"   Success rate: {successful_clusters/len(cluster_contexts)*100:.1f}%")
        
        return cluster_contexts

    def format_cluster_patterns(self, context_patterns: List[str]) -> str:
        """Format cluster context patterns for prompt optimization."""
        if not context_patterns:
            return "No specific context patterns identified for this cluster."
        
        formatted = "CLUSTER CONTEXT PATTERNS:\n"
        for i, pattern in enumerate(context_patterns, 1):
            formatted += f"{i}. {pattern}\n"
        
        return formatted

    async def optimize_cluster_prompt_with_context(self, cluster_id: str, 
                                                 context_patterns: List[str],
                                                 semaphore: asyncio.Semaphore) -> Dict[str, Any]:
        """Phase 2: Optimize prompt for a cluster using its context patterns with semaphore control."""
        async with semaphore:
            print(f"   🔄 Optimizing prompt for cluster {cluster_id}...")
            
            # Format context patterns
            cluster_patterns = self.format_cluster_patterns(context_patterns)
            
            # Get optimization prompts
            system_prompt = PromptOptimization.get_system_prompt()
            user_prompt_template = PromptOptimization.get_user_prompt()
            
            # Check what parameters the template expects
            try:
                # Try to determine the template parameters by examining the template string
                if 'cluster_patterns' in user_prompt_template:
                    user_prompt = user_prompt_template.format(
                        base_prompt=self.main_prompt,
                        cluster_patterns=cluster_patterns
                    )
                elif 'cluster_entities' in user_prompt_template:
                    user_prompt = user_prompt_template.format(
                        base_prompt=self.main_prompt,
                        cluster_entities=cluster_patterns
                    )
                else:
                    # Fallback - try both common parameter names
                    try:
                        user_prompt = user_prompt_template.format(
                            base_prompt=self.main_prompt,
                            cluster_patterns=cluster_patterns
                        )
                    except KeyError:
                        user_prompt = user_prompt_template.format(
                            base_prompt=self.main_prompt,
                            cluster_entities=cluster_patterns
                        )
            except KeyError as e:
                print(f"     ❌ Template parameter error: {e}")
                print(f"     📝 Template: {user_prompt_template}")
                return {
                    'cluster_id': cluster_id,
                    'status': 'failed',
                    'error': f'Template parameter error: {e}',
                    'context_patterns': context_patterns,
                    'pattern_count': len(context_patterns)
                }
            
            try:
                response = await query_llm_with_retry(
                    api_base=os.getenv("API_BASE"),
                    api_key=os.getenv("API_KEY"),
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model=self.model,
                    timeout=self.prompt_optimization_timeout,
                    temperature=self.temperature
                )
                
                if response and response.strip():
                    print(f"     ✅ Optimization successful")
                    return {
                        'cluster_id': cluster_id,
                        'status': 'success',
                        'optimized_prompt': response.strip(),
                        'context_patterns': context_patterns,
                        'pattern_count': len(context_patterns)
                    }
                else:
                    print(f"     ❌ Empty response")
                    return {
                        'cluster_id': cluster_id,
                        'status': 'failed',
                        'error': 'Empty response from LLM',
                        'context_patterns': context_patterns,
                        'pattern_count': len(context_patterns)
                    }
                    
            except Exception as e:
                print(f"     ❌ Error: {str(e)}")
                return {
                    'cluster_id': cluster_id,
                    'status': 'failed',
                    'error': str(e),
                    'context_patterns': context_patterns,
                    'pattern_count': len(context_patterns)
                }

    async def run_phase2_prompt_generation_parallel(self, cluster_contexts: Dict[str, List[str]]) -> Dict[str, Any]:
        """Phase 2: Generate cluster-specific prompts in parallel - MAIN OPTIMIZATION."""
        print(f"\n🎯 PHASE 2: Parallel Cluster-Specific Prompt Generation")
        print(f"{'='*60}")
        
        # Create semaphore for controlling concurrent prompt optimizations
        optimization_semaphore = asyncio.Semaphore(self.max_concurrent_prompt_optimizations)
        
        async def optimize_single_cluster(cluster_id: str, context_patterns: List[str]) -> Tuple[str, Dict[str, Any]]:
            """Optimize prompt for a single cluster with error handling."""
            try:
                print(f"\n📊 Processing cluster {cluster_id} ({len(context_patterns)} context patterns)")
                
                # Show context patterns
                if context_patterns:
                    print(f"   🔍 Context patterns:")
                    for i, pattern in enumerate(context_patterns, 1):
                        preview = pattern[:100] + "..." if len(pattern) > 100 else pattern
                        print(f"     {i}. {preview}")
                else:
                    print(f"   ⚠️ No context patterns for this cluster")
                
                # Optimize prompt
                result = await self.optimize_cluster_prompt_with_context(
                    cluster_id, context_patterns, optimization_semaphore
                )
                
                return f"cluster_{cluster_id}", result
                
            except Exception as e:
                print(f"   ❌ Error processing cluster {cluster_id}: {e}")
                return f"cluster_{cluster_id}", {
                    'cluster_id': cluster_id,
                    'status': 'failed',
                    'error': str(e),
                    'context_patterns': context_patterns,
                    'pattern_count': len(context_patterns)
                }
        
        start_time = time.time()
        
        # Create tasks for all clusters
        optimization_tasks = [
            optimize_single_cluster(cluster_id, context_patterns)
            for cluster_id, context_patterns in cluster_contexts.items()
        ]
        
        print(f"🔄 Processing {len(optimization_tasks)} clusters in parallel (max concurrent: {self.max_concurrent_prompt_optimizations})")
        
        # Execute all optimization tasks in parallel
        try:
            optimization_results = await asyncio.gather(*optimization_tasks, return_exceptions=True)
        except Exception as e:
            print(f"❌ Error in parallel processing: {e}")
            optimization_results = []
        
        # Collect results
        results = {}
        successful = 0
        failed = 0
        
        for result in optimization_results:
            if isinstance(result, Exception):
                print(f"❌ Optimization exception: {result}")
                failed += 1
                continue
            
            cluster_key, optimization_result = result
            results[cluster_key] = optimization_result
            
            if optimization_result['status'] == 'success':
                successful += 1
            else:
                failed += 1
        
        total_time = time.time() - start_time
        
        print(f"\n📊 PHASE 2 SUMMARY:")
        print(f"   Total clusters processed: {len(results)}")
        print(f"   Successful optimizations: {successful}")
        print(f"   Failed optimizations: {failed}")
        print(f"   Success rate: {successful/(successful+failed)*100:.1f}%")
        print(f"   Processing time: {total_time:.1f}s ({total_time/60:.2f} minutes)")
        print(f"   Average time per cluster: {total_time/len(results):.1f}s")
        print(f"   Throughput: {len(results)/(total_time/60):.1f} clusters/minute")
        
        return results

    # Keep backward compatibility
    async def run_phase2_prompt_generation(self, cluster_contexts: Dict[str, List[str]]) -> Dict[str, Any]:
        """Alias for the new parallel method."""
        return await self.run_phase2_prompt_generation_parallel(cluster_contexts)

    async def save_final_results(self, cluster_contexts: Dict[str, List[str]],
                               prompt_results: Dict[str, Any]):
        """Save results as two separate JSON files with enhanced metadata."""
        save_start_time = time.time()
        
        # 1. Save cluster_contexts.json with enhanced metadata
        cluster_context_data = {
            'metadata': {
                'created_at': datetime.now().isoformat(),
                'clustering_folder': self.clustering_folder_name,
                'model_used': self.model,
                'temperature': self.temperature,
                'total_clusters': len(cluster_contexts),
                'total_context_patterns': sum(len(patterns) for patterns in cluster_contexts.values()),
                'avg_patterns_per_cluster': sum(len(patterns) for patterns in cluster_contexts.values()) / len(cluster_contexts) if cluster_contexts else 0,
                'successful_clusters': len([c for c, p in cluster_contexts.items() if p]),
                'empty_clusters': len([c for c, p in cluster_contexts.items() if not p]),
                'max_patterns_in_cluster': max(len(patterns) for patterns in cluster_contexts.values()) if cluster_contexts else 0,
                'min_patterns_in_cluster': min(len(patterns) for patterns in cluster_contexts.values()) if cluster_contexts else 0,
                'processing_method': 'parallel_optimized'
            },
            'cluster_contexts': cluster_contexts
        }
        
        cluster_contexts_file = self.output_dir / "cluster_contexts.json"
        with open(cluster_contexts_file, 'w', encoding='utf-8') as f:
            json.dump(cluster_context_data, f, indent=2, ensure_ascii=False)
        
        # 2. Save cluster_prompts.json with enhanced metadata
        successful_opts = len([r for r in prompt_results.values() if r['status'] == 'success'])
        failed_opts = len([r for r in prompt_results.values() if r['status'] == 'failed'])
        
        cluster_prompts_data = {
            'metadata': {
                'created_at': datetime.now().isoformat(),
                'clustering_folder': self.clustering_folder_name,
                'model_used': self.model,
                'temperature': self.temperature,
                'total_clusters': len(prompt_results),
                'successful_optimizations': successful_opts,
                'failed_optimizations': failed_opts,
                'success_rate': successful_opts / len(prompt_results) if prompt_results else 0,
                'processing_method': 'parallel_optimized',
                'max_concurrent_optimizations': self.max_concurrent_prompt_optimizations,
                'optimization_timeout': self.prompt_optimization_timeout
            },
            'starting_prompt': self.main_prompt,
            'cluster_prompts': {}
        }
        
        # Add optimized prompts (keeping existing structure)
        for cluster_key, result in prompt_results.items():
            cluster_prompts_data['cluster_prompts'][cluster_key] = {
                'cluster_id': result['cluster_id'],
                'status': result['status'],
                'optimized_prompt': result.get('optimized_prompt'),
                'error': result.get('error'),
                'context_patterns': result['context_patterns'],
                'pattern_count': result['pattern_count']
            }
        
        cluster_prompts_file = self.output_dir / "cluster_prompts.json"
        with open(cluster_prompts_file, 'w', encoding='utf-8') as f:
            json.dump(cluster_prompts_data, f, indent=2, ensure_ascii=False)
        
        save_time = time.time() - save_start_time
        
        print(f"\n💾 Results saved in {save_time:.1f}s:")
        print(f"   📄 Cluster contexts: {cluster_contexts_file}")
        print(f"   📄 Cluster prompts: {cluster_prompts_file}")
        print(f"   📊 Context metadata: {len(cluster_contexts)} clusters, {sum(len(p) for p in cluster_contexts.values())} patterns")
        print(f"   📊 Prompt metadata: {successful_opts} successful, {failed_opts} failed ({successful_opts/len(prompt_results)*100:.1f}% success)")
        
        return {
            'cluster_contexts': cluster_context_data,
            'cluster_prompts': cluster_prompts_data
        }

    async def generate_cluster_prompts_pipeline(self) -> Dict[str, Any]:
        """Complete optimized pipeline: Parallel Phase 1 + Parallel Phase 2."""
        print(f"🚀 Starting Complete Parallel Cluster Prompt Generation Pipeline")
        print(f"   📂 Output directory: {self.output_dir}")
        print(f"   🤖 Model: {self.model}")
        print(f"   🔄 Max concurrent context extraction: Dynamic (clusters + groups)")
        print(f"   🔄 Max concurrent prompt optimization: {self.max_concurrent_prompt_optimizations}")
        
        pipeline_start_time = time.time()
        
        try:
            # Phase 1: Extract cluster contexts in parallel
            phase1_start = time.time()
            cluster_contexts = await self.run_phase1_cluster_context()
            phase1_time = time.time() - phase1_start
            
            print(f"\n⏱️ Phase 1 completed in {phase1_time:.1f}s ({phase1_time/60:.2f} minutes)")
            
            # Phase 2: Generate cluster-specific prompts in parallel
            phase2_start = time.time()
            prompt_results = await self.run_phase2_prompt_generation_parallel(cluster_contexts)
            phase2_time = time.time() - phase2_start
            
            print(f"⏱️ Phase 2 completed in {phase2_time:.1f}s ({phase2_time/60:.2f} minutes)")
            
            # Save results
            save_start = time.time()
            final_results = await self.save_final_results(cluster_contexts, prompt_results)
            save_time = time.time() - save_start
            
            total_pipeline_time = time.time() - pipeline_start_time
            
            print(f"\n🎉 PIPELINE COMPLETED SUCCESSFULLY!")
            print(f"   📂 All results saved in: {self.output_dir}")
            print(f"   📄 Contexts: cluster_contexts.json")
            print(f"   📄 Prompts: cluster_prompts.json")
            print(f"\n⏱️ TIMING BREAKDOWN:")
            print(f"   Phase 1 (Context Extraction): {phase1_time:.1f}s ({phase1_time/total_pipeline_time*100:.1f}%)")
            print(f"   Phase 2 (Prompt Generation): {phase2_time:.1f}s ({phase2_time/total_pipeline_time*100:.1f}%)")
            print(f"   Saving Results: {save_time:.1f}s ({save_time/total_pipeline_time*100:.1f}%)")
            print(f"   Total Pipeline Time: {total_pipeline_time:.1f}s ({total_pipeline_time/60:.2f} minutes)")
            
            # Calculate efficiency metrics
            total_clusters = len(cluster_contexts)
            total_patterns = sum(len(patterns) for patterns in cluster_contexts.values())
            successful_prompts = len([r for r in prompt_results.values() if r['status'] == 'success'])
            
            print(f"\n📈 EFFICIENCY METRICS:")
            print(f"   Clusters per minute: {total_clusters/(total_pipeline_time/60):.1f}")
            print(f"   Patterns per minute: {total_patterns/(total_pipeline_time/60):.1f}")
            print(f"   Successful prompts per minute: {successful_prompts/(total_pipeline_time/60):.1f}")
            
            return final_results
            
        except Exception as e:
            print(f"❌ Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            raise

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
    
    print(f"✅ Environment variables validated")
    print(f"   🔗 API Base: {api_base}")
    print(f"   🔑 API Key: {'*' * (len(api_key) - 4) + api_key[-4:] if len(api_key) > 4 else '****'}")
    
    return True

async def main():
    """Main execution function with enhanced error handling and reporting."""
    print(f"🚀 STARTING PARALLEL CLUSTER PROMPT GENERATION")
    print(f"{'='*70}")
    
    # Validate environment
    if not validate_environment():
        print("💥 Environment validation failed. Please set API_BASE and API_KEY.")
        return None
    
    # Load configuration
    current_dir = os.path.dirname(__file__)
    config_path = os.path.join(current_dir, '../../config/data_config.yaml')
    config_path = os.path.abspath(config_path)
    
    try:
        config = load_config(config_path)
    except Exception as e:
        print(f"❌ Error loading configuration: {e}")
        return None
    
    print(f"\n🔧 Configuration loaded:")
    print(f"   📂 Output path: {config['paths']['output']}")
    print(f"   🗂️ Clustering folder: {config['parameters']['synthetic_generation']['clustering_folder_name']}")
    print(f"   🤖 Model: {config['parameters']['model']}")
    print(f"   🌡️ Temperature: {config['parameters']['temperature']}")
    
    try:
        # Initialize generator
        generator = ClusterPromptGenerator(config)
        
        # Run complete parallel pipeline
        results = await generator.generate_cluster_prompts_pipeline()
        
        # Final comprehensive summary
        cluster_prompts_data = results['cluster_prompts']
        cluster_contexts_data = results['cluster_contexts']
        
        successful_clusters = len([r for r in cluster_prompts_data['cluster_prompts'].values() if r['status'] == 'success'])
        total_clusters = len(cluster_prompts_data['cluster_prompts'])
        total_patterns = sum(len(patterns) for patterns in cluster_contexts_data['cluster_contexts'].values())
        
        print(f"\n📊 FINAL COMPREHENSIVE SUMMARY:")
        print(f"   🗂️ Total clusters processed: {total_clusters}")
        print(f"   📋 Total context patterns extracted: {total_patterns}")
        print(f"   ✅ Successful prompt optimizations: {successful_clusters}")
        print(f"   ❌ Failed prompt optimizations: {total_clusters - successful_clusters}")
        print(f"   📈 Overall success rate: {successful_clusters/total_clusters*100:.1f}%")
        print(f"   📁 Output directory: {generator.output_dir}")
        print(f"   📄 Results files: cluster_contexts.json, cluster_prompts.json")
        
        # Detailed cluster breakdown
        print(f"\n📊 CLUSTER BREAKDOWN:")
        patterns_per_cluster = [len(patterns) for patterns in cluster_contexts_data['cluster_contexts'].values()]
        if patterns_per_cluster:
            print(f"   Average patterns per cluster: {sum(patterns_per_cluster)/len(patterns_per_cluster):.1f}")
            print(f"   Max patterns in a cluster: {max(patterns_per_cluster)}")
            print(f"   Min patterns in a cluster: {min(patterns_per_cluster)}")
            print(f"   Clusters with no patterns: {patterns_per_cluster.count(0)}")
        
        return results
        
    except Exception as e:
        print(f"❌ Error during execution: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    import time
    
    main_start_time = time.time()
    
    print(f"⏰ Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    results = asyncio.run(main())
    
    main_end_time = time.time()
    total_execution_time = main_end_time - main_start_time
    
    print(f"\n{'='*70}")
    if results:
        print(f"🏁 PROCESS COMPLETED SUCCESSFULLY!")
        print(f"⏱️ Total execution time: {total_execution_time:.1f}s ({total_execution_time/60:.2f} minutes)")
        print(f"⏰ Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Calculate final efficiency
        if 'cluster_contexts' in results:
            total_clusters = len(results['cluster_contexts']['cluster_contexts'])
            print(f"🚀 Processing rate: {total_clusters/(total_execution_time/60):.1f} clusters per minute")
    else:
        print(f"💥 PROCESS FAILED!")
        print(f"⏱️ Failed after: {total_execution_time:.1f}s ({total_execution_time/60:.2f} minutes)")
        sys.exit(1)