import json
import numpy as np
import torch
import os
from pathlib import Path
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity
from typing import Dict, Any, List, Tuple
from dataclasses import dataclass
from collections import Counter
import sys

# Add path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.data_utils import load_config
from data.embeddings.embedding_storage import EntityEmbeddingStorage

@dataclass
class GroupingConfig:
    """Configuration for proximity grouping."""
    clustering_folder_name: str
    embeddings_folder_name: str
    initial_threshold: float = 0.95      # Start with high threshold
    expansion_step: float = 0.05         # Expand by 5% each time  
    max_group_size: int = 10             # Split groups larger than this
    max_expansions_for_singles: int = 8  # Keep expanding singles up to 8 times
    min_entities_to_stop_expansion: int = 1  # Stop when we find this many new entities

class GroupGenerator:
    """Generate proximity groups and save them in the clustering directory."""
    
    def __init__(self, config: GroupingConfig, clustering_base_dir: str):
        self.config = config
        self.clustering_base_dir = Path(clustering_base_dir)
        
        # Find the clustering directory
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
        
        # Create groups directory within clustering directory
        self.groups_dir = self.clustering_dir / "proximity_groups"
        self.groups_dir.mkdir(exist_ok=True)
        
        # Cluster-specific groups directory
        self.cluster_groups_dir = self.groups_dir / "by_cluster"
        self.cluster_groups_dir.mkdir(exist_ok=True)
        
        print(f"✅ Initialized Group Generator")
        print(f"   📂 Clustering directory: {self.clustering_dir.name}")
        print(f"   💾 Groups will be saved to: {self.groups_dir}")
        print(f"   🎯 Config: threshold {self.config.initial_threshold}, max_size {self.config.max_group_size}")

    def load_embeddings_and_storage(self, embeddings_base_dir: str):
        """Load embeddings from the specified folder."""
        embeddings_path = Path(embeddings_base_dir) / self.config.embeddings_folder_name
        if not embeddings_path.exists():
            raise ValueError(f"Embeddings folder not found: {embeddings_path}")
        
        print(f"📂 Loading embeddings from: {self.config.embeddings_folder_name}")
        
        # Initialize storage
        self.storage = EntityEmbeddingStorage(embeddings_base_dir)
        
        # Ensure correct embeddings folder
        if self.storage.embeddings_dir.name != self.config.embeddings_folder_name:
            self.storage.embeddings_dir = embeddings_path
            self.storage.entity_embeddings_dir = embeddings_path / "entity_embeddings"
            self.storage.explanation_embeddings_dir = embeddings_path / "explanation_embeddings"
            self.storage.tracking_dir = embeddings_path / "tracking"
            self.storage.metadata_path = embeddings_path / "embedding_metadata.json"
            self.storage._load_metadata()
            self.storage._load_master_index()
        
        # Load embeddings tensor
        self.embeddings_tensor = self.storage.get_all_embeddings()
        if self.embeddings_tensor is None:
            raise ValueError("Could not load explanation embeddings tensor")
        
        print(f"✅ Loaded embeddings tensor: {self.embeddings_tensor.shape}")

    def load_clustering_results(self) -> Dict:
        """Load clustering results."""
        results_dir = self.clustering_dir / "results"
        cluster_mapping_path = results_dir / "cluster_mapping.json"
        
        with open(cluster_mapping_path, 'r', encoding='utf-8') as f:
            cluster_mapping = json.load(f)
        
        print(f"✅ Loaded clustering results: {len([k for k in cluster_mapping.keys() if k != '-1'])} clusters")
        return cluster_mapping

    def compute_pairwise_similarities(self, entity_indices: List[int]) -> np.ndarray:
        """Compute pairwise cosine similarities for given entity indices."""
        selected_embeddings = self.embeddings_tensor[entity_indices]
        return cosine_similarity(selected_embeddings.numpy())

    def create_groups_with_threshold(self, cluster_entities: List[Dict],
                                   similarities: np.ndarray, threshold: float) -> List[List[int]]:
        """Create proximity groups with a specific threshold using connected components (iterative DFS)."""
        n = len(cluster_entities)
        
        # Create adjacency list based on threshold
        adjacency = {}
        edge_count = 0
        for i in range(n):
            adjacency[i] = []
            for j in range(n):
                if i != j and similarities[i, j] >= threshold:
                    adjacency[i].append(j)
                    if i < j:  # Count each edge only once
                        edge_count += 1

        # Find connected components using iterative DFS
        def iterative_dfs(start_node):
            """Iterative DFS to avoid recursion limits."""
            component = []
            stack = [start_node]
            visited_in_component = set()
            
            while stack:
                node = stack.pop()
                if node in visited_in_component:
                    continue
                visited_in_component.add(node)
                component.append(node)
                
                # Add unvisited neighbors to stack
                for neighbor in adjacency[node]:
                    if neighbor not in visited_in_component:
                        stack.append(neighbor)
            
            return component, visited_in_component

        # Find all connected components
        global_visited = set()
        components = []
        
        for i in range(n):
            if i not in global_visited:
                component, visited_in_component = iterative_dfs(i)
                components.append(component)
                global_visited.update(visited_in_component)

        print(f"      🔗 Found {len(components)} connected components with threshold {threshold}")
        print(f"      📊 Added {edge_count} edges above threshold")
        
        # Show component size distribution
        component_sizes = [len(comp) for comp in components]
        if component_sizes:
            print(f"      📈 Component sizes: min={min(component_sizes)}, max={max(component_sizes)}, avg={np.mean(component_sizes):.1f}")
            # Show size distribution for large components
            large_components = [size for size in component_sizes if size > self.config.max_group_size]
            if large_components:
                print(f"      ⚠️  Large components (>{self.config.max_group_size}): {len(large_components)} groups, sizes: {large_components}")
        
        return components

    def split_large_group(self, large_component: List[int], cluster_entities: List[Dict],
                         similarities: np.ndarray, base_threshold: float) -> List[List[int]]:
        """Split a large group into smaller groups by increasing threshold."""
        print(f"         📏 Splitting large group of {len(large_component)} entities")
        
        current_threshold = base_threshold
        
        # Phase 1: Try similarity-based splitting with progressively higher thresholds
        while current_threshold < 1.0:
            tighter_threshold = min(current_threshold + self.config.expansion_step, 1.0)
            
            # Create sub-adjacency for this component only
            sub_adjacency = {}
            for i, entity_idx in enumerate(large_component):
                sub_adjacency[i] = []
                for j, other_entity_idx in enumerate(large_component):
                    if i != j and similarities[entity_idx, other_entity_idx] >= tighter_threshold:
                        sub_adjacency[i].append(j)

            # Find sub-components using iterative DFS
            def iterative_sub_dfs(start_node):
                """Iterative DFS for sub-components."""
                component = []
                stack = [start_node]
                visited_in_component = set()
                
                while stack:
                    node = stack.pop()
                    if node in visited_in_component:
                        continue
                    visited_in_component.add(node)
                    component.append(node)
                    
                    # Add unvisited neighbors to stack
                    for neighbor in sub_adjacency[node]:
                        if neighbor not in visited_in_component:
                            stack.append(neighbor)
                
                return component, visited_in_component

            # Find all sub-components
            global_visited = set()
            sub_components = []
            
            for i in range(len(large_component)):
                if i not in global_visited:
                    component, visited_in_component = iterative_sub_dfs(i)
                    # Convert back to original indices
                    original_component = [large_component[idx] for idx in component]
                    sub_components.append(original_component)
                    global_visited.update(visited_in_component)

            # Check if this split is successful
            max_size = max(len(comp) for comp in sub_components) if sub_components else 0
            if max_size <= self.config.max_group_size and len(sub_components) > 1:
                print(f"            ✅ Successfully split using threshold {tighter_threshold:.3f} into {len(sub_components)} groups")
                # Verify all components are within size limit
                oversized = [len(comp) for comp in sub_components if len(comp) > self.config.max_group_size]
                if oversized:
                    print(f"            ⚠️ Warning: Still have oversized components: {oversized}")
                return sub_components
            
            # Update current threshold for next iteration
            current_threshold = tighter_threshold
            
            # Break if we've reached threshold 1.0
            if current_threshold >= 1.0:
                break

        # Phase 2: Force chunking with strict size enforcement
        print(f"            ⚠️ No similarity-based split found, enforcing chunks of max size {self.config.max_group_size}")
        
        chunks = []
        remaining_entities = large_component.copy()
        
        while remaining_entities:
            # Take up to max_group_size entities
            chunk_size = min(self.config.max_group_size, len(remaining_entities))
            chunk = remaining_entities[:chunk_size]
            chunks.append(chunk)
            remaining_entities = remaining_entities[chunk_size:]
        
        # Verify all chunks are within size limit
        chunk_sizes = [len(chunk) for chunk in chunks]
        oversized_chunks = [size for size in chunk_sizes if size > self.config.max_group_size]
        
        if oversized_chunks:
            print(f"            ❌ ERROR: Force chunking created oversized groups: {oversized_chunks}")
            # Additional safety: re-chunk any oversized chunks
            final_chunks = []
            for chunk in chunks:
                if len(chunk) <= self.config.max_group_size:
                    final_chunks.append(chunk)
                else:
                    # Re-chunk this oversized chunk
                    for i in range(0, len(chunk), self.config.max_group_size):
                        sub_chunk = chunk[i:i + self.config.max_group_size]
                        final_chunks.append(sub_chunk)
            chunks = final_chunks
        
        print(f"            ✅ Created {len(chunks)} chunks with sizes: {[len(c) for c in chunks]}")
        return chunks

    def expand_single_entities(self, single_components: List[List[int]], cluster_entities: List[Dict],
                              similarities: np.ndarray, base_threshold: float) -> Tuple[List[List[int]], List[List[int]], int]:
        """Try to expand single entities by lowering threshold progressively."""
        remaining_singles = []
        newly_formed_groups = []
        expanded_count = 0
        expansion_stats = {}
        
        print(f"      🔄 Expanding {len(single_components)} single entities")
        
        for single_component in single_components:
            single_idx = single_component[0]
            found_group = False
            
            # Try progressively lower thresholds
            for expansion_step in range(1, self.config.max_expansions_for_singles + 1):
                expanded_threshold = base_threshold - (expansion_step * self.config.expansion_step)
                if expanded_threshold <= 0.5:
                    break
                
                # Find entities similar to this single entity at the expanded threshold
                similar_entities = [single_idx]
                for other_idx in range(len(cluster_entities)):
                    if other_idx != single_idx and similarities[single_idx, other_idx] >= expanded_threshold:
                        similar_entities.append(other_idx)
                
                # If we found at least one more entity, create a group
                if len(similar_entities) >= (1 + self.config.min_entities_to_stop_expansion):
                    # Ensure the expanded group doesn't exceed max_group_size
                    if len(similar_entities) <= self.config.max_group_size:
                        newly_formed_groups.append(similar_entities)
                        expanded_count += 1
                        # Track expansion statistics
                        step_key = f'step_{expansion_step}'
                        expansion_stats[step_key] = expansion_stats.get(step_key, 0) + 1
                        found_group = True
                        break
                    else:
                        # If expanded group is too large, truncate it
                        truncated_group = similar_entities[:self.config.max_group_size]
                        newly_formed_groups.append(truncated_group)
                        expanded_count += 1
                        step_key = f'step_{expansion_step}_truncated'
                        expansion_stats[step_key] = expansion_stats.get(step_key, 0) + 1
                        found_group = True
                        print(f"         ⚠️ Truncated expanded group from {len(similar_entities)} to {len(truncated_group)} entities")
                        break
            
            if not found_group:
                remaining_singles.append(single_component)
        
        print(f"         ✅ Expanded {expanded_count} singles into groups")
        print(f"         📝 {len(remaining_singles)} remained single")
        if expansion_stats:
            print(f"         📊 Expansion distribution: {expansion_stats}")
        
        return newly_formed_groups, remaining_singles, expanded_count

    def create_final_group_objects(self, all_components: List[List[int]], cluster_entities: List[Dict],
                                  similarities: np.ndarray, cluster_id: str) -> List[Dict]:
        """Create final group objects with metadata."""
        groups = []
        
        for comp_idx, component in enumerate(all_components):
            # Verify component size constraint
            if len(component) > self.config.max_group_size:
                print(f"⚠️ WARNING: Group {comp_idx} in cluster {cluster_id} has size {len(component)} > {self.config.max_group_size}")
            
            # Include full entity information
            group_entities = []
            for idx in component:
                entity = cluster_entities[idx].copy()
                entity_info = {
                    'entity_name': entity.get('entity_name', ''),
                    'entity_explanation': entity.get('entity_explanation', ''),
                    'original_index': entity.get('original_index', idx),
                    'embedding_index': entity.get('embedding_index', idx)
                }
                group_entities.append(entity_info)

            # Calculate average similarity within group
            avg_similarity = 1.0
            if len(component) > 1:
                total_similarity = 0
                pair_count = 0
                for i in range(len(component)):
                    for j in range(i + 1, len(component)):
                        total_similarity += similarities[component[i], component[j]]
                        pair_count += 1
                avg_similarity = total_similarity / pair_count if pair_count > 0 else 0.0

            groups.append({
                'group_id': f"cluster_{cluster_id}_group_{comp_idx}",
                'entities': group_entities,
                'group_size': len(group_entities),
                'avg_similarity': float(avg_similarity),
                'is_single_entity': len(group_entities) == 1
            })

        return groups

    def analyze_group_sizes(self, processing_results: Dict[str, Any]):
        """Analyze and print group size distribution."""
        cluster_results = processing_results['cluster_results']
        
        # Collect all group sizes
        all_group_sizes = []
        oversized_groups = []
        
        for cluster_id, result in cluster_results.items():
            for group in result['groups']:
                group_size = group['group_size']
                all_group_sizes.append(group_size)
                if group_size > self.config.max_group_size:
                    oversized_groups.append({
                        'cluster_id': cluster_id,
                        'group_id': group['group_id'],
                        'size': group_size
                    })

        if not all_group_sizes:
            return

        # Calculate distribution
        size_distribution = Counter(all_group_sizes)
        max_size = max(all_group_sizes)
        
        print(f"\n📈 GROUP SIZE DISTRIBUTION:")
        print(f"   Total groups: {len(all_group_sizes)}")
        print(f"   Size range: {min(all_group_sizes)} to {max_size}")
        
        # Show distribution for each size
        for size in sorted(size_distribution.keys()):
            count = size_distribution[size]
            percentage = (count / len(all_group_sizes)) * 100
            warning = " ⚠️" if size > self.config.max_group_size else ""
            print(f"   Size {size}: {count} groups ({percentage:.1f}%){warning}")

        # Show constraint violations
        if oversized_groups:
            print(f"\n❌ CONSTRAINT VIOLATIONS:")
            print(f"   Groups exceeding max_group_size ({self.config.max_group_size}): {len(oversized_groups)}")
            for group in oversized_groups[:5]:  # Show first 5
                print(f"   - {group['group_id']}: size {group['size']}")
            if len(oversized_groups) > 5:
                print(f"   ... and {len(oversized_groups) - 5} more")
        else:
            print(f"\n✅ SIZE CONSTRAINT COMPLIANCE:")
            print(f"   All groups are within max_group_size limit ({self.config.max_group_size})")

        # Show summary statistics
        larger_than_half_max = len([s for s in all_group_sizes if s > self.config.max_group_size // 2])
        print(f"\n📊 SIZE ANALYSIS:")
        print(f"   Groups larger than {self.config.max_group_size // 2}: {larger_than_half_max}")
        print(f"   Largest group size: {max_size}")
        print(f"   Average group size: {np.mean(all_group_sizes):.2f}")

    def process_cluster(self, cluster_id: str, cluster_entities: List[Dict]) -> Dict[str, Any]:
        """Process a single cluster to create proximity groups."""
        if len(cluster_entities) < 2:
            # Create single-entity groups
            groups = []
            for i, entity in enumerate(cluster_entities):
                entity_info = {
                    'entity_name': entity.get('entity_name', ''),
                    'entity_explanation': entity.get('entity_explanation', ''),
                    'original_index': entity.get('original_index', i),
                    'embedding_index': entity.get('embedding_index', i)
                }
                groups.append({
                    'group_id': f"cluster_{cluster_id}_group_{i}",
                    'entities': [entity_info],
                    'group_size': 1,
                    'avg_similarity': 1.0,
                    'is_single_entity': True
                })
            
            return {
                'total_entities': len(cluster_entities),
                'groups': groups,
                'multi_groups': 0,
                'single_groups': len(groups),
                'large_groups_split': 0,
                'singles_expanded': 0
            }

        # Compute similarities for this cluster
        entity_indices = [entity['embedding_index'] for entity in cluster_entities]
        similarities = self.compute_pairwise_similarities(entity_indices)
        
        print(f"   📊 Cluster {cluster_id}: Computing similarities for {len(cluster_entities)} entities")

        # Step 1: Create initial groups with base threshold
        initial_components = self.create_groups_with_threshold(cluster_entities, similarities, self.config.initial_threshold)
        print(f"      📍 Step 1: {len(initial_components)} initial components at threshold {self.config.initial_threshold}")
        
        # Count initial multi vs single
        initial_multi = len([comp for comp in initial_components if len(comp) > 1])
        initial_single = len([comp for comp in initial_components if len(comp) == 1])
        print(f"         → {initial_multi} multi-entity, {initial_single} single-entity components")

        # Step 2: Split large groups
        final_components = []
        large_groups_split = 0
        
        for component in initial_components:
            if len(component) > self.config.max_group_size:
                sub_components = self.split_large_group(component, cluster_entities, similarities, self.config.initial_threshold)
                final_components.extend(sub_components)
                large_groups_split += 1
            else:
                final_components.append(component)
        
        if large_groups_split > 0:
            print(f"      📍 Step 2: Split {large_groups_split} large groups")

        # Step 3: Expand single entities
        multi_components = [comp for comp in final_components if len(comp) > 1]
        single_components = [comp for comp in final_components if len(comp) == 1]
        
        print(f"      📍 Step 3: Expanding {len(single_components)} single entities")
        
        if single_components:
            newly_formed_groups, remaining_singles, singles_expanded = self.expand_single_entities(
                single_components, cluster_entities, similarities, self.config.initial_threshold
            )
            multi_components.extend(newly_formed_groups)
            final_components = multi_components + remaining_singles
        else:
            singles_expanded = 0

        # Step 4: Create final group objects
        final_groups = self.create_final_group_objects(final_components, cluster_entities, similarities, cluster_id)

        # Final counts
        final_multi = len([g for g in final_groups if not g['is_single_entity']])
        final_single = len([g for g in final_groups if g['is_single_entity']])
        
        print(f"      ✅ Final: {len(final_groups)} groups ({final_multi} multi, {final_single} single)")

        return {
            'total_entities': len(cluster_entities),
            'groups': final_groups,
            'multi_groups': final_multi,
            'single_groups': final_single,
            'large_groups_split': large_groups_split,
            'singles_expanded': singles_expanded
        }

    def process_all_clusters(self, cluster_mapping: Dict) -> Dict[str, Any]:
        """Process all clusters to create proximity groups."""
        print(f"\n🚀 Processing all clusters to create proximity groups")
        
        all_results = {}
        overall_stats = {
            'total_clusters': 0,
            'total_entities': 0,
            'total_groups': 0,
            'total_multi_groups': 0,
            'total_single_groups': 0,
            'total_large_groups_split': 0,
            'total_singles_expanded': 0
        }

        # Process each cluster (skip noise cluster)
        valid_clusters = [(k, v) for k, v in cluster_mapping.items() if k != '-1']
        
        for cluster_id, cluster_entities in valid_clusters:
            result = self.process_cluster(cluster_id, cluster_entities)
            all_results[cluster_id] = result
            
            # Update overall stats
            overall_stats['total_clusters'] += 1
            overall_stats['total_entities'] += result['total_entities']
            overall_stats['total_groups'] += len(result['groups'])
            overall_stats['total_multi_groups'] += result['multi_groups']
            overall_stats['total_single_groups'] += result['single_groups']
            overall_stats['total_large_groups_split'] += result['large_groups_split']
            overall_stats['total_singles_expanded'] += result['singles_expanded']

        return {
            'cluster_results': all_results,
            'overall_stats': overall_stats
        }

    def save_results(self, processing_results: Dict[str, Any]):
        """Save the proximity groups."""
        cluster_results = processing_results['cluster_results']
        overall_stats = processing_results['overall_stats']

        # Save individual cluster files
        for cluster_id, result in cluster_results.items():
            cluster_file = self.cluster_groups_dir / f"cluster_{cluster_id}_groups.json"
            cluster_data = {
                'cluster_id': cluster_id,
                'total_entities': result['total_entities'],
                'groups': result['groups'],
                'stats': {
                    'total_groups': len(result['groups']),
                    'multi_groups': result['multi_groups'],
                    'single_groups': result['single_groups'],
                    'large_groups_split': result['large_groups_split'],
                    'singles_expanded': result['singles_expanded']
                }
            }
            
            with open(cluster_file, 'w', encoding='utf-8') as f:
                json.dump(cluster_data, f, indent=2, ensure_ascii=False)

        # Save consolidated groups
        all_groups = []
        for result in cluster_results.values():
            all_groups.extend(result['groups'])

        consolidated_file = self.groups_dir / "all_proximity_groups.json"
        consolidated_data = {
            'total_groups': len(all_groups),
            'groups': all_groups,
            'overall_stats': overall_stats
        }
        
        with open(consolidated_file, 'w', encoding='utf-8') as f:
            json.dump(consolidated_data, f, indent=2, ensure_ascii=False)

        # Save summary
        summary_file = self.groups_dir / "groups_summary.json"
        summary_data = {
            'created_at': datetime.now().isoformat(),
            'config': {
                'initial_threshold': self.config.initial_threshold,
                'expansion_step': self.config.expansion_step,
                'max_group_size': self.config.max_group_size,
                'max_expansions_for_singles': self.config.max_expansions_for_singles
            },
            'overall_stats': overall_stats,
            'cluster_stats': {
                cluster_id: {
                    'entities': result['total_entities'],
                    'groups': len(result['groups']),
                    'multi_groups': result['multi_groups'],
                    'single_groups': result['single_groups']
                }
                for cluster_id, result in cluster_results.items()
            }
        }
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)

        print(f"💾 Saved all groups to: {self.groups_dir}")

    def generate_groups(self, embeddings_base_dir: str):
        """Main method to generate all proximity groups."""
        print(f"🚀 Starting proximity group generation")
        
        # Load embeddings
        self.load_embeddings_and_storage(embeddings_base_dir)
        
        # Load clustering results
        cluster_mapping = self.load_clustering_results()
        
        # Process all clusters
        processing_results = self.process_all_clusters(cluster_mapping)
        
        # Save results
        self.save_results(processing_results)
        
        # Add group size analysis
        self.analyze_group_sizes(processing_results)
        
        # Print final summary
        stats = processing_results['overall_stats']
        multi_ratio = (stats['total_multi_groups'] / stats['total_groups'] * 100) if stats['total_groups'] > 0 else 0
        
        print(f"\n📊 FINAL RESULTS:")
        print(f"   Total entities processed: {stats['total_entities']}")
        print(f"   Total groups created: {stats['total_groups']}")
        print(f"   Multi-entity groups: {stats['total_multi_groups']} ({multi_ratio:.1f}%)")
        print(f"   Single-entity groups: {stats['total_single_groups']}")
        print(f"   Large groups split: {stats['total_large_groups_split']}")
        print(f"   Singles expanded: {stats['total_singles_expanded']}")
        
        return processing_results

def main():
    """Main execution function."""
    # Load configuration
    current_dir = os.path.dirname(__file__)
    config_path = os.path.join(current_dir, '../../config/data_config.yaml')
    config_path = os.path.abspath(config_path)
    config = load_config(config_path)
    
    # Extract parameters
    synthetic_params = config['parameters'].get('synthetic_generation', {})
    clustering_params = config['parameters'].get('clustering', {})
    
    # Create configuration
    grouping_config = GroupingConfig(
        clustering_folder_name=synthetic_params.get('clustering_folder_name', 'cluster_20250804_162719'),
        embeddings_folder_name=clustering_params.get('embeddings_folder_name', 'embeddings_20250803_152101'),
        initial_threshold=synthetic_params.get('threshold', 0.75),
        expansion_step=synthetic_params.get('expansion_step', 0.01),
        max_group_size=synthetic_params.get('max_group_size', 10),
        max_expansions_for_singles=synthetic_params.get('max_expansions_for_singles', 10),
        min_entities_to_stop_expansion=synthetic_params.get('min_entities_to_stop_expansion', 1)
    )
    
    # Set up paths
    output_dir = config['paths']['output']
    clustering_base_dir = output_dir
    embeddings_base_dir = os.path.join(output_dir, "embeddings")
    
    try:
        # Initialize generator
        generator = GroupGenerator(grouping_config, clustering_base_dir)
        
        # Generate groups
        results = generator.generate_groups(embeddings_base_dir)
        
        print(f"\n✅ Group generation completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during group generation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()