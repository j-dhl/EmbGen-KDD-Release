"""
Simple Pipeline Runner with Checkpoint Support
Executes the complete workflow in sequence with resume capability:
1. Entity Extraction & Validation → output_folder/
2. Embeddings Generation → output_folder/embeddings/
3. Clustering → output_folder/cluster/
4. Proximity Grouping → clustering_folder/proximity_groups/
5. Proximity Q&A Generation → EmbGen folder with built-in checkpoints
All outputs saved in timestamped folder: output_{timestamp}
Checkpoints saved in the same output folder for resume capability.
"""
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
import json
import yaml
import asyncio
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Tuple

class Pipeline:
    def __init__(self, config_path: str, api_key: str, api_base: str):
        """Initialize with config and API credentials."""
        self.config_path = Path(config_path)
        self.config = self._load_config()
        self.api_key = api_key
        self.api_base = api_base
        
        # Initialize checkpoint system
        self._initialize_or_resume()
        
        print(f"🚀 Pipeline Runner with Checkpoint Support")
        print(f"📂 Output directory: {self.output_dir}")
        print(f"💾 Checkpoint file: {self.checkpoint_path}")

    def _initialize_or_resume(self):
        """Initialize new run or resume from existing checkpoint."""
        # Look for existing checkpoints in output directory
        base_output_dir = Path(self.config['paths']['output'])
        existing_outputs = list(base_output_dir.glob("output_*"))
        checkpoint_found = False
        
        # Check for existing checkpoints
        for output_dir in sorted(existing_outputs, reverse=True):  # Latest first
            potential_checkpoint = output_dir / "pipeline_checkpoint.json"
            if potential_checkpoint.exists():
                try:
                    with open(potential_checkpoint, 'r') as f:
                        checkpoint_data = json.load(f)
                    
                    # Check if pipeline is incomplete
                    completion_status = checkpoint_data.get('completion_status', {})
                    if not all(completion_status.values()):
                        self._show_checkpoint_status(checkpoint_data, output_dir)
                        
                        # Ask user if they want to resume
                        user_input = input(f"\n🤔 Resume from checkpoint? (y/n): ").lower().strip()
                        if user_input == 'y':
                            # Resume from checkpoint
                            self.output_dir = output_dir
                            self.checkpoint_path = potential_checkpoint
                            self.config['paths']['output'] = str(self.output_dir)
                            
                            # Load generated folder names from checkpoint
                            generated_folders = checkpoint_data.get('generated_folders', {})
                            self._update_config_from_checkpoint(generated_folders)
                            checkpoint_found = True
                            print(f"♻️ Resuming from checkpoint")
                            break
                        else:
                            # User chose not to resume - clear checkpoint and start fresh
                            potential_checkpoint.unlink()
                            print(f"🗑️ Cleared old checkpoint, starting fresh")
                            break
                            
                except Exception as e:
                    print(f"⚠️ Error reading checkpoint {potential_checkpoint}: {e}")
                    continue
        
        if not checkpoint_found:
            # Create new timestamped output folder
            self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.output_dir = Path(self.config['paths']['output']) / f"output_{self.timestamp}"
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.checkpoint_path = self.output_dir / "pipeline_checkpoint.json"
            
            # Save original config to output folder
            saved_config_path = self.output_dir / "original_config.yaml"
            with open(saved_config_path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False, indent=2)
            
            # Update config with new output path
            self.config['paths']['output'] = str(self.output_dir)
            
            # Initialize checkpoint
            self._save_checkpoint({
                'entigraph_extraction': False,
                'entigraph_validation': False,
                'embeddings': False,
                'clustering': False,
                'proximity_grouping': False,
                'proximity_generation': False,
                'cluster_context': False,          
                'prompt_generation': False,
                'training_dataset': False 
            }, {})
            
            print(f"🆕 Created new pipeline run")
            print(f"💾 Original config saved: {saved_config_path}")

    def _show_checkpoint_status(self, checkpoint_data: Dict, output_dir: Path):
        """Show checkpoint status to user."""
        print(f"🔍 Found incomplete pipeline checkpoint:")
        print(f"   📂 Directory: {output_dir.name}")
        print(f"   📅 Created: {checkpoint_data.get('created_at', 'Unknown')}")
        
        # Show completion status
        completion_status = checkpoint_data.get('completion_status', {})
        for step, completed in completion_status.items():
            status = "✅" if completed else "❌"
            step_name = step.replace('_', ' ').title()
            print(f"   {status} {step_name}")

    def _update_config_from_checkpoint(self, generated_folders: Dict[str, str]):
        """Update config with generated folder names from checkpoint."""
        if 'embeddings_folder' in generated_folders:
            if 'clustering' not in self.config['parameters']:
                self.config['parameters']['clustering'] = {}
            self.config['parameters']['clustering']['embeddings_folder_name'] = generated_folders['embeddings_folder']
        
        if 'cluster_folder' in generated_folders:
            if 'synthetic_generation' not in self.config['parameters']:
                self.config['parameters']['synthetic_generation'] = {}
            self.config['parameters']['synthetic_generation']['clustering_folder_name'] = generated_folders['cluster_folder']

    def _load_config(self) -> Dict[str, Any]:
        """Load YAML config."""
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)

    def _save_checkpoint(self, completion_status: Dict[str, bool], generated_folders: Dict[str, str]):
        """Save checkpoint with current progress."""
        checkpoint_data = {
            'created_at': datetime.now().isoformat(),
            'pipeline_output_dir': str(self.output_dir),
            'original_config_path': str(self.config_path),
            'completion_status': completion_status,
            'generated_folders': generated_folders,
            'current_config': self.config
        }
        
        with open(self.checkpoint_path, 'w', encoding='utf-8') as f:
            json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)
        
        completed_steps = sum(completion_status.values())
        total_steps = len(completion_status)
        print(f"💾 Checkpoint saved: {completed_steps}/{total_steps} steps completed")

    def _load_checkpoint(self) -> Tuple[Dict[str, bool], Dict[str, str]]:
        """Load checkpoint data."""
        if not self.checkpoint_path.exists():
            return {}, {}
        
        try:
            with open(self.checkpoint_path, 'r', encoding='utf-8') as f:
                checkpoint_data = json.load(f)
            
            completion_status = checkpoint_data.get('completion_status', {})
            generated_folders = checkpoint_data.get('generated_folders', {})
            return completion_status, generated_folders
        except Exception as e:
            print(f"⚠️ Error loading checkpoint: {e}")
            return {}, {}

    def _update_config(self, updates: Dict[str, Any]):
        """Update config with new values."""
        for key_path, value in updates.items():
            keys = key_path.split('.')
            config_section = self.config
            for key in keys[:-1]:
                if key not in config_section:
                    config_section[key] = {}
                config_section = config_section[key]
            config_section[keys[-1]] = value
        print(f"📝 Config updated: {updates}")

    def _run_entity_extraction(self):
        """Run only entity extraction part."""
        try:
            # Add current directory to path for imports
            sys.path.insert(0, str(Path(__file__).parent))
            from data.entigraph.entity_extraction import EntiGraph
            
            # Get parameters from config
            entity_params = self.config['parameters'].get('entity_processing', {})
            extraction_params = entity_params.get('extraction', {})
            dataset_name = self.config['paths']['dataset_name']
            
            print("🔄 Running entity extraction...")
            print(f"🔧 Extraction Configuration:")
            print(f"   Max retries: {extraction_params.get('max_retries', 50)}")
            print(f"   Rate limit: {extraction_params.get('rate_limit_per_second', 5)} req/sec")
            print(f"   Timeout: {extraction_params.get('processing_timeout', 90.0)}s")
            print(f"   Temperature: {self.config['parameters'].get('temperature', 0.001)}")
            
            extractor = EntiGraph(
                api_base=self.api_base,
                api_key=self.api_key,
                model=self.config['parameters'].get('model', 'gpt-4o-mini'),
                max_retries=extraction_params.get('max_retries', 50),
                temperature=self.config['parameters'].get('temperature', 0.001),
                rate_limit_per_second=extraction_params.get('rate_limit_per_second', 5),
                processing_timeout=extraction_params.get('processing_timeout', 90.0),
                max_concurrent=extraction_params.get('max_concurrent', 1)
            )
        
            # Process files
            input_file = os.path.join(
                self.config['paths']['input'],
                "json",
                dataset_name,
                f"{dataset_name}.json"
            )
            output_file = os.path.join(
                self.config['paths']['output'],
                dataset_name,
                "entigraph.json"
            )
            
            print(f"📂 Input: {input_file}")
            print(f"📂 Output: {output_file}")
            
            extractor.process_json_file(input_file, output_file)
            print("✅ Entity extraction completed")
            return True
            
        except Exception as e:
            print(f"❌ Entity extraction failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _run_entity_validation(self):
        """Run only entity validation part."""
        try:
            from data.entigraph.entity_validation import EntityValidator
            
            # Get parameters from config
            entity_params = self.config['parameters'].get('entity_processing', {})
            validation_params = entity_params.get('validation', {})
            dataset_name = self.config['paths']['dataset_name']
            
            print("🔄 Running entity validation...")
            print(f"🔧 Validation Configuration:")
            print(f"   Max concurrent: {validation_params.get('max_concurrent', 5)}")
            print(f"   Max retries: {validation_params.get('max_retries', 50)}")
            print(f"   Rate limit: {validation_params.get('rate_limit_per_second', 5)} req/sec")
            print(f"   Timeout: {validation_params.get('processing_timeout', 90.0)}s")
            print(f"   Similarity threshold: {validation_params.get('similarity_threshold', 0.85)}")
            print(f"   Temperature: {self.config['parameters'].get('temperature', 0.3)}")
            
            validator = EntityValidator(
                api_base=self.api_base,
                api_key=self.api_key,
                model=self.config['parameters'].get('model', 'gpt-4o-mini'),
                max_concurrent=validation_params.get('max_concurrent', 5),
                max_retries=validation_params.get('max_retries', 50),
                temperature=self.config['parameters'].get('temperature', 0.3),
                rate_limit_per_second=validation_params.get('rate_limit_per_second', 5),
                processing_timeout=validation_params.get('processing_timeout', 90.0),
                similarity_threshold=validation_params.get('similarity_threshold', 0.85)
            )
        
            # Load extracted entities
            output_file = os.path.join(
                self.config['paths']['output'],
                dataset_name,
                "entigraph.json"
            )
            
            with open(output_file, "r") as f:
                entities_data = json.load(f)
            
            # Validate and clean
            cleaned_output = os.path.join(
                self.config['paths']['output'],
                dataset_name,
                "entigraph_cleaned.json"
            )
            analysis_output = os.path.join(
                self.config['paths']['output'],
                "intermediate",
                dataset_name,
                "entigraph_validation.json"
            )
            
            asyncio.run(validator.validate_and_clean_entities(
                entities_data,
                output_path=cleaned_output,
                analysis_path=analysis_output
            ))
            print("✅ Entity validation completed")
            return True
            
        except Exception as e:
            print(f"❌ Entity validation failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    def run_embeddings(self):
        """Run embeddings generation."""
        from data.embeddings.embedding_generator import EntityEmbeddingGenerator, EntityEmbeddingConfig
        import torch
        
        # Get embedding parameters
        embedding_params = self.config['parameters']['embeddings_model']
        dataset_name = self.config['paths']['dataset_name']
        
        # Create config
        embedding_config = EntityEmbeddingConfig(
            model_path=embedding_params['model_path'],
            save_dir=os.path.join(self.config['paths']['output'], "embeddings"),
            batch_size=embedding_params.get('batch_size', 32),
            max_length=embedding_params.get('max_length', 512),
            use_amp=embedding_params.get('use_amp', True),
            normalize_embeddings=embedding_params.get('normalize_embeddings', True),
            pin_memory=embedding_params.get('pin_memory', True),
            device="cuda" if torch.cuda.is_available() else "cpu"
        )
        
        # Initialize generator
        generator = EntityEmbeddingGenerator(embedding_config)
        
        # Load entity data
        entity_data_path = os.path.join(
            self.config['paths']['output'],
            dataset_name,
            "entigraph_cleaned.json"
        )
        entities = generator.load_entity_data(entity_data_path)
        
        # Generate embeddings
        results = generator.generate_and_save_embeddings(
            entities=entities,
            embedding_set_name="cleaned_entities"
        )
        
        # Extract embeddings folder name for next step
        # FIXED: Use 'embeddings' key instead of 'entity_embeddings'
        embeddings_folder = Path(results['embeddings']).parent.parent.name
        
        # Update config
        self._update_config({
            'parameters.clustering.embeddings_folder_name': embeddings_folder
        })
        
        print(f"✅ Embeddings generation completed")
        print(f"📁 Generated folder: {embeddings_folder}")
        return embeddings_folder
        
    def run_clustering(self):
        """Run clustering."""
        # print(f"\n{'='*60}")
        # print(f"🗂️ STEP 3: CLUSTERING")
        # print(f"{'='*60}")
        
        from data.clustering.cluster import EmbeddingClusterer, ClusteringConfig
        
        # Extract clustering configuration
        clustering_yaml = self.config['parameters'].get('clustering', {})
        
        # Create clustering config
        clustering_config = ClusteringConfig(
            embeddings_folder_name=clustering_yaml.get('embeddings_folder_name'),
            use_embeddings_type=clustering_yaml.get('use_embeddings_type', 'explanation'),
            umap_n_neighbors=clustering_yaml.get('umap', {}).get('n_neighbors', 15),
            umap_n_components=clustering_yaml.get('umap', {}).get('n_components', 50),
            umap_min_dist=clustering_yaml.get('umap', {}).get('min_dist', 0.1),
            umap_metric=clustering_yaml.get('umap', {}).get('metric', 'cosine'),
            umap_random_state=clustering_yaml.get('umap', {}).get('random_state', 42),
            clustering_method=clustering_yaml.get('clustering_method', 'hdbscan'),
            hdbscan_min_cluster_size=clustering_yaml.get('hdbscan', {}).get('min_cluster_size', 5),
            hdbscan_min_samples=clustering_yaml.get('hdbscan', {}).get('min_samples', 3),
            hdbscan_metric=clustering_yaml.get('hdbscan', {}).get('metric', 'euclidean'),
            hdbscan_cluster_selection_epsilon=clustering_yaml.get('hdbscan', {}).get('cluster_selection_epsilon', 0.0),
            fixed_n_clusters=clustering_yaml.get('kmeans', {}).get('fixed_n_clusters', False),
            kmeans_n_clusters=clustering_yaml.get('kmeans', {}).get('n_clusters', 20),
            min_n_clusters=clustering_yaml.get('kmeans', {}).get('min_n_clusters', 5),
            max_n_clusters=clustering_yaml.get('kmeans', {}).get('max_n_clusters', 50),
            kmeans_selection_method=clustering_yaml.get('kmeans', {}).get('selection_method', 'silhouette'),
            kmeans_max_tests=clustering_yaml.get('kmeans', {}).get('max_tests', 20),
            kmeans_random_state=clustering_yaml.get('kmeans', {}).get('random_state', 42),
            kmeans_init=clustering_yaml.get('kmeans', {}).get('init', 'k-means++'),
            kmeans_max_iter=clustering_yaml.get('kmeans', {}).get('max_iter', 100),
            gmm_min_components=clustering_yaml.get('gmm', {}).get('min_components', 5),
            gmm_max_components=clustering_yaml.get('gmm', {}).get('max_components', 50),
            gmm_covariance_type=clustering_yaml.get('gmm', {}).get('covariance_type', 'full'),
            gmm_random_state=clustering_yaml.get('gmm', {}).get('random_state', 42),
            spectral_min_clusters=clustering_yaml.get('spectral', {}).get('min_clusters', 5),
            spectral_max_clusters=clustering_yaml.get('spectral', {}).get('max_clusters', 50),
            spectral_affinity=clustering_yaml.get('spectral', {}).get('affinity', 'rbf'),
            spectral_selection_method=clustering_yaml.get('spectral', {}).get('selection_method', 'silhouette'),
            spectral_random_state=clustering_yaml.get('spectral', {}).get('random_state', 42),
            use_standardization=clustering_yaml.get('use_standardization', False),
            save_visualizations=clustering_yaml.get('save_visualizations', True),
            max_entities_for_viz=clustering_yaml.get('max_entities_for_viz', 5000)
        )
        
        # Initialize clusterer
        clusterer = EmbeddingClusterer(clustering_config, self.config['paths']['output'])
        
        # Run clustering
        storage_base_dir = os.path.join(self.config['paths']['output'], "embeddings")
        results = clusterer.cluster_embeddings(storage_base_dir)
        
        # Extract cluster folder name
        cluster_folder = clusterer.cluster_dir.name
        
        # Update config
        self._update_config({
            'parameters.synthetic_generation.clustering_folder_name': cluster_folder
        })
        
        print(f"✅ Clustering completed")
        print(f"📁 Generated folder: {cluster_folder}")
        
        return cluster_folder

    def run_proximity_grouping(self):
        """Run proximity grouping."""
        # print(f"\n{'='*60}")
        # print(f"🔗 STEP 4: PROXIMITY GROUPING")
        # print(f"{'='*60}")
        
        from data.embgen.proximity_grouper import GroupGenerator, GroupingConfig
        
        # Extract parameters
        synthetic_params = self.config['parameters'].get('synthetic_generation', {})
        clustering_params = self.config['parameters'].get('clustering', {})
        
        # Create grouping config
        grouping_config = GroupingConfig(
            clustering_folder_name=synthetic_params.get('clustering_folder_name'),
            embeddings_folder_name=clustering_params.get('embeddings_folder_name'),
            initial_threshold=synthetic_params.get('threshold', 0.75),
            expansion_step=synthetic_params.get('expansion_step', 0.01),
            max_group_size=synthetic_params.get('max_group_size', 10),
            max_expansions_for_singles=synthetic_params.get('max_expansions_for_singles', 10),
            min_entities_to_stop_expansion=synthetic_params.get('min_entities_to_stop_expansion', 1)
        )
        
        # Initialize generator
        generator = GroupGenerator(grouping_config, self.config['paths']['output'])
        
        # Generate groups
        embeddings_base_dir = os.path.join(self.config['paths']['output'], "embeddings")
        results = generator.generate_groups(embeddings_base_dir)
        
        print(f"✅ Proximity grouping completed")

    def run_proximity_generation(self):
        """Run complete Q&A generation (proximity, variety, and diversity) with built-in checkpoints."""
        try:
            print("🔄 Running complete Q&A generation with all three phases...")
            
            # Import required modules
            sys.path.insert(0, str(Path(__file__).parent.parent / "data" / "embgen"))
            from proximity_generator import (
                QAGenerationConfig,
                QAGenerator,
                MasterCheckpointManager,
                calculate_qa_targets,
                validate_environment
            )
            
            if not validate_environment():
                print("❌ Environment validation failed")
                return False
            
            # Get parameters from config
            synthetic_params = self.config['parameters'].get('synthetic_generation', {})
            proximity_params = synthetic_params.get('proximity_generation', {})
            variety_params = synthetic_params.get('variety_generation', {})
            
            print(f"🔧 Complete Q&A Generation Configuration:")
            print(f"   📊 Ratios - Proximity: {synthetic_params.get('proximity', 0.6)}, "
                  f"Variety: {synthetic_params.get('variety', 0.3)}, "
                  f"Diversity: {synthetic_params.get('diversity', 0.1)}")
            print(f"   📂 Clustering folder: {synthetic_params.get('clustering_folder_name')}")
            print(f"   🤖 Model: {self.config['parameters'].get('model', 'gpt-4o-mini')}")
            print(f"   🌡️ Temperature: {self.config['parameters'].get('temperature', 0.001)}")
            print(f"   🔄 Max concurrent: {synthetic_params.get('max_concurrent', 20)}")
            print(f"   ⚡ Rate limit: {synthetic_params.get('rate_limit_per_second', 3)} req/sec")
            print(f"   ⏱️ Timeout: {synthetic_params.get('processing_timeout', 90.0)}s")
            print(f"   📂 Output directory: {self.config['paths']['output']}")
            
            # Check for existing EmbGen checkpoints and handle them properly
            embgen_base_dir = Path(self.config['paths']['output']) / "EmbGen"
            existing_embgen_dir = None
            should_resume_embgen = False
            
            if embgen_base_dir.exists():
                # Look for existing EmbGen directories with checkpoints
                for existing_dir in sorted(embgen_base_dir.glob("EmbGen_*"), reverse=True):
                    master_checkpoint = existing_dir / "master_checkpoint.json"
                    proximity_checkpoint = existing_dir / "proximity" / "qa_generation_checkpoint.json"
                    variety_checkpoint = existing_dir / "variety" / "variety_checkpoint.json"
                    diversity_checkpoint = existing_dir / "diversity" / "diversity_checkpoint.json"
                    
                    if (master_checkpoint.exists() or proximity_checkpoint.exists() or
                        variety_checkpoint.exists() or diversity_checkpoint.exists()):
                        existing_embgen_dir = existing_dir
                        print(f"🔍 Found existing EmbGen checkpoint in: {existing_embgen_dir.name}")
                        
                        # Show detailed checkpoint status
                        self._show_embgen_checkpoint_status(existing_embgen_dir)
                        
                        # Ask user if they want to resume
                        user_input = input(f"\n🤔 Resume from EmbGen checkpoint? (y/n): ").lower().strip()
                        if user_input == 'y':
                            should_resume_embgen = True
                            print(f"♻️ Will resume from: {existing_embgen_dir.name}")
                        else:
                            print(f"🆕 Starting fresh Q&A generation")
                            # Ask if they want to clear old checkpoint
                            clear_input = input(f"🗑️ Clear existing EmbGen checkpoint? (y/n): ").lower().strip()
                            if clear_input == 'y':
                                import shutil
                                shutil.rmtree(existing_embgen_dir)
                                print(f"🗑️ Cleared existing EmbGen checkpoint directory")
                        break
            
            # Create configuration for all phases
            qa_config = QAGenerationConfig(
                clustering_folder_name=synthetic_params.get('clustering_folder_name'),
                model=self.config['parameters'].get('model', 'gpt-4o-mini'),
                temperature=self.config['parameters'].get('temperature', 0.001),
                max_concurrent=synthetic_params.get('max_concurrent', 20),
                rate_limit_per_second=synthetic_params.get('rate_limit_per_second', 3),
                processing_timeout=synthetic_params.get('processing_timeout', 90.0),
                max_groups_to_process=proximity_params.get('max_groups_to_process', None),
                prioritize_multi_entity=proximity_params.get('prioritize_multi_entity', True),
                max_retries=synthetic_params.get('max_retries', 3),
                retry_delay=synthetic_params.get('retry_delay', 1.0),
                checkpoint_path=None,
                checkpoint_interval=synthetic_params.get('checkpoint_interval', 50),
                proximity=synthetic_params.get('proximity', 0.6),
                variety=synthetic_params.get('variety', 0.3),
                diversity=synthetic_params.get('diversity', 0.1)
            )
            
            # Validate and normalize ratios
            total_ratio = qa_config.proximity + qa_config.variety + qa_config.diversity
            if abs(total_ratio - 1.0) > 0.001:
                print(f"📊 Normalizing ratios from {total_ratio} to 1.0")
                qa_config.proximity = qa_config.proximity / total_ratio
                qa_config.variety = qa_config.variety / total_ratio
                qa_config.diversity = qa_config.diversity / total_ratio
                print(f"   Normalized - Proximity: {qa_config.proximity:.3f}, "
                      f"Variety: {qa_config.variety:.3f}, Diversity: {qa_config.diversity:.3f}")
            
            # Initialize the main generator
            clustering_base_dir = self.config['paths']['output']
            qa_generator = QAGenerator(qa_config, clustering_base_dir)
            
            # FORCE it to use the existing directory if we're resuming
            if should_resume_embgen and existing_embgen_dir and existing_embgen_dir.exists():
                print(f"🔧 Forcing QAGenerator to use existing directory: {existing_embgen_dir.name}")
                # Override the automatically created directory
                qa_generator.embgen_root = existing_embgen_dir
                qa_generator.embgen_dir = existing_embgen_dir / "proximity"
                qa_generator.qa_dir = qa_generator.embgen_dir / "qa_generated"
                qa_generator.cluster_qa_dir = qa_generator.qa_dir / "by_cluster"
                qa_generator.analysis_dir = qa_generator.qa_dir / "analysis"
                
                # Update checkpoint paths
                qa_generator.config.checkpoint_path = str(qa_generator.embgen_dir / "qa_generation_checkpoint.json")
                qa_generator.master_checkpoint_path = str(qa_generator.embgen_root / "master_checkpoint.json")
                qa_generator.master_checkpoint_manager = MasterCheckpointManager(qa_generator.master_checkpoint_path)
                
                # Ensure directories exist
                qa_generator.embgen_dir.mkdir(exist_ok=True)
                qa_generator.qa_dir.mkdir(exist_ok=True)
                qa_generator.cluster_qa_dir.mkdir(exist_ok=True)
                qa_generator.analysis_dir.mkdir(exist_ok=True)
                
                print(f"✅ Updated QAGenerator paths:")
                print(f"   📂 EmbGen root: {qa_generator.embgen_root.name}")
                print(f"   💾 Proximity checkpoint: {qa_generator.config.checkpoint_path}")
                print(f"   💾 Master checkpoint: {qa_generator.master_checkpoint_path}")
            
            print(f"📂 EmbGen directory: {qa_generator.embgen_root.name}")
            print(f"💾 Master checkpoint: {qa_generator.master_checkpoint_path}")
            
            # Load master checkpoint to see current status
            master_checkpoint, has_master_checkpoint = qa_generator.master_checkpoint_manager.load_checkpoint()
            
            if has_master_checkpoint:
                print(f"📋 Master checkpoint status:")
                print(f"   Proximity: {'✅ Complete' if master_checkpoint.proximity_complete else '⏳ Pending'} "
                      f"({master_checkpoint.proximity_qa_count} Q&A)")
                print(f"   Variety: {'✅ Complete' if master_checkpoint.variety_complete else '⏳ Pending'} "
                      f"({master_checkpoint.variety_qa_count} Q&A)")
                print(f"   Diversity: {'✅ Complete' if master_checkpoint.diversity_complete else '⏳ Pending'} "
                      f"({master_checkpoint.diversity_qa_count} Q&A)")
            
            # PHASE 1: PROXIMITY GENERATION
            proximity_results = None
            if not master_checkpoint.proximity_complete:
                print(f"\n🚀 PHASE 1: PROXIMITY GENERATION")
                proximity_results = asyncio.run(qa_generator.generate_qa_from_proximity_groups())
                if proximity_results:
                    master_checkpoint.proximity_complete = True
                    master_checkpoint.proximity_qa_count = proximity_results['processing_results']['total_qa_pairs_generated']
                    master_checkpoint.embgen_root = str(qa_generator.embgen_root)
                    
                    # Calculate targets for variety and diversity
                    ratios = {
                        'proximity': qa_config.proximity,
                        'variety': qa_config.variety,
                        'diversity': qa_config.diversity
                    }
                    targets = calculate_qa_targets(
                        master_checkpoint.proximity_qa_count,
                        ratios['proximity'],
                        ratios['variety'],
                        ratios['diversity']
                    )
                    master_checkpoint.ratios = ratios
                    master_checkpoint.targets = targets
                    qa_generator.master_checkpoint_manager.save_checkpoint(master_checkpoint)
                    print(f"✅ Proximity phase completed: {master_checkpoint.proximity_qa_count} Q&A pairs")
                else:
                    print("❌ Proximity generation failed")
                    return False
            else:
                print(f"✅ Proximity phase already completed: {master_checkpoint.proximity_qa_count} Q&A pairs")
            
            # PHASE 2: VARIETY GENERATION  
            variety_results = None
            if not master_checkpoint.variety_complete and master_checkpoint.targets:
                print(f"\n🎲 PHASE 2: VARIETY GENERATION")
                print(f"   Target: {master_checkpoint.targets['variety_target']} Q&A pairs")
                print(f"   🔄 Max parallel tasks: {variety_params.get('max_parallel_tasks', 40)}")
                
                try:
                    from data.embgen.variety import generate_variety_qa_with_ratios
                    variety_results = generate_variety_qa_with_ratios(
                        clustering_base_dir=clustering_base_dir,
                        clustering_folder_name=qa_config.clustering_folder_name,
                        target_qa_count=master_checkpoint.targets['variety_target'],
                        model=qa_config.model,
                        temperature=self.config['parameters'].get('temperature', 0.001),
                        # n_entities=synthetic_params.get('n_entities', 2),
                        embgen_root=master_checkpoint.embgen_root,
                        proximity_ratio=qa_config.proximity,
                        variety_ratio=qa_config.variety,
                        # Pass all efficiency parameters from config
                        max_concurrent=synthetic_params.get('max_concurrent', 20),
                        rate_limit_per_second=synthetic_params.get('rate_limit_per_second', 3),
                        processing_timeout=synthetic_params.get('processing_timeout', 90.0),
                        max_retries=synthetic_params.get('max_retries', 3),
                        retry_delay=synthetic_params.get('retry_delay', 1.0),
                        checkpoint_interval=synthetic_params.get('checkpoint_interval', 50),
                        max_parallel_tasks=variety_params.get('max_parallel_tasks', 40)
                    )
                    
                    if variety_results:
                        master_checkpoint.variety_complete = True
                        master_checkpoint.variety_qa_count = variety_results['results']['total_qa_pairs']
                        qa_generator.master_checkpoint_manager.save_checkpoint(master_checkpoint)
                        print(f"✅ Variety phase completed: {master_checkpoint.variety_qa_count} Q&A pairs")
                except Exception as e:
                    print(f"❌ Variety generation failed: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                if master_checkpoint.variety_complete:
                    print(f"✅ Variety phase already completed: {master_checkpoint.variety_qa_count} Q&A pairs")
            
            # PHASE 3: DIVERSITY GENERATION
            diversity_results = None  
            if not master_checkpoint.diversity_complete and master_checkpoint.targets:
                print(f"\n🌍 PHASE 3: DIVERSITY GENERATION")
                print(f"   Target: {master_checkpoint.targets['diversity_target']} Q&A pairs")
                
                try:
                    from data.embgen.diversity import generate_diversity_qa_with_ratios
                    diversity_results = generate_diversity_qa_with_ratios(
                        clustering_base_dir=clustering_base_dir,
                        clustering_folder_name=qa_config.clustering_folder_name,
                        target_qa_count=master_checkpoint.targets['diversity_target'],
                        model=qa_config.model,
                        temperature=self.config['parameters'].get('temperature', 0.001),
                        # n_entities=synthetic_params.get('n_entities', 2),
                        embgen_root=master_checkpoint.embgen_root,
                        proximity_ratio=qa_config.proximity,
                        diversity_ratio=qa_config.diversity,
                        # Pass efficiency parameters from config
                        max_concurrent=synthetic_params.get('max_concurrent', 20),
                        rate_limit_per_second=synthetic_params.get('rate_limit_per_second', 3),
                        processing_timeout=synthetic_params.get('processing_timeout', 90.0),
                        max_retries=synthetic_params.get('max_retries', 3),
                        retry_delay=synthetic_params.get('retry_delay', 1.0),
                        checkpoint_interval=synthetic_params.get('checkpoint_interval', 50)
                    )
                    
                    if diversity_results:
                        master_checkpoint.diversity_complete = True
                        master_checkpoint.diversity_qa_count = diversity_results['results']['total_qa_pairs']
                        qa_generator.master_checkpoint_manager.save_checkpoint(master_checkpoint)
                        print(f"✅ Diversity phase completed: {master_checkpoint.diversity_qa_count} Q&A pairs")
                except Exception as e:
                    print(f"❌ Diversity generation failed: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                if master_checkpoint.diversity_complete:
                    print(f"✅ Diversity phase already completed: {master_checkpoint.diversity_qa_count} Q&A pairs")
            
            # FINAL SUMMARY
            if (master_checkpoint.proximity_complete and
                master_checkpoint.variety_complete and
                master_checkpoint.diversity_complete):
                
                total_qa_pairs = (master_checkpoint.proximity_qa_count +
                                master_checkpoint.variety_qa_count +
                                master_checkpoint.diversity_qa_count)
                
                print(f"\n🎉 ALL Q&A GENERATION PHASES COMPLETED SUCCESSFULLY!")
                print(f"📊 FINAL RESULTS:")
                print(f"   📂 EmbGen directory: {qa_generator.embgen_root.name}")
                print(f"   🔗 Proximity: {master_checkpoint.proximity_qa_count:,} Q&A pairs")
                print(f"   🎲 Variety: {master_checkpoint.variety_qa_count:,} Q&A pairs")
                print(f"   🌍 Diversity: {master_checkpoint.diversity_qa_count:,} Q&A pairs")
                print(f"   📈 Total: {total_qa_pairs:,} Q&A pairs")
                
                # Show final composition percentages
                if total_qa_pairs > 0:
                    print(f"\n📊 Final Composition:")
                    print(f"   Proximity: {master_checkpoint.proximity_qa_count/total_qa_pairs*100:.1f}%")
                    print(f"   Variety: {master_checkpoint.variety_qa_count/total_qa_pairs*100:.1f}%")
                    print(f"   Diversity: {master_checkpoint.diversity_qa_count/total_qa_pairs*100:.1f}%")
                
                # Verify folder structure
                embgen_root = Path(master_checkpoint.embgen_root)
                proximity_dir = embgen_root / "proximity"
                variety_dir = embgen_root / "variety"
                diversity_dir = embgen_root / "diversity"
                
                print(f"\n📁 Generated folder structure:")
                print(f"   📂 {embgen_root.name}/")
                print(f"      ├── proximity/ {'✅' if proximity_dir.exists() else '❌'}")
                print(f"      ├── variety/ {'✅' if variety_dir.exists() else '❌'}")
                print(f"      └── diversity/ {'✅' if diversity_dir.exists() else '❌'}")
                
                # Clear master checkpoint after complete success
                qa_generator.master_checkpoint_manager.clear_checkpoint()
                return True
            else:
                print(f"\n⚠️ INCOMPLETE Q&A GENERATION")
                print(f"   Some phases are still pending. Run the pipeline again to continue.")
                return False
                
        except Exception as e:
            print(f"❌ Error in complete Q&A generation: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _show_embgen_checkpoint_status(self, embgen_dir: Path):
        """Show detailed status of EmbGen checkpoints."""
        print(f"🔍 EmbGen checkpoint analysis for: {embgen_dir.name}")
        
        # Check master checkpoint
        master_checkpoint = embgen_dir / "master_checkpoint.json"
        if master_checkpoint.exists():
            try:
                with open(master_checkpoint, 'r') as f:
                    master_data = json.load(f)
                print(f"   📋 Master checkpoint found:")
                print(f"      Proximity: {'✅' if master_data.get('proximity_complete', False) else '⏳'} "
                      f"({master_data.get('proximity_qa_count', 0)} Q&A)")
                print(f"      Variety: {'✅' if master_data.get('variety_complete', False) else '⏳'} "
                      f"({master_data.get('variety_qa_count', 0)} Q&A)")
                print(f"      Diversity: {'✅' if master_data.get('diversity_complete', False) else '⏳'} "
                      f"({master_data.get('diversity_qa_count', 0)} Q&A)")
            except Exception as e:
                print(f"   ⚠️ Error reading master checkpoint: {e}")
        
        # Check individual checkpoints
        proximity_checkpoint = embgen_dir / "proximity" / "qa_generation_checkpoint.json"
        if proximity_checkpoint.exists():
            try:
                with open(proximity_checkpoint, 'r') as f:
                    prox_data = json.load(f)
                progress = prox_data.get('progress', {})
                print(f"   🔗 Proximity checkpoint: {progress.get('clusters_completed', 0)}/{progress.get('total_clusters', 0)} clusters "
                      f"({progress.get('total_qa_pairs', 0)} Q&A pairs)")
            except Exception as e:
                print(f"   ⚠️ Error reading proximity checkpoint: {e}")
        
        variety_checkpoint = embgen_dir / "variety" / "variety_checkpoint.json"
        if variety_checkpoint.exists():
            print(f"   🎲 Variety checkpoint found")
        
        diversity_checkpoint = embgen_dir / "diversity" / "diversity_checkpoint.json"
        if diversity_checkpoint.exists():
            print(f"   🌍 Diversity checkpoint found")

    def run_cluster_context(self):
        """Run cluster context extraction (Phase 1 of prompt generation)."""
        # print(f"\n{'='*60}")
        # print(f"🔍 STEP 7: CLUSTER CONTEXT EXTRACTION")
        # print(f"{'='*60}")
        
        # Import cluster context functionality
        sys.path.insert(0, str(Path(__file__).parent.parent / "data" / "promptgen"))
        from cluster_context import Phase1ClusterContextCapture
        
        # Get prompt generation parameters from config
        prompt_params = self.config['parameters'].get('prompt_generation', {})
        
        print(f"🔧 Cluster Context Configuration:")
        print(f"   📂 Clustering folder: {self.config['parameters']['synthetic_generation'].get('clustering_folder_name')}")
        print(f"   🎯 Max patterns per cluster: {prompt_params.get('max_patterns', 1)}")
        print(f"   🔄 Max concurrent clusters: {prompt_params.get('max_concurrent_clusters', 5)}")
        print(f"   🤖 Model: {self.config['parameters'].get('model')}")
        
        # Initialize Phase 1 processor
        phase1 = Phase1ClusterContextCapture(self.config)
        
        # Run context extraction
        cluster_contexts = asyncio.run(phase1.capture_all_clusters_parallel())
        
        if cluster_contexts:
            total_patterns = sum(len(patterns) for patterns in cluster_contexts.values())
            successful_clusters = len([c for c, p in cluster_contexts.items() if p])
            
            print(f"✅ Cluster context extraction completed")
            print(f"   📊 {len(cluster_contexts)} clusters processed")
            print(f"   📋 {total_patterns} context patterns extracted")
            print(f"   ✅ {successful_clusters} successful clusters")
            
            return cluster_contexts
        else:
            print("❌ Cluster context extraction failed")
            return None
    
    def run_prompt_generation(self):
        """Run cluster-specific prompt generation (Phase 2 of prompt generation)."""
        # print(f"\n{'='*60}")
        # print(f"🎯 STEP 8: CLUSTER-SPECIFIC PROMPT GENERATION")
        # print(f"{'='*60}")
        
        try:
            # Import prompt generation functionality
            sys.path.insert(0, str(Path(__file__).parent.parent / "data" / "promptgen"))
            from prompt_generation import ClusterPromptGenerator
            
            # Get prompt generation parameters from config
            prompt_params = self.config['parameters'].get('prompt_generation', {})
            
            print(f"🔧 Prompt Generation Configuration:")
            print(f"   📂 Clustering folder: {self.config['parameters']['synthetic_generation'].get('clustering_folder_name')}")
            print(f"   🔄 Max concurrent optimizations: {prompt_params.get('max_concurrent_prompt_optimizations', 8)}")
            print(f"   ⏱️ Optimization timeout: {prompt_params.get('prompt_optimization_timeout', 150.0)}s")
            print(f"   🤖 Model: {self.config['parameters'].get('model')}")
            
            # Check for existing PromptGen directories and handle resumption
            promptgen_base_dir = Path(self.config['paths']['output']) / "PromptGen"
            existing_promptgen_dir = None
            should_resume_promptgen = False
            
            if promptgen_base_dir.exists():
                # Look for existing PromptGen directories
                for existing_dir in sorted(promptgen_base_dir.glob("PromptGen_*"), reverse=True):
                    cluster_contexts_file = existing_dir / "cluster_contexts.json"
                    cluster_prompts_file = existing_dir / "cluster_prompts.json"
                    
                    # Check if there are any files (indicating previous work)
                    if cluster_contexts_file.exists() or cluster_prompts_file.exists():
                        existing_promptgen_dir = existing_dir
                        print(f"🔍 Found existing PromptGen directory: {existing_promptgen_dir.name}")
                        
                        # Show what exists
                        if cluster_contexts_file.exists():
                            print(f"   📄 Found: cluster_contexts.json")
                        if cluster_prompts_file.exists():
                            print(f"   📄 Found: cluster_prompts.json")
                        else:
                            print(f"   ⏳ Missing: cluster_prompts.json (incomplete)")
                        
                        # Ask user if they want to resume or start fresh
                        user_input = input(f"\n🤔 Resume from existing PromptGen directory? (y/n): ").lower().strip()
                        if user_input == 'y':
                            should_resume_promptgen = True
                            print(f"♻️ Will resume from: {existing_promptgen_dir.name}")
                        else:
                            print(f"🆕 Starting fresh prompt generation")
                            # Ask if they want to clear old directory
                            clear_input = input(f"🗑️ Clear existing PromptGen directory? (y/n): ").lower().strip()
                            if clear_input == 'y':
                                import shutil
                                shutil.rmtree(existing_promptgen_dir)
                                print(f"🗑️ Cleared existing PromptGen directory")
                        break
            
            # Initialize prompt generator
            generator = ClusterPromptGenerator(self.config)
            
            # FORCE it to use the existing directory if we're resuming
            if should_resume_promptgen and existing_promptgen_dir and existing_promptgen_dir.exists():
                print(f"🔧 Forcing PromptGenerator to use existing directory: {existing_promptgen_dir.name}")
                # Override the automatically created directory
                generator.output_dir = existing_promptgen_dir
                print(f"✅ Updated PromptGenerator output directory: {generator.output_dir}")
            
            # Run complete pipeline (Phase 1 + Phase 2)
            results = asyncio.run(generator.generate_cluster_prompts_pipeline())
            
            if results and 'cluster_prompts' in results:
                cluster_prompts_data = results['cluster_prompts']
                successful_prompts = len([r for r in cluster_prompts_data['cluster_prompts'].values() 
                                        if r['status'] == 'success'])
                total_clusters = len(cluster_prompts_data['cluster_prompts'])
                
                print(f"✅ Cluster-specific prompt generation completed")
                print(f"   📊 {total_clusters} clusters processed")
                print(f"   ✅ {successful_prompts} successful prompt optimizations")
                print(f"   📈 Success rate: {successful_prompts/total_clusters*100:.1f}%")
                print(f"   📁 Output directory: {generator.output_dir.name}")
                
                return results
            else:
                print("❌ Prompt generation failed")
                return None
            
        except Exception as e:
            print(f"❌ Error in prompt generation: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def run_training_dataset_generation(self):
        """Generate consolidated training dataset from EmbGen and PromptGen outputs."""
        # print(f"\n{'='*60}")
        # print(f"📚 STEP 9: TRAINING DATASET GENERATION")
        # print(f"{'='*60}")
        
        try:
            # Find directories
            embgen_base = Path(self.config['paths']['output']) / "EmbGen"
            promptgen_base = Path(self.config['paths']['output']) / "PromptGen"
            
            # Find latest timestamped directories
            embgen_dirs = list(embgen_base.glob("EmbGen_*")) if embgen_base.exists() else []
            promptgen_dirs = list(promptgen_base.glob("PromptGen_*")) if promptgen_base.exists() else []
            
            if not embgen_dirs:
                print("❌ No EmbGen directories found")
                return False
            if not promptgen_dirs:
                print("❌ No PromptGen directories found") 
                return False
            
            # Get latest directories
            embgen_dir = sorted(embgen_dirs)[-1]
            promptgen_dir = sorted(promptgen_dirs)[-1]
            
            print(f"📂 Using EmbGen: {embgen_dir.name}")
            print(f"📂 Using PromptGen: {promptgen_dir.name}")
            
            # Load prompts
            cluster_prompts_file = promptgen_dir / "cluster_prompts.json"
            main_prompt = "You are a helpful AI assistant."  # Default
            cluster_prompts = {}
            
            if cluster_prompts_file.exists():
                with open(cluster_prompts_file, 'r') as f:
                    prompts_data = json.load(f)
                    main_prompt = prompts_data.get('starting_prompt', main_prompt)
                    cluster_prompts = prompts_data.get('cluster_prompts', {})
                print(f"✅ Loaded prompts: main + {len(cluster_prompts)} cluster prompts")
            else:
                print("⚠️ No cluster prompts found, using default")
            
            # Initialize dataset
            dataset = {
                "metadata": {
                    "created_at": datetime.now().isoformat(),
                    "embgen_source": embgen_dir.name,
                    "promptgen_source": promptgen_dir.name,
                    "main_system_prompt": main_prompt
                },
                "proximity": {},
                "variety": {},
                "diversity": {}
            }
            
            # Load proximity data
            proximity_count = self._load_proximity_data(embgen_dir, cluster_prompts, main_prompt, dataset)
            
            # Load variety data
            variety_count = self._load_variety_data(embgen_dir, cluster_prompts, main_prompt, dataset)
            
            # Load diversity data  
            diversity_count = self._load_diversity_data(embgen_dir, main_prompt, dataset)
            
            total_count = proximity_count + variety_count + diversity_count
            
            # ============================================
            # Save datasets (NEW: save both detailed and simple)
            # ============================================
            train_dataset_dir = Path(self.config['paths']['output']) / "train_dataset"
            train_dataset_dir.mkdir(exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Dataset 1: Detailed (with all metadata)
            detailed_file = train_dataset_dir / f"detailed_dataset_{timestamp}.json"
            with open(detailed_file, 'w', encoding='utf-8') as f:
                json.dump(dataset, f, indent=2, ensure_ascii=False)
            
            # Dataset 2: Simple (Q&A only)
            simple_pairs = []
            for qa_type in ['proximity', 'variety', 'diversity']:
                for cluster_data in dataset[qa_type].values():
                    for qa in cluster_data['qa_pairs']:
                        simple_pairs.append({
                            "question": qa['question'],
                            "answer": qa['answer']
                        })
            
            simple_file = train_dataset_dir / f"simple_qa_{timestamp}.json"
            with open(simple_file, 'w', encoding='utf-8') as f:
                json.dump({"qa_pairs": simple_pairs}, f, indent=2, ensure_ascii=False)
            
            # ============================================
            # Summary
            # ============================================
            print(f"✅ Training dataset generation completed")
            print(f"   📄 Detailed: {detailed_file.name} ({total_count:,} pairs)")
            print(f"   📄 Simple: {simple_file.name} ({len(simple_pairs):,} pairs)")
            print(f"\n   📊 Breakdown:")
            print(f"      Proximity: {proximity_count:,} ({proximity_count/total_count*100:.1f}%)")
            print(f"      Variety: {variety_count:,} ({variety_count/total_count*100:.1f}%)")
            print(f"      Diversity: {diversity_count:,} ({diversity_count/total_count*100:.1f}%)")
            print(f"      Clusters: {len(dataset['proximity']) + len(dataset['variety'])}")
            
            return True
        
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
            return False
            
    def _load_proximity_data(self, embgen_dir: Path, cluster_prompts: dict, 
                             main_prompt: str, dataset: dict) -> int:
        """Load proximity Q&A data with standardized schema."""
        proximity_dir = embgen_dir / "proximity" / "qa_generated" / "by_cluster"
        total_qa = 0
        
        print(f"🔍 Loading proximity from: {proximity_dir}")
        
        if not proximity_dir.exists():
            print("⚠️ No proximity by_cluster directory")
            return 0
        
        for json_file in proximity_dir.glob("*.json"):
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                # Extract cluster ID
                cluster_id = json_file.stem.replace("cluster_", "").replace("_qa", "")
                cluster_key = f"cluster_{cluster_id}"
                
                # Get cluster-specific prompt or fallback to main
                if cluster_key in cluster_prompts and cluster_prompts[cluster_key].get('status') == 'success':
                    prompt = cluster_prompts[cluster_key].get('optimized_prompt', main_prompt)
                else:
                    prompt = main_prompt
                
                qa_pairs = []
                
                # Process QA results
                for result in data.get('qa_results', []):
                    if result.get('status') != 'success':
                        continue
                    
                    # Get group-level entities as fallback
                    group_entities = result.get('entities', [])
                    group_entity_names = [e.get('entity_name', '') for e in group_entities 
                                         if e.get('entity_name')]
                    
                    source_group = result.get('group_id', '')
                    
                    # Process each QA pair
                    for qa in result.get('qa_pairs', []):
                        # ✅ EXTRACT entities_used correctly
                        # Priority order:
                        # 1. qa.entities_used (if present)
                        # 2. qa.primary_entity + qa.supporting_entities
                        # 3. Group-level entities (fallback)
                        
                        entities_used = []
                        
                        # Try direct entities_used field
                        if 'entities_used' in qa and qa['entities_used']:
                            entities_used = qa['entities_used']
                        else:
                            # Build from primary + supporting
                            primary = qa.get('primary_entity', '')
                            supporting = qa.get('supporting_entities', [])
                            
                            if primary:
                                entities_used.append(primary)
                            if supporting:
                                entities_used.extend(supporting)
                            
                            # Fallback to group entities if nothing found
                            if not entities_used:
                                entities_used = group_entity_names
                        
                        # Remove duplicates and empty strings
                        entities_used = list(dict.fromkeys([e for e in entities_used if e]))
                        
                        # ✅ STANDARDIZED SCHEMA
                        qa_pairs.append({
                            "question": qa.get('question', ''),
                            "answer": qa.get('answer', ''),
                            "entities_used": entities_used,
                            "source_type": "proximity",
                            "source_clusters": [cluster_id],
                            "source_groups": [source_group] if source_group else [],
                            "question_type": qa.get('question_type', 'unknown'),
                            "rationale": qa.get('rationale', '')
                        })
                
                if qa_pairs:
                    dataset["proximity"][cluster_id] = {
                        "system_prompt": prompt,
                        "qa_pairs": qa_pairs
                    }
                    total_qa += len(qa_pairs)
                    
                    # Log entity extraction success
                    entities_with_data = sum(1 for qa in qa_pairs if qa['entities_used'])
                    print(f"   ✅ Cluster {cluster_id}: {len(qa_pairs)} Q&A pairs "
                          f"({entities_with_data} with entities)")
            
            except Exception as e:
                print(f"   ❌ Error loading {json_file.name}: {e}")
                import traceback
                traceback.print_exc()
        
        return total_qa
    
    def _load_variety_data(self, embgen_dir: Path, cluster_prompts: dict, 
                           main_prompt: str, dataset: dict) -> int:
        """Load variety Q&A data with standardized schema."""
        variety_dir = embgen_dir / "variety" / "qa_generated" / "by_cluster"
        total_qa = 0
        
        print(f"🔍 Loading variety from: {variety_dir}")
        
        if not variety_dir.exists():
            print("⚠️ No variety by_cluster directory")
            return 0
        
        for json_file in variety_dir.glob("*.json"):
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                cluster_id = json_file.stem.replace("variety_cluster_", "").replace("_qa", "")
                cluster_key = f"cluster_{cluster_id}"
                
                # Get cluster-specific prompt
                if cluster_key in cluster_prompts and cluster_prompts[cluster_key].get('status') == 'success':
                    prompt = cluster_prompts[cluster_key].get('optimized_prompt', main_prompt)
                else:
                    prompt = main_prompt
                
                qa_pairs = []
                
                for result in data.get('qa_results', []):
                    if result.get('status') != 'success':
                        continue
                    
                    # Group-level fallback
                    group_entities = result.get('entities', [])
                    group_entity_names = [e.get('entity_name', '') for e in group_entities 
                                         if e.get('entity_name')]
                    
                    source_groups = result.get('proximity_groups', [])
                    
                    for qa in result.get('qa_pairs', []):
                        # ✅ EXTRACT entities_used
                        entities_used = []
                        
                        # Try direct field
                        if 'entities_used' in qa and qa['entities_used']:
                            entities_used = qa['entities_used']
                        else:
                            # For variety: primary_entities (plural) + supporting
                            primary_entities = qa.get('primary_entities', [])
                            supporting = qa.get('supporting_entities', [])
                            
                            # Also check singular primary_entity (older format)
                            if not primary_entities:
                                primary = qa.get('primary_entity', '')
                                if primary:
                                    primary_entities = [primary]
                            
                            entities_used = primary_entities + supporting
                            
                            # Fallback to group
                            if not entities_used:
                                entities_used = group_entity_names
                        
                        # Clean and deduplicate
                        entities_used = list(dict.fromkeys([e for e in entities_used if e]))
                        
                        # ✅ STANDARDIZED SCHEMA
                        qa_pairs.append({
                            "question": qa.get('question', ''),
                            "answer": qa.get('answer', ''),
                            "entities_used": entities_used,
                            "source_type": "variety",
                            "source_clusters": [cluster_id],  # Same cluster for variety
                            "source_groups": source_groups,
                            "question_type": qa.get('question_type', 'unknown'),
                            "rationale": qa.get('rationale', '')
                        })
                
                if qa_pairs:
                    dataset["variety"][cluster_id] = {
                        "system_prompt": prompt,
                        "qa_pairs": qa_pairs
                    }
                    total_qa += len(qa_pairs)
                    
                    entities_with_data = sum(1 for qa in qa_pairs if qa['entities_used'])
                    print(f"   ✅ Cluster {cluster_id}: {len(qa_pairs)} Q&A pairs "
                          f"({entities_with_data} with entities)")
            
            except Exception as e:
                print(f"   ❌ Error loading {json_file.name}: {e}")
                import traceback
                traceback.print_exc()
        
        return total_qa
    
    def _load_diversity_data(self, embgen_dir: Path, main_prompt: str, dataset: dict) -> int:
        """Load diversity Q&A data with standardized schema."""
        diversity_dir = embgen_dir / "diversity" / "qa_generated"
        total_qa = 0
        
        print(f"🔍 Loading diversity from: {diversity_dir}")
        
        if not diversity_dir.exists():
            print("⚠️ No diversity directory")
            return 0
        
        for json_file in diversity_dir.glob("*.json"):
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                qa_pairs = []
                
                # Diversity uses 'all_results' key
                for result in data.get('all_results', []):
                    if result.get('status') != 'success':
                        continue
                    
                    # Result-level info
                    group_entities = result.get('entities', [])
                    group_entity_names = [e.get('entity_name', '') for e in group_entities 
                                         if e.get('entity_name')]
                    
                    source_clusters = result.get('source_clusters', [])
                    source_groups = result.get('proximity_groups', [])
                    
                    for qa in result.get('qa_pairs', []):
                        # ✅ EXTRACT entities_used
                        entities_used = []
                        
                        # Try direct field
                        if 'entities_used' in qa and qa['entities_used']:
                            entities_used = qa['entities_used']
                        else:
                            # For diversity: primary_entities (plural) + supporting
                            primary_entities = qa.get('primary_entities', [])
                            supporting = qa.get('supporting_entities', [])
                            
                            # Check singular (fallback)
                            if not primary_entities:
                                primary = qa.get('primary_entity', '')
                                if primary:
                                    primary_entities = [primary]
                            
                            entities_used = primary_entities + supporting
                            
                            # Fallback to result-level entities
                            if not entities_used:
                                entities_used = group_entity_names
                        
                        # Clean and deduplicate
                        entities_used = list(dict.fromkeys([e for e in entities_used if e]))
                        
                        # ✅ STANDARDIZED SCHEMA
                        qa_pairs.append({
                            "question": qa.get('question', ''),
                            "answer": qa.get('answer', ''),
                            "entities_used": entities_used,
                            "source_type": "diversity",
                            "source_clusters": source_clusters,  # Multiple clusters
                            "source_groups": source_groups,
                            "question_type": qa.get('question_type', 'unknown'),
                            "rationale": qa.get('rationale', '')
                        })
                
                if qa_pairs:
                    dataset["diversity"][json_file.stem] = {
                        "system_prompt": main_prompt,  # Diversity uses main prompt
                        "qa_pairs": qa_pairs
                    }
                    total_qa += len(qa_pairs)
                    
                    entities_with_data = sum(1 for qa in qa_pairs if qa['entities_used'])
                    print(f"   ✅ {json_file.name}: {len(qa_pairs)} Q&A pairs "
                          f"({entities_with_data} with entities)")
            
            except Exception as e:
                print(f"   ❌ Error loading {json_file.name}: {e}")
                import traceback
                traceback.print_exc()
        
        return total_qa
    
    def run_pipeline(self):
        """Run the complete pipeline with checkpoint support."""
        print(f"🚀 Starting pipeline execution with checkpoint support")
        print(f"📂 All outputs will be saved to: {self.output_dir}")
        
        # Load current checkpoint status
        completion_status, generated_folders = self._load_checkpoint()
        
        # Apply generated folders to current config immediately
        if generated_folders:
            print(f"🔄 Applying generated folders from checkpoint:")
            for key, value in generated_folders.items():
                print(f"   {key}: {value}")
            if 'embeddings_folder' in generated_folders:
                self._update_config({
                    'parameters.clustering.embeddings_folder_name': generated_folders['embeddings_folder']
                })
            if 'cluster_folder' in generated_folders:
                self._update_config({
                    'parameters.synthetic_generation.clustering_folder_name': generated_folders['cluster_folder']
                })
        
        # All steps are in completion status
        all_steps = [
            'entigraph_extraction', 'entigraph_validation', 'embeddings', 'clustering',
            'proximity_grouping', 'proximity_generation', 'cluster_context', 
            'prompt_generation', 'training_dataset'
        ]
        for step in all_steps:
            if step not in completion_status:
                completion_status[step] = False
        
        try:
            # Step 1: Entity extraction (separate from validation)
            if not completion_status.get('entigraph_extraction', False):
                print("🔄 Running entity extraction...")
                print(f"\n{'='*60}")
                print(f"📋 STEP 1: ENTITY EXTRACTION")
                print(f"{'='*60}")
                
                # Run only extraction part
                success = self._run_entity_extraction()
                if success:
                    completion_status['entigraph_extraction'] = True
                    self._save_checkpoint(completion_status, generated_folders)
                    print("✅ Entity extraction completed and checkpointed")
                else:
                    print("❌ Entity extraction failed - stopping pipeline")
                    return False
            else:
                print("✅ Entity extraction already completed")
            
            # Step 2: Entity validation (separate from extraction) 
            if not completion_status.get('entigraph_validation', False):
                print("🔄 Running entity validation...")
                print(f"\n{'='*60}")
                print(f"📋 STEP 2: ENTITY VALIDATION")
                print(f"{'='*60}")
                
                # Run only validation part
                success = self._run_entity_validation()
                if success:
                    completion_status['entigraph_validation'] = True
                    self._save_checkpoint(completion_status, generated_folders)
                    print("✅ Entity validation completed and checkpointed")
                else:
                    print("❌ Entity validation failed - stopping pipeline")
                    return False
            else:
                print("✅ Entity validation already completed")
            
            # Step 3: Embeddings generation
            if not completion_status.get('embeddings', False):
                print("🔄 Running embeddings generation...")
                print(f"\n{'='*60}")
                print(f"🔢 STEP 3: EMBEDDINGS GENERATION")
                print(f"{'='*60}")
                
                embeddings_folder = self.run_embeddings()
                completion_status['embeddings'] = True
                generated_folders['embeddings_folder'] = embeddings_folder
                # Update config immediately
                self._update_config({
                    'parameters.clustering.embeddings_folder_name': embeddings_folder
                })
                self._save_checkpoint(completion_status, generated_folders)
            else:
                print("✅ Embeddings generation already completed")
                print(f"   📁 Using embeddings folder: {self.config['parameters']['clustering'].get('embeddings_folder_name')}")
            
            # Step 4: Clustering
            if not completion_status.get('clustering', False):
                print("🔄 Running clustering...")
                print(f"\n{'='*60}")
                print(f"🗂️ STEP 4: CLUSTERING")
                print(f"{'='*60}")
                
                cluster_folder = self.run_clustering()
                completion_status['clustering'] = True
                generated_folders['cluster_folder'] = cluster_folder
                # Update config immediately
                self._update_config({
                    'parameters.synthetic_generation.clustering_folder_name': cluster_folder
                })
                self._save_checkpoint(completion_status, generated_folders)
            else:
                print("✅ Clustering already completed")
                print(f"   📁 Using cluster folder: {self.config['parameters']['synthetic_generation'].get('clustering_folder_name')}")
            
            # Step 5: Proximity grouping
            if not completion_status.get('proximity_grouping', False):
                print("🔄 Running proximity grouping...")
                print(f"\n{'='*60}")
                print(f"🔗 STEP 5: PROXIMITY GROUPING")
                print(f"{'='*60}")
                
                self.run_proximity_grouping()
                completion_status['proximity_grouping'] = True
                self._save_checkpoint(completion_status, generated_folders)
            else:
                print("✅ Proximity grouping already completed")
            
            # Step 6: Complete Q&A generation
            if not completion_status.get('proximity_generation', False):
                print("🔄 Running complete Q&A generation...")
                print(f"\n{'='*60}")
                print(f"💬 STEP 6: COMPLETE Q&A GENERATION (PROXIMITY + VARIETY + DIVERSITY)")
                print(f"{'='*60}")
                
                # Debug: Print current config state before calling proximity generation
                print(f"🔍 Config state before Q&A generation:")
                print(f"   output_dir: {self.config['paths']['output']}")
                print(f"   clustering_folder_name: {self.config['parameters']['synthetic_generation'].get('clustering_folder_name')}")
                print(f"   embeddings_folder_name: {self.config['parameters']['clustering'].get('embeddings_folder_name')}")
                
                if self.run_proximity_generation():
                    completion_status['proximity_generation'] = True
                    self._save_checkpoint(completion_status, generated_folders)
                else:
                    print("❌ Q&A generation failed - stopping pipeline")
                    return False
            else:
                print("✅ Complete Q&A generation already completed")
            
            # Step 7: Cluster context extraction
            if not completion_status.get('cluster_context', False):
                print("🔄 Running cluster context extraction...")
                print(f"\n{'='*60}")
                print(f"🔍 STEP 7: CLUSTER CONTEXT EXTRACTION")
                print(f"{'='*60}")
                
                cluster_contexts = self.run_cluster_context()
                if cluster_contexts:
                    completion_status['cluster_context'] = True
                    self._save_checkpoint(completion_status, generated_folders)
                else:
                    print("❌ Cluster context extraction failed - stopping pipeline")
                    return False
            else:
                print("✅ Cluster context extraction already completed")
            
            # Step 8: Prompt generation
            if not completion_status.get('prompt_generation', False):
                print("🔄 Running cluster-specific prompt generation...")
                print(f"\n{'='*60}")
                print(f"🎯 STEP 8: CLUSTER-SPECIFIC PROMPT GENERATION")
                print(f"{'='*60}")
                
                prompt_results = self.run_prompt_generation()
                if prompt_results:
                    completion_status['prompt_generation'] = True
                    self._save_checkpoint(completion_status, generated_folders)
                else:
                    print("❌ Prompt generation failed - stopping pipeline")
                    return False
            else:
                print("✅ Cluster-specific prompt generation already completed")
            
            # Step 9: Training dataset generation
            if not completion_status.get('training_dataset', False):
                print("🔄 Running training dataset generation...")
                print(f"\n{'='*60}")
                print(f"📚 STEP 9: TRAINING DATASET GENERATION")
                print(f"{'='*60}")
                
                if self.run_training_dataset_generation():
                    completion_status['training_dataset'] = True
                    self._save_checkpoint(completion_status, generated_folders)
                else:
                    print("❌ Training dataset generation failed - stopping pipeline")
                    return False
            else:
                print("✅ Training dataset generation already completed")

            print(f"\n🎉 COMPLETE PIPELINE FINISHED SUCCESSFULLY!")
            print(f"📂 All results saved in: {self.output_dir}")
            
            # Save final config state
            final_config_path = self.output_dir / "final_config.yaml"
            with open(final_config_path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False, indent=2)
            print(f"💾 Final config saved: {final_config_path}")
            
            # Clear checkpoint after successful completion
            if self.checkpoint_path.exists():
                self.checkpoint_path.unlink()
                print("🗑️ Checkpoint cleared after successful completion")
            
            return True
            
        except KeyboardInterrupt:
            print(f"\n⚠️ Pipeline interrupted by user")
            print(f"💾 Progress saved in checkpoint: {self.checkpoint_path}")
            print(f"🔄 Run the script again to continue from where you left off")
            return False
        except Exception as e:
            print(f"❌ Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            print(f"💾 Progress saved in checkpoint: {self.checkpoint_path}")
            return False
    

def main():
    """Main function with configurable parameters."""
    # Check environment variables
    api_base = os.getenv("API_BASE")
    api_key = os.getenv("API_KEY")
    
    if not api_base or not api_key:
        print("❌ Please set API_BASE and API_KEY environment variables")
        sys.exit(1)
    
    # Get config path
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
    else:
        config_path = Path(__file__).parent.parent / "config" / "data_config.yaml"
    
    if not Path(config_path).exists():
        print(f"❌ Config file not found: {config_path}")
        sys.exit(1)
    
    print(f"📝 Using config: {config_path}")
    print(f"🔑 API Base: {api_base}")
    
    # Run pipeline with API credentials passed from main
    runner = Pipeline(config_path, api_key, api_base)
    success = runner.run_pipeline()
    
    if success:
        print(f"\n✅ Pipeline completed successfully!")
        sys.exit(0)
    else:
        print(f"\n❌ Pipeline failed or was interrupted!")
        print(f"💾 Check checkpoint file to resume: {runner.checkpoint_path}")
        sys.exit(1)


if __name__ == "__main__":
    main()