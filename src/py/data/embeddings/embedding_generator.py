import json
import numpy as np
import torch
from torch.cuda import amp
from torch.nn.functional import normalize
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModel
from pathlib import Path
from datetime import datetime
from contextlib import nullcontext
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import sys
import os
import warnings
warnings.filterwarnings("ignore")

# Add path for config loading
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.data_utils import load_config

from data.embeddings.embedding_storage import EntityEmbeddingStorage

@dataclass
class EntityEmbeddingConfig:
    """
    Configuration for entity embedding generation.
    
    Attributes:
        model_path (str): Path to the pre-trained model.
        save_dir (str): Directory to save the generated embeddings.
        batch_size (int): Batch size for embedding generation. Default is 32.
        max_length (int): Maximum token length for the tokenizer. Default is 512.
        device (str): Device to run the model on. Default is "cuda" if available, otherwise "cpu".
        dtype (torch.dtype): Data type for the model. Default is float16 if "cuda" is available, otherwise float32.
        use_amp (bool): Whether to use automatic mixed precision. Default is True.
        cache_dir (Optional[str]): Directory to cache the model. Default is None.
        pin_memory (bool): Whether to use pinned memory for data transfer to GPU. Default is True.
        embedding_dim (Optional[int]): Dimension of the embeddings. Will be auto-detected from model.
        normalize_embeddings (bool): Whether to normalize embeddings. Default is True.
    """
    model_path: str
    save_dir: str
    batch_size: int = 32
    max_length: int = 512
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    use_amp: bool = True
    cache_dir: Optional[str] = None
    pin_memory: bool = True
    embedding_dim: Optional[int] = None
    normalize_embeddings: bool = True


class EntityEmbeddingGenerator:
    """
    Generate embeddings for entities and their explanations using common index system.
    
    This class focuses purely on the heavy lifting of embedding generation:
    - Model loading and initialization
    - Batch processing with progress tracking
    - Embedding generation with comprehensive tracking
    - Saving results with common index alignment
    """
    
    def __init__(self, config: EntityEmbeddingConfig):
        """Initialize the EntityEmbeddingGenerator."""
        self.config = config
        self.stats = {
            'total_entities_loaded': 0,
            'total_entities_processed': 0,
            'successful_entity_embeddings': 0,
            'successful_explanation_embeddings': 0,
            'failed_embeddings': 0,
            'processing_start_time': None,
            'processing_end_time': None,
            'embedding_times': [],
            'skipped_entities': 0,
            'empty_explanations': 0
        }
        
        self._initialize_model()
        self.scaler = amp.GradScaler() if self.config.use_amp and self.config.device == "cuda" else None
        self._setup_save_directories()
    
    def _setup_save_directories(self):
        """Create save directory structure and initialize metadata."""
        save_dir = Path(self.config.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Create main embeddings directory with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.embeddings_dir = save_dir / f"embeddings_{timestamp}"
        self.embeddings_dir.mkdir(exist_ok=True)
        
        # Create single embeddings directory (REMOVED: entity_embeddings_dir, explanation_embeddings_dir)
        self.embeddings_output_dir = self.embeddings_dir / "embeddings"
        self.embeddings_output_dir.mkdir(exist_ok=True)
        
        self.tracking_dir = self.embeddings_dir / "tracking"
        self.tracking_dir.mkdir(exist_ok=True)
        
        # Metadata and stats paths
        self.metadata_path = self.embeddings_dir / "embedding_metadata.json"
        self.stats_path = self.embeddings_dir / "embedding_stats.json"
        
        # Initialize or load metadata
        if self.metadata_path.exists():
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {
                "embedding_sets": {},
                "global_info": {
                    "created_at": datetime.now().isoformat(),
                    "model_path": self.config.model_path,
                    "config": self._config_to_dict(),
                    "total_embedding_sets": 0,
                    "version": "2.0",  # Updated version for combined embeddings
                    "embedding_type": "combined_entity_explanation"
                }
            }
            self._save_metadata()
        
    def _config_to_dict(self) -> dict:
        """Convert config to dictionary for serialization."""
        return {
            "model_path": self.config.model_path,
            "batch_size": self.config.batch_size,
            "max_length": self.config.max_length,
            "device": self.config.device,
            "embedding_dim": self.config.embedding_dim,
            "normalize_embeddings": self.config.normalize_embeddings,
            "dtype": str(self.config.dtype)
        }
    
    def _save_metadata(self):
        """Save metadata to disk."""
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False)
    
    def _save_stats(self):
        """Save statistics to disk."""
        with open(self.stats_path, 'w', encoding='utf-8') as f:
            json.dump(self.stats, f, indent=2, ensure_ascii=False)
    
    def _initialize_model(self):
        """Initialize the transformer model and tokenizer."""
        try:
            print(f"🔄 Initializing model from {self.config.model_path}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_path,
                cache_dir=self.config.cache_dir,
                local_files_only=True
            )
            
            # Add padding token if it doesn't exist
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.model = AutoModel.from_pretrained(
                self.config.model_path,
                cache_dir=self.config.cache_dir,
                torch_dtype=self.config.dtype,
                local_files_only=True
            )
            
            # Auto-detect embedding dimension
            if self.config.embedding_dim is None:
                self.config.embedding_dim = self.model.config.hidden_size
            
            if self.config.device == "cuda":
                self.model = self.model.cuda()
                print(f"✅ Model loaded on GPU (embedding dim: {self.config.embedding_dim})")
            else:
                print(f"✅ Model loaded on CPU (embedding dim: {self.config.embedding_dim})")
            
            self.model.eval()
            
            # Enable torch.compile for PyTorch 2.0+
            if hasattr(torch, 'compile'):
                try:
                    self.model = torch.compile(self.model)
                    print("✅ Model compiled for optimization")
                except Exception as e:
                    print(f"⚠️ Could not compile model: {e}")
                    
        except Exception as e:
            raise RuntimeError(f"Model initialization failed: {str(e)}")
    
    @torch.no_grad()
    def _embed_batch(self, texts: List[str], batch_description: str = "") -> torch.Tensor:
        """Generate embeddings for a batch of texts with error handling."""
        if not texts:
            return torch.empty(0, self.config.embedding_dim)
        
        # Filter out empty texts but keep track of indices for alignment
        processed_texts = []
        valid_indices = []
        for i, text in enumerate(texts):
            if text and text.strip():
                processed_texts.append(text.strip())
                valid_indices.append(i)
        
        if not processed_texts:
            print(f"⚠️ No valid texts in batch: {batch_description}")
            return torch.zeros(len(texts), self.config.embedding_dim)
        
        try:
            inputs = self.tokenizer(
                processed_texts,
                padding=True,
                truncation=True,
                max_length=self.config.max_length,
                return_tensors="pt"
            )
            
            if self.config.device == "cuda" and self.config.pin_memory:
                inputs = {k: v.pin_memory() for k, v in inputs.items()}
            
            inputs = {k: v.to(self.config.device) for k, v in inputs.items()}
            
            with amp.autocast() if self.config.use_amp and self.config.device == "cuda" else nullcontext():
                outputs = self.model(**inputs)
                # Use CLS token embedding (first token)
                embeddings = outputs.last_hidden_state[:, 0, :]
                
                if self.config.normalize_embeddings:
                    embeddings = normalize(embeddings, p=2, dim=1)
                
                # Create full tensor maintaining common index alignment
                full_embeddings = torch.zeros(len(texts), self.config.embedding_dim)
                for i, valid_idx in enumerate(valid_indices):
                    full_embeddings[valid_idx] = embeddings[i].cpu()
                
                return full_embeddings
                
        except Exception as e:
            print(f"❌ Error in embedding batch {batch_description}: {e}")
            self.stats['failed_embeddings'] += len(texts)
            return torch.zeros(len(texts), self.config.embedding_dim)
    
    def load_entity_data(self, input_path: str) -> List[Dict[str, str]]:
        """Load entity data from JSON file."""
        try:
            with open(input_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, dict) and 'entities' in data:
                entities = data['entities']
            elif isinstance(data, list):
                entities = data
            else:
                raise ValueError("Invalid data format. Expected dict with 'entities' key or list of entities.")
            
            self.stats['total_entities_loaded'] = len(entities)
            print(f"✅ Loaded {len(entities)} entities from {input_path}")
            return entities
            
        except Exception as e:
            print(f"❌ Error loading entity data: {e}")
            raise
    
    def _generate_embeddings_batched(self, texts: List[str], description: str) -> torch.Tensor:
        """Generate embeddings for texts in batches with progress tracking."""
        if not texts:
            return torch.empty(0, self.config.embedding_dim)
        
        all_embeddings = []
        batch_times = []
        
        with tqdm(total=len(texts), desc=f"🔧 {description}", unit="text") as pbar:
            for i in range(0, len(texts), self.config.batch_size):
                batch_start_time = datetime.now()
                batch_texts = texts[i:i + self.config.batch_size]
                batch_description = f"{description} batch {i//self.config.batch_size + 1}"
                
                batch_embeddings = self._embed_batch(batch_texts, batch_description)
                all_embeddings.append(batch_embeddings)
                
                batch_time = (datetime.now() - batch_start_time).total_seconds()
                batch_times.append(batch_time)
                
                pbar.update(len(batch_texts))
                pbar.set_postfix({
                    'batch_time': f"{batch_time:.2f}s",
                    'avg_time': f"{np.mean(batch_times):.2f}s"
                })
        
        self.stats['embedding_times'].extend(batch_times)
        
        if all_embeddings:
            return torch.cat(all_embeddings, dim=0)
        else:
            return torch.empty(0, self.config.embedding_dim)
    
    def generate_and_save_embeddings(self, entities: List[Dict[str, str]],
                                   embedding_set_name: str = "default") -> Dict[str, Any]:
        """
        Generate and save COMBINED embeddings (entity + explanation).
        
        The key change: Generate single embedding combining entity name and explanation:
        - combined_text[i] = "entity_name: entity_explanation"
        - embedding[i] corresponds to combined_text[i]
        
        Args:
            entities (List[Dict[str, str]]): List of entity dictionaries
            embedding_set_name (str): Name for this embedding set
            
        Returns:
            Dict[str, Any]: Dictionary containing paths to saved files and metadata
        """
        self.stats['processing_start_time'] = datetime.now().isoformat()
        print(f"🚀 Starting COMBINED embedding generation for: '{embedding_set_name}'")
        print(f"📊 Processing {len(entities)} entities")
        print(f"🔧 Model: {self.config.model_path}")
        print(f"🔧 Embedding dimension: {self.config.embedding_dim}")
        print(f"🔧 Device: {self.config.device}")
        print(f"🔧 Embedding type: Combined (entity + explanation)")
        
        # Prepare combined text data with common index alignment
        combined_texts = []
        master_index = []
        
        # Process each entity maintaining common index (i)
        for i, entity_dict in enumerate(entities):
            entity_name = entity_dict.get('entity', '').strip()
            entity_explanation = entity_dict.get('entity_explanation', '').strip()
            
            # Handle empty explanations
            if not entity_explanation:
                entity_explanation = "No explanation available"
                self.stats['empty_explanations'] += 1
            
            # COMBINED TEXT: "entity_name: entity_explanation"
            combined_text = f"{entity_name}: {entity_explanation}"
            combined_texts.append(combined_text)
            
            # Create master tracking record using common index
            master_record = {
                'original_index': i,
                'embedding_index': i,
                'entity_name': entity_name,
                'entity_explanation': entity_explanation,
                'combined_text': combined_text,
                'entity_length': len(entity_name),
                'explanation_length': len(entity_explanation),
                'combined_length': len(combined_text),
                'is_valid_entity': bool(entity_name and entity_name.strip()),
                'is_empty_explanation': entity_explanation == "No explanation available",
                'created_at': datetime.now().isoformat()
            }
            master_index.append(master_record)
        
        self.stats['total_entities_processed'] = len(entities)
        print(f"📋 Prepared {len(combined_texts)} combined texts for embedding")
        print(f"⚠️ Empty explanations: {self.stats['empty_explanations']}")
        
        # Generate embeddings maintaining index alignment
        print(f"🔄 Generating combined embeddings...")
        embeddings = self._generate_embeddings_batched(combined_texts, "Combined entity+explanation")
        
        # Verify alignment
        assert len(combined_texts) == embeddings.shape[0], "Text/embedding alignment broken"
        assert len(master_index) == len(combined_texts), "Master index alignment broken"
        
        print(f"✅ Generated embeddings: {embeddings.shape}")
        
        # Save everything with comprehensive tracking
        results = self._save_embeddings_with_comprehensive_tracking(
            embedding_set_name,
            embeddings,
            master_index,
            combined_texts
        )
        
        # Update global metadata
        self._update_metadata_and_stats(embedding_set_name, entities, master_index, embeddings, results)
        
        self._print_generation_summary(embedding_set_name)
        
        return results
    
    def _save_embeddings_with_comprehensive_tracking(self,
                                                   embedding_set_name: str,
                                                   embeddings: torch.Tensor,
                                                   master_index: List[Dict],
                                                   combined_texts: List[str]) -> Dict[str, str]:
        """Save embeddings with essential tracking: master index + single embedding tensor."""
        results = {}
        
        # 1. Save single embedding tensor
        embeddings_path = self.embeddings_output_dir / f"{embedding_set_name}_embeddings.pt"
        torch.save(embeddings, embeddings_path)
        results['embeddings'] = str(embeddings_path)

        # results['entity_embeddings'] = str(embeddings_path)
        # results['explanation_embeddings'] = str(embeddings_path)
        
        # 2. Save master index (primary tracking structure)
        master_index_path = self.tracking_dir / f"{embedding_set_name}_master_index.json"
        with open(master_index_path, 'w', encoding='utf-8') as f:
            json.dump(master_index, f, indent=2, ensure_ascii=False)
        results['master_index'] = str(master_index_path)
        
        # 3. Save embedding set summary
        summary = {
            'embedding_set_name': embedding_set_name,
            'created_at': datetime.now().isoformat(),
            'model_used': self.config.model_path,
            'embedding_dimension': self.config.embedding_dim,
            'embedding_type': 'combined_entity_explanation',
            'total_entities': len(combined_texts),
            'valid_entities': len([r for r in master_index if r['is_valid_entity']]),
            'empty_explanations': len([r for r in master_index if r['is_empty_explanation']]),
            'embeddings_shape': list(embeddings.shape),
            'common_index_system': {
                'description': 'Single embedding per entity: embedding[i] ↔ combined_text[i] ↔ master_index[i]',
                'index_range': f'0 to {len(combined_texts) - 1}',
                'alignment_verified': True
            },
            'essential_files': {
                'master_index': results['master_index'],
                'embeddings': results['embeddings']
            },
            'usage_examples': {
                'load_master_index': "Load master_index.json for all text data and metadata",
                'load_embeddings': "Load .pt file for embedding vectors",
                'get_by_index': "Use master_index[i] + embeddings[i] for complete data",
                'get_by_entity_name': "Search master_index for entity_name, use embedding_index"
            },
            'file_purposes': {
                'master_index': 'Contains entity names, explanations, combined text, and metadata with common index',
                'embeddings': 'Tensor file with combined embeddings aligned by common index'
            }
        }
        
        summary_path = self.tracking_dir / f"{embedding_set_name}_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        results['summary'] = str(summary_path)
        
        print(f"💾 Saved {len(results)} essential files for '{embedding_set_name}':")
        print(f"   📄 master_index: {Path(results['master_index']).name}")
        print(f"   🔢 embeddings: {Path(results['embeddings']).name}")
        print(f"   📋 summary: {Path(results['summary']).name}")
        
        return results
    
    def _update_metadata_and_stats(self, embedding_set_name: str, entities: List[Dict],
                                  master_index: List[Dict], embeddings: torch.Tensor, 
                                  results: Dict[str, str]):
        """Update global metadata and statistics."""
        self.metadata['embedding_sets'][embedding_set_name] = {
            'created_at': datetime.now().isoformat(),
            'total_entities': len(entities),
            'valid_entities': len([r for r in master_index if r['is_valid_entity']]),
            'empty_explanations': self.stats['empty_explanations'],
            'embeddings_shape': list(embeddings.shape),
            'embedding_dimension': self.config.embedding_dim,
            'embedding_type': 'combined_entity_explanation',
            'model_used': self.config.model_path,
            'common_index_system': True,
            'files': results
        }
        
        self.metadata['global_info']['total_embedding_sets'] += 1
        self.metadata['global_info']['last_updated'] = datetime.now().isoformat()
        
        # Update stats
        self.stats['processing_end_time'] = datetime.now().isoformat()
        self.stats['successful_embeddings'] = len([r for r in master_index if r['is_valid_entity']])
        
        self._save_metadata()
        self._save_stats()
    
    def _print_generation_summary(self, embedding_set_name: str):
        """Print comprehensive processing summary."""
        print(f"\n" + "="*70)
        print(f"📊 EMBEDDING GENERATION SUMMARY - '{embedding_set_name}'")
        print("="*70)
        print(f"🔧 Embedding type: Combined (entity + explanation)")
        print(f"📈 Total entities loaded: {self.stats['total_entities_loaded']}")
        print(f"🔧 Total entities processed: {self.stats['total_entities_processed']}")
        print(f"✅ Successful embeddings: {self.stats['successful_embeddings']}")
        print(f"📝 Empty explanations (defaulted): {self.stats['empty_explanations']}")
        print(f"❌ Failed embeddings: {self.stats['failed_embeddings']}")
        
        if self.stats['processing_start_time'] and self.stats['processing_end_time']:
            start_time = datetime.fromisoformat(self.stats['processing_start_time'])
            end_time = datetime.fromisoformat(self.stats['processing_end_time'])
            total_time = (end_time - start_time).total_seconds()
            print(f"⏱️ Total processing time: {total_time:.2f} seconds")
            
            if self.stats['total_entities_processed'] > 0:
                entities_per_second = self.stats['total_entities_processed'] / total_time
                print(f"🚀 Entities per second: {entities_per_second:.2f}")
        
        if self.stats.get('embedding_times'):
            avg_time = np.mean(self.stats['embedding_times'])
            print(f"⚡ Average batch time: {avg_time:.2f}s")
        
        print(f"📁 Embeddings saved to: {self.embeddings_dir}")
        print(f"🗂️ Tracking files saved to: {self.tracking_dir}")
        
        # Show usage examples
        print(f"\n🔍 USAGE EXAMPLES:")
        print(f"   # Load storage interface:")
        print(f"   storage = EntityEmbeddingStorage('{self.config.save_dir}')")
        print(f"   # Get combined text from embedding index 42:")
        print(f"   text = storage.get_combined_text_from_index(42)")
        print(f"   # Get embedding by entity name:")
        print(f"   embedding = storage.get_embedding_by_entity_name('{embedding_set_name}', 'entity_name')")
        print("="*70)

# Main execution
if __name__ == "__main__":
    # Load configuration from YAML
    current_dir = os.path.dirname(__file__)  
    relative_config_path = os.path.join(current_dir, '../../config/data_config.yaml')
    relative_config_path = os.path.abspath(relative_config_path)
    config = load_config(relative_config_path)
    
    # Extract embedding model parameters from config
    embedding_params = config['parameters']['embeddings_model']
    
    # Create EntityEmbeddingConfig using YAML parameters
    embedding_config = EntityEmbeddingConfig(
        model_path=embedding_params['model_path'],
        save_dir=os.path.join(config['paths']['output'], "embeddings"),
        batch_size=embedding_params.get('batch_size', 32),
        max_length=embedding_params.get('max_length', 512),
        use_amp=embedding_params.get('use_amp', True),
        normalize_embeddings=embedding_params.get('normalize_embeddings', True),
        pin_memory=embedding_params.get('pin_memory', True),
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    print(f"🔧 Configuration loaded from YAML:")
    print(f"   Model path: {embedding_config.model_path}")
    print(f"   Save directory: {embedding_config.save_dir}")
    print(f"   Batch size: {embedding_config.batch_size}")
    print(f"   Max length: {embedding_config.max_length}")
    print(f"   Device: {embedding_config.device}")
    print(f"   Use AMP: {embedding_config.use_amp}")
    print(f"   Normalize embeddings: {embedding_config.normalize_embeddings}")
    
    # Initialize generator
    print(f"\n🚀 Initializing EntityEmbeddingGenerator...")
    generator = EntityEmbeddingGenerator(embedding_config)
    
    # Load entity data from the cleaned entities file
    entity_data_path = os.path.join(config['paths']['output'],config['paths']['dataset_name'], "entigraph_cleaned.json")
    print(f"\n📂 Loading entity data from: {entity_data_path}")
    
    if not os.path.exists(entity_data_path):
        print(f"❌ Error: Entity data file not found at {entity_data_path}")
        print("   Please run the entity validation pipeline first to generate cleaned_entities.json")
        sys.exit(1)
    
    entities = generator.load_entity_data(entity_data_path)
    
    # Generate embeddings with comprehensive tracking
    print(f"\n🔄 Starting combined embedding generation...")
    embedding_set_name = "cleaned_entities"
    results = generator.generate_and_save_embeddings(
        entities=entities,
        embedding_set_name=embedding_set_name
    )
    
    print(f"\n✅ Combined embedding generation completed!")
    print(f"📊 Results summary:")
    for key, path in results.items():
        print(f"   {key}: {os.path.basename(path)}")
    
    # Demonstrate the storage interface
    print(f"\n🔍 TESTING STORAGE INTERFACE:")
    print("-" * 50)
    
    try:
        storage = EntityEmbeddingStorage(embedding_config.save_dir)
        
        if len(entities) > 0:
            test_index = 0
            
            # Test 1: Get combined text from index
            combined_text = storage.get_combined_text_from_index(test_index)
            print(f"📋 Test 1 - Get combined text from index {test_index}:")
            print(f"   Combined: {combined_text[:150]}...")
            
            # Test 2: Get entity name from index
            entity_name = storage.get_entity_name_from_index(test_index)
            print(f"\n📋 Test 2 - Get entity name from index {test_index}:")
            print(f"   Entity: {entity_name}")
            
            # Test 3: Get embedding by entity name
            if entity_name:
                embedding = storage.get_embedding_by_entity_name(entity_name)
                print(f"\n📋 Test 3 - Get embedding for '{entity_name}':")
                print(f"   Embedding shape: {embedding.shape if embedding is not None else 'None'}")
                if embedding is not None:
                    print(f"   Embedding norm: {torch.norm(embedding).item():.4f}")
            
            # Test 4: Get entity info
            if entity_name:
                entity_info = storage.get_entity_info(entity_name)
                print(f"\n📋 Test 4 - Get entity info for '{entity_name}':")
                if entity_info:
                    print(f"   Entity length: {entity_info['entity_length']}")
                    print(f"   Explanation length: {entity_info['explanation_length']}")
                    print(f"   Combined length: {entity_info['combined_length']}")
                    print(f"   Is valid: {entity_info['is_valid_entity']}")
        
        # Test 5: List available embedding sets
        print(f"\n📋 Test 5 - Available embedding sets:")
        embedding_sets = storage.list_embedding_sets()
        for set_name, metadata in embedding_sets.items():
            print(f"   📁 {set_name}:")
            print(f"      Created: {metadata['created_at']}")
            print(f"      Total entities: {metadata['total_entities']}")
            print(f"      Embedding type: {metadata.get('embedding_type', 'legacy')}")
            print(f"      Embedding dimension: {metadata['embedding_dimension']}")
    
    except Exception as e:
        print(f"❌ Error testing storage interface: {e}")
    
    # Final verification
    print(f"\n🔍 COMMON INDEX SYSTEM VERIFICATION:")
    print("-" * 50)
    print(f"✅ Combined texts length: {len([e.get('entity', '') + ': ' + e.get('entity_explanation', '') for e in entities])}")
    print(f"✅ Embeddings shape: {results.get('embeddings', 'Not available')}")
    print(f"✅ Master index length: Available in {results.get('master_index', 'Not available')}")
    print(f"✅ Common index system: All components aligned by position in original dataset")
    print(f"✅ Single embedding per entity: combined_text[i] ↔ embedding[i] ↔ master_index[i]")