import json
import torch
from pathlib import Path
from typing import Optional, Dict, List

class EntityEmbeddingStorage:
    """
    Storage interface for entity embeddings with bidirectional lookup.
    
    Core mappings:
    - entity_name -> embedding_index -> embedding tensor
    - embedding_index -> entity_name, explanation, combined_text
    
    Files used:
    - master_index.json: Entity metadata with common index
    - embeddings.pt: Tensor file with combined embeddings
    """
    
    def __init__(self, storage_base_dir: str):
        """Initialize storage and load essential data."""
        self.storage_base_dir = Path(storage_base_dir)
        
        # Find latest embeddings directory
        embeddings_dirs = list(self.storage_base_dir.glob("embeddings_*"))
        if not embeddings_dirs:
            raise ValueError(f"No embeddings directories found in {self.storage_base_dir}")
        
        self.embeddings_dir = sorted(embeddings_dirs)[-1]
        self.embeddings_output_dir = self.embeddings_dir / "embeddings"
        self.tracking_dir = self.embeddings_dir / "tracking"
        self.metadata_path = self.embeddings_dir / "embedding_metadata.json"
        
        # Load essential data
        self._load_metadata()
        self._load_master_index()
        
        # Cache
        self._embeddings_cache = None
        
        print(f"✅ EntityEmbeddingStorage initialized")
        print(f"   📂 Directory: {self.embeddings_dir.name}")
        print(f"   📊 Total entities: {len(self.master_index)}")
        print(f"   ✅ Valid entities: {len(self.entity_to_index)}")
    
    def _load_metadata(self):
        """Load metadata."""
        if not self.metadata_path.exists():
            raise ValueError(f"Metadata not found: {self.metadata_path}")
        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)
    
    def _load_master_index(self):
        """Load master index and build entity lookup."""
        master_files = list(self.tracking_dir.glob("*_master_index.json"))
        if not master_files:
            raise ValueError(f"No master index found in: {self.tracking_dir}")
        
        # Load master index
        with open(master_files[0], 'r', encoding='utf-8') as f:
            self.master_index = json.load(f)
        
        # Extract embedding set name
        self.embedding_set_name = master_files[0].stem.replace("_master_index", "")
        
        # Build entity name -> embedding index lookup
        self.entity_to_index = {
            record['entity_name']: record['embedding_index']
            for record in self.master_index
            if record['is_valid_entity']
        }
        
        print(f"✅ Loaded: {self.embedding_set_name}")
    
    def _load_embeddings(self) -> torch.Tensor:
        """Load embeddings with caching."""
        if self._embeddings_cache is None:
            emb_file = self.embeddings_output_dir / f"{self.embedding_set_name}_embeddings.pt"
            if not emb_file.exists():
                raise FileNotFoundError(f"Embeddings not found: {emb_file}")
            self._embeddings_cache = torch.load(emb_file, map_location='cpu', weights_only=True)
        return self._embeddings_cache
    
    # ========== CORE RETRIEVAL: Entity Name -> Data ==========
    
    def get_embedding_by_entity_name(self, entity_name: str) -> Optional[torch.Tensor]:
        """Get embedding for entity by name."""
        idx = self.entity_to_index.get(entity_name)
        if idx is None:
            return None
        embeddings = self._load_embeddings()
        return embeddings[idx]
    
    def get_entity_by_name(self, entity_name: str) -> Optional[Dict]:
        """Get complete entity data by name."""
        idx = self.entity_to_index.get(entity_name)
        if idx is None:
            return None
        return self.master_index[idx]
    
    def get_explanation_by_entity_name(self, entity_name: str) -> Optional[str]:
        """Get explanation for entity by name."""
        idx = self.entity_to_index.get(entity_name)
        if idx is None:
            return None
        return self.master_index[idx]['entity_explanation']
    
    def get_combined_text_by_entity_name(self, entity_name: str) -> Optional[str]:
        """Get combined text for entity by name."""
        idx = self.entity_to_index.get(entity_name)
        if idx is None:
            return None
        record = self.master_index[idx]
        return record.get('combined_text', 
                         f"{record['entity_name']}: {record['entity_explanation']}")
    
    # ========== CORE RETRIEVAL: Index -> Data ==========
    
    def get_embedding_by_index(self, embedding_index: int) -> Optional[torch.Tensor]:
        """Get embedding by index."""
        embeddings = self._load_embeddings()
        if 0 <= embedding_index < len(embeddings):
            return embeddings[embedding_index]
        return None
    
    def get_entity_by_index(self, embedding_index: int) -> Optional[Dict]:
        """Get complete entity data by index."""
        if 0 <= embedding_index < len(self.master_index):
            return self.master_index[embedding_index]
        return None
    
    def get_entity_name_by_index(self, embedding_index: int) -> Optional[str]:
        """Get entity name by index."""
        if 0 <= embedding_index < len(self.master_index):
            return self.master_index[embedding_index]['entity_name']
        return None
    
    def get_explanation_by_index(self, embedding_index: int) -> Optional[str]:
        """Get explanation by index."""
        if 0 <= embedding_index < len(self.master_index):
            return self.master_index[embedding_index]['entity_explanation']
        return None
    
    def get_combined_text_by_index(self, embedding_index: int) -> Optional[str]:
        """Get combined text by index."""
        if 0 <= embedding_index < len(self.master_index):
            record = self.master_index[embedding_index]
            return record.get('combined_text',
                            f"{record['entity_name']}: {record['entity_explanation']}")
        return None
    
    # ========== BATCH OPERATIONS ==========
        
    def get_all_embeddings(self) -> torch.Tensor:
        """Load combined (entity+explanation) embeddings."""
        return self._load_embeddings()
    
    def get_embeddings_by_indices(self, indices: List[int]) -> torch.Tensor:
        """Get embeddings for multiple indices."""
        embeddings = self._load_embeddings()
        valid_indices = [i for i in indices if 0 <= i < len(embeddings)]
        if not valid_indices:
            return torch.empty(0, embeddings.shape[1])
        return embeddings[valid_indices]
    
    def get_embeddings_by_entity_names(self, entity_names: List[str]) -> Dict[str, Optional[torch.Tensor]]:
        """Get embeddings for multiple entities."""
        embeddings = self._load_embeddings()
        results = {}
        for entity_name in entity_names:
            idx = self.entity_to_index.get(entity_name)
            results[entity_name] = embeddings[idx] if idx is not None else None
        return results
    
    # ========== UTILITY ==========
    
    def list_entities(self) -> List[str]:
        """List all valid entity names."""
        return list(self.entity_to_index.keys())
    
    def get_storage_summary(self) -> Dict:
        """Get storage summary."""
        return {
            'storage_directory': str(self.embeddings_dir),
            'embedding_set_name': self.embedding_set_name,
            'total_entities': len(self.master_index),
            'valid_entities': len(self.entity_to_index),
            'embedding_dimension': self.metadata['embedding_sets'][self.embedding_set_name]['embedding_dimension'],
            'cached': self._embeddings_cache is not None
        }
    
    def clear_cache(self):
        """Clear embedding cache to free memory."""
        self._embeddings_cache = None