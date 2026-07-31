import json
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
import warnings
warnings.filterwarnings("ignore")

# Clustering and dimensionality reduction
import umap
from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score
import matplotlib.pyplot as plt
import seaborn as sns

# Your existing imports
import sys
import os
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.data_utils import load_config
from data.embeddings.embedding_storage import EntityEmbeddingStorage

@dataclass
class ClusteringConfig:
    """Configuration for embedding clustering loaded from YAML."""
    # Input/Output
    embeddings_folder_name: str
    use_embeddings_type: str  # "explanation" or "entity"
    
    # UMAP parameters
    umap_n_neighbors: int
    umap_n_components: int
    umap_min_dist: float
    umap_metric: str
    umap_random_state: int
    
    # Clustering method
    clustering_method: str  # "hdbscan", "kmeans", "gmm", "spectral"
    
    # HDBSCAN parameters
    hdbscan_min_cluster_size: int
    hdbscan_min_samples: int
    hdbscan_metric: str
    hdbscan_cluster_selection_epsilon: float
    
    # K-Means parameters
    fixed_n_clusters: bool
    kmeans_n_clusters: int
    min_n_clusters: int
    max_n_clusters: int
    kmeans_selection_method: str     # "silhouette", "calinski_harabasz", "elbow"
    kmeans_max_tests: int           # maximum number of K values to test
    kmeans_random_state: int
    kmeans_init: str
    kmeans_max_iter: int

    # GMM parameters
    gmm_min_components: int
    gmm_max_components: int
    gmm_covariance_type: str
    gmm_random_state: int
    
    # Spectral parameters
    spectral_min_clusters: int
    spectral_max_clusters: int
    spectral_affinity: str
    spectral_selection_method: str  # "silhouette" or "eigengap"
    spectral_random_state: int
  
    # Processing parameters
    use_standardization: bool
    save_visualizations: bool
    max_entities_for_viz: int

class EmbeddingClusterer:
    """
    Cluster embeddings using configurable methods with comprehensive tracking.
    """
    
    def __init__(self, config: ClusteringConfig, output_dir: str):
        """Initialize the clusterer."""
        self.config = config
        self.output_dir = Path(output_dir)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create cluster output directory
        self.cluster_dir = self.output_dir / "cluster" / f"cluster_{self.timestamp}"
        self.cluster_dir.mkdir(parents=True, exist_ok=True)
        
        # Subdirectories
        self.results_dir = self.cluster_dir / "results"
        self.results_dir.mkdir(exist_ok=True)
        
        self.visualizations_dir = self.cluster_dir / "visualizations"
        self.visualizations_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.umap_reducer = None
        self.clusterer = None
        self.scaler = None
        
        print(f"✅ Initialized clusterer: {self.cluster_dir}")
        print(f"🔧 Using {self.config.clustering_method.upper()} clustering")
        print(f"📊 Processing {self.config.use_embeddings_type} embeddings")
    
    def load_embeddings_from_storage(self, storage_base_dir: str) -> Tuple[torch.Tensor, List[Dict], str]:
        """Load COMBINED embeddings from storage."""
        embeddings_folder_name = self.config.embeddings_folder_name
        embeddings_path = Path(storage_base_dir) / embeddings_folder_name
        
        if not embeddings_path.exists():
            raise ValueError(f"Embeddings folder not found: {embeddings_path}")
        
        # Initialize storage
        temp_storage_dir = embeddings_path.parent
        storage = EntityEmbeddingStorage(str(temp_storage_dir))
        
        # Override directory to specific folder
        storage.embeddings_dir = embeddings_path
        storage.embeddings_output_dir = embeddings_path / "embeddings"
        storage.tracking_dir = embeddings_path / "tracking"
        storage.metadata_path = embeddings_path / "embedding_metadata.json"
        
        # Reload
        storage._load_metadata()
        storage._load_master_index()
        
        print(f"✅ Loaded storage from: {embeddings_folder_name}")
        print(f"✅ Embedding type: {storage.metadata.get('global_info', {}).get('embedding_type', 'legacy')}")
        print(f"✅ Found embedding set: {storage.embedding_set_name}")
        print(f"✅ Total entities: {len(storage.master_index)}")
        
        # Load combined embeddings (use "combined" or backward-compatible "explanation")
        embeddings = storage.get_all_embeddings()
        if embeddings is None:
            raise ValueError(f"Could not load embeddings")
        
        print(f"✅ Loaded embeddings: {embeddings.shape}")
        
        return embeddings, storage.master_index, storage.embedding_set_name
    
    def cluster_embeddings(self, storage_base_dir: str) -> Dict[str, Any]:
        """
        Main clustering pipeline using config parameters.
        """
        print(f"🚀 Starting clustering pipeline")
        print(f"📂 Input folder: {self.config.embeddings_folder_name}")
        print(f"📊 Embedding type: {self.config.use_embeddings_type}")
        print(f"🔧 Method: {self.config.clustering_method}")
        
        # Step 1: Load embeddings and metadata
        embeddings, master_index, embedding_set_name = self.load_embeddings_from_storage(storage_base_dir)
        
        # Step 2: Preprocess embeddings
        processed_embeddings = self._preprocess_embeddings(embeddings)
        
        # Step 3: Dimensionality reduction with UMAP
        print(f"🔄 Applying UMAP dimensionality reduction...")
        reduced_embeddings = self.apply_umap(
            processed_embeddings, n_components=self.config.umap_n_components)
        
        # Step 4: Clustering with configured method
        print(f"🔄 Clustering with {self.config.clustering_method.upper()}...")
        cluster_labels = self._apply_clustering(reduced_embeddings)
        
        # Step 5: Create comprehensive results
        results = self._create_clustering_results(
            embedding_set_name,
            embeddings,
            reduced_embeddings,
            cluster_labels,
            master_index
        )
        
        # Step 6: Save all results
        self._save_clustering_results(results)
        
        # Step 7: Generate visualizations
        if self.config.save_visualizations:
            # Create a dedicated 2D UMAP projection just for visualization
            print(f"🔄 Creating 2D UMAP projection for visualization...")
            self.reduced_embeddings_2d = self.apply_umap(
                processed_embeddings, n_components=2)
            self._generate_visualizations(reduced_embeddings, cluster_labels, results)
        
        # Step 8: Print summary
        self._print_clustering_summary(results)
        
        return results
    
    def _preprocess_embeddings(self, embeddings: torch.Tensor) -> np.ndarray:
        """Preprocess embeddings for clustering."""
        embeddings_np = embeddings.numpy()
        
        # Remove any invalid embeddings (NaN, inf)
        valid_mask = np.isfinite(embeddings_np).all(axis=1)
        if not valid_mask.all():
            print(f"⚠️ Found {(~valid_mask).sum()} invalid embeddings, removing them")
            embeddings_np = embeddings_np[valid_mask]
        
        # Optional standardization
        if self.config.use_standardization:
            self.scaler = StandardScaler()
            embeddings_np = self.scaler.fit_transform(embeddings_np)
            print(f"✅ Applied standardization")
        
        print(f"✅ Preprocessed embeddings: {embeddings_np.shape}")
        return embeddings_np
    
    def apply_umap(self, embeddings: np.ndarray, n_components: int) -> np.ndarray:
        """Apply UMAP dimensionality reduction using config parameters."""
        self.umap_reducer = umap.UMAP(
            n_neighbors=self.config.umap_n_neighbors,
            n_components=n_components,
            min_dist=self.config.umap_min_dist,
            metric=self.config.umap_metric,
            random_state=self.config.umap_random_state,
            verbose=True
        )
        
        reduced_embeddings = self.umap_reducer.fit_transform(embeddings)
        
        print(f"✅ UMAP reduction: {embeddings.shape} -> {reduced_embeddings.shape}")
        return reduced_embeddings
        
    def _apply_clustering(self, reduced_embeddings: np.ndarray) -> np.ndarray:
        """Apply clustering using the configured method."""
        if self.config.clustering_method == "hdbscan":
            self.clusterer = HDBSCAN(
                min_cluster_size=self.config.hdbscan_min_cluster_size,
                min_samples=self.config.hdbscan_min_samples,
                metric=self.config.hdbscan_metric,
                cluster_selection_epsilon=self.config.hdbscan_cluster_selection_epsilon
            )
            cluster_labels = self.clusterer.fit_predict(reduced_embeddings)
            
        elif self.config.clustering_method == "kmeans":
            print(f"🔍 K-means mode: {'FIXED' if self.config.fixed_n_clusters else 'AUTOMATIC'}")
            
            if self.config.fixed_n_clusters:
                # Fixed number of clusters
                print(f"🔧 Using fixed K = {self.config.kmeans_n_clusters}")
                self.clusterer = KMeans(
                    n_clusters=self.config.kmeans_n_clusters,
                    random_state=self.config.kmeans_random_state,
                    init=self.config.kmeans_init,
                    max_iter=self.config.kmeans_max_iter
                )
                cluster_labels = self.clusterer.fit_predict(reduced_embeddings)
            else:
                # Automatic selection
                print(f"🔧 Using automatic selection with '{self.config.kmeans_selection_method}' method")
                best_n = self._find_best_n_kmeans_clusters(
                    reduced_embeddings,
                    min_n_clusters=self.config.min_n_clusters,
                    max_n_clusters=self.config.max_n_clusters
                )
                self.clusterer = KMeans(
                    n_clusters=best_n,
                    random_state=self.config.kmeans_random_state,
                    init=self.config.kmeans_init,
                    max_iter=self.config.kmeans_max_iter
                )
                cluster_labels = self.clusterer.fit_predict(reduced_embeddings)
                
        elif self.config.clustering_method == "gmm":
            n_components = self._find_best_n_gmm_components(
                reduced_embeddings,
                min_n_components=self.config.gmm_min_components,
                max_n_components=self.config.gmm_max_components
            )
            
            self.clusterer = GaussianMixture(
                n_components=n_components,
                covariance_type=self.config.gmm_covariance_type,
                random_state=self.config.gmm_random_state
            )
            cluster_labels = self.clusterer.fit_predict(reduced_embeddings)
            
        elif self.config.clustering_method == "spectral":
            if self.config.spectral_selection_method == "eigengap":
                n_clusters = self._find_best_n_spectral_eigengap(reduced_embeddings)
            else:  # silhouette method
                n_clusters = self._find_best_n_spectral_clusters(
                    reduced_embeddings,
                    min_n_clusters=self.config.spectral_min_clusters,
                    max_n_clusters=self.config.spectral_max_clusters
                )
            
            self.clusterer = SpectralClustering(
                n_clusters=n_clusters,
                affinity=self.config.spectral_affinity,
                random_state=self.config.spectral_random_state
            )
            cluster_labels = self.clusterer.fit_predict(reduced_embeddings)
            
        else:
            raise ValueError(f"Unknown clustering method: {self.config.clustering_method}")
    
        # Calculate clustering metrics
        n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
        n_noise = list(cluster_labels).count(-1) if -1 in cluster_labels else 0
        print(f"✅ {self.config.clustering_method.upper()} clustering complete:")
        print(f"   📊 Number of clusters: {n_clusters}")
        if n_noise > 0:
            print(f"   🔍 Number of noise points: {n_noise}")
        print(f"   📈 Clustered points: {len(cluster_labels) - n_noise}")
        
        return cluster_labels
            
    def _find_best_n_kmeans_clusters(self, reduced_embeddings: np.ndarray,
                                    min_n_clusters: int, max_n_clusters: int) -> int:
        """Find optimal K using smart sampling and configurable single criterion."""
        
        print(f"🔄 K-means selection using '{self.config.kmeans_selection_method}' method")
        print(f"🔄 Range: {min_n_clusters} to {max_n_clusters}")
        
        # Step 1: Smart sampling
        k_candidates = self._generate_k_candidates_logarithmic(
            min_n_clusters, max_n_clusters, self.config.kmeans_max_tests
        )
        
        # Step 2: Test all candidates
        results = []
        inertias = []
        total_candidates = len(k_candidates) 
        
        for i, k in enumerate(k_candidates):
            try:
                print(f"   Testing K={k}... ({i+1}/{total_candidates})")
                
                kmeans = KMeans(
                    n_clusters=k,
                    random_state=self.config.kmeans_random_state,
                    init=self.config.kmeans_init,
                    max_iter=self.config.kmeans_max_iter,
                    n_init=3  # Reduced for speed
                )
                labels = kmeans.fit_predict(reduced_embeddings)
                
                # Calculate all metrics (we'll use one based on config)
                silhouette = silhouette_score(reduced_embeddings, labels)
                calinski_harabasz = calinski_harabasz_score(reduced_embeddings, labels)
                inertia = kmeans.inertia_
                
                results.append({
                    'n_clusters': k,
                    'silhouette_score': silhouette,
                    'calinski_harabasz_score': calinski_harabasz,
                    'inertia': inertia,
                    'labels': labels
                })
                inertias.append(inertia)
                
                print(f"     Sil={silhouette:.3f}, CH={calinski_harabasz:.0f}, Inertia={inertia:.0f}")
                
            except Exception as e:
                print(f"   ❌ K={k} failed: {e}")
        
        # Step 3: Select best K based on chosen method
        best_k = self._select_best_k_single_criterion(k_candidates, results, inertias)
        
        # Store results for visualization
        self.kmeans_results = results
        
        print(f"🚀 SELECTED: K={best_k} using {self.config.kmeans_selection_method} method")
        return best_k
    
    def _generate_k_candidates_logarithmic(self, min_k: int, max_k: int, max_tests: int) -> List[int]:
        """Generate K candidates using logarithmic sampling."""
        
        if max_k - min_k <= max_tests:
            # Small range: test everything
            candidates = list(range(min_k, max_k + 1))
        else:
            # Logarithmic sampling for large ranges
            log_min = np.log(max(1, min_k))  # Avoid log(0)
            log_max = np.log(max_k)
            
            log_candidates = np.linspace(log_min, log_max, max_tests)
            candidates = np.exp(log_candidates).astype(int)
            
            # Remove duplicates and sort
            candidates = sorted(list(set(candidates)))
            
            # Ensure boundaries are included
            if min_k not in candidates:
                candidates.append(min_k)
            if max_k not in candidates:
                candidates.append(max_k)
            
            # Filter to valid range
            candidates = [k for k in candidates if min_k <= k <= max_k]
            candidates = sorted(candidates)
        
        print(f"🔄 Smart sampling generated {len(candidates)} candidates: {candidates}")
        return candidates
    
    def _select_best_k_single_criterion(self, k_candidates: List[int], results: List[Dict], inertias: List[float]) -> int:
        """Select best K using single criterion specified in config."""
        
        method = self.config.kmeans_selection_method.lower()
        
        if method == "silhouette":
            scores = [r['silhouette_score'] for r in results]
            best_idx = np.argmax(scores)
            best_k = k_candidates[best_idx]
            print(f"   📊 Best silhouette: K={best_k} (score={scores[best_idx]:.3f})")
            
        elif method == "calinski_harabasz":
            scores = [r['calinski_harabasz_score'] for r in results]
            best_idx = np.argmax(scores)
            best_k = k_candidates[best_idx]
            print(f"   📊 Best Calinski-Harabasz: K={best_k} (score={scores[best_idx]:.0f})")
            
        elif method == "elbow":
            best_k = self._find_elbow_point(k_candidates, inertias)
            print(f"   📊 Elbow method: K={best_k}")
            
        else:
            print(f"   ⚠️ Unknown method '{method}', falling back to silhouette")
            scores = [r['silhouette_score'] for r in results]
            best_idx = np.argmax(scores)
            best_k = k_candidates[best_idx]
        
        return best_k
    
    def _find_elbow_point(self, k_values: List[int], inertias: List[float]) -> int:
        """Find elbow point using improved elbow detection."""
        if len(inertias) < 3:
            return k_values[0]
        
        # Convert to numpy arrays for easier manipulation
        k_array = np.array(k_values)
        inertia_array = np.array(inertias)
        
        # Method 1: Kneedle algorithm (distance from line method)
        try:
            # Normalize the data to [0, 1] range for better comparison
            k_norm = (k_array - k_array.min()) / (k_array.max() - k_array.min())
            inertia_norm = (inertia_array - inertia_array.min()) / (inertia_array.max() - inertia_array.min())
            
            # Calculate the distance from each point to the line connecting first and last points
            distances = []
            for i in range(len(k_norm)):
                # Point on the curve
                point = np.array([k_norm[i], inertia_norm[i]])
                
                # Line from first to last point
                line_start = np.array([k_norm[0], inertia_norm[0]])
                line_end = np.array([k_norm[-1], inertia_norm[-1]])
                
                # Calculate perpendicular distance from point to line
                line_vec = line_end - line_start
                point_vec = point - line_start
                line_len = np.linalg.norm(line_vec)
                
                if line_len > 0:
                    # Project point onto line
                    proj_length = np.dot(point_vec, line_vec) / line_len
                    proj = line_start + (proj_length / line_len) * line_vec
                    distance = np.linalg.norm(point - proj)
                else:
                    distance = 0
                
                distances.append(distance)
            
            # Find the point with maximum distance (the elbow)
            if distances:
                elbow_idx = np.argmax(distances)
                elbow_k = k_values[elbow_idx]
                max_distance = distances[elbow_idx]
                print(f"   📊 Elbow detected at K={elbow_k} (distance method, distance={max_distance:.4f})")
                return elbow_k
                
        except Exception as e:
            print(f"   ⚠️ Distance method failed: {e}")
        
        # Method 2: Second derivative method 
        try:
            second_diffs = []
            for i in range(1, len(inertias) - 1):
                second_diff = inertias[i-1] - 2*inertias[i] + inertias[i+1]
                second_diffs.append(second_diff)
            
            if second_diffs:
                max_curvature_idx = np.argmax(second_diffs)
                actual_k_idx = max_curvature_idx + 1  # Correct mapping
                
                if actual_k_idx < len(k_values):
                    elbow_k = k_values[actual_k_idx]
                    print(f"   📊 Elbow detected at K={elbow_k} (second derivative method)")
                    return elbow_k
        except Exception as e:
            print(f"   ⚠️ Second derivative method failed: {e}")
        
        # Fallback: Use middle value
        fallback_k = k_values[len(k_values)//2]
        print(f"   📊 Using fallback elbow K={fallback_k}")
        return fallback_k
    
    def _find_best_n_gmm_components(self, reduced_embeddings: np.ndarray, 
                                    min_n_components: int, max_n_components: int) -> int:
        """Find the optimal number of components for Gaussian Mixture Model using AIC/BIC."""
        print(f"🔄 Finding best number of GMM components...")
        print(f"🔄 Trying between {min_n_components} and {max_n_components} components")
        
        # Use step size to limit iterations
        step_size = max(1, (max_n_components - min_n_components) // 20)  # Max 20 tests
        n_components_to_test = range(min_n_components, min(max_n_components, len(reduced_embeddings)//2), step_size)
        
        results = []
        best_bic = float('inf')
        best_n = min_n_components
        
        for n_components in n_components_to_test:
            try:
                print(f"🔄 Trying {n_components} components")
                gmm = GaussianMixture(
                    n_components=n_components,
                    covariance_type=self.config.gmm_covariance_type,
                    random_state=self.config.gmm_random_state
                )
                gmm.fit(reduced_embeddings)
                
                aic = gmm.aic(reduced_embeddings)
                bic = gmm.bic(reduced_embeddings)
                
                results.append({
                    'n_components': n_components, 
                    'aic': aic, 
                    'bic': bic,
                    'labels': gmm.predict(reduced_embeddings)
                })
                
                if bic < best_bic:  # Lower BIC is better
                    best_bic = bic
                    best_n = n_components
                    
                print(f"   Components={n_components}: AIC={aic:.1f}, BIC={bic:.1f}")
                
            except Exception as e:
                print(f"   ⚠️ Failed for {n_components} components: {e}")
        
        self.gmm_results = results
        print(f"🚀 Best number of GMM components is {best_n} (BIC: {best_bic:.1f})")
        
        return best_n
    
    def _find_best_n_spectral_clusters(self, reduced_embeddings: np.ndarray,
                                      min_n_clusters: int, max_n_clusters: int) -> int:
        """Find the optimal number of clusters for Spectral Clustering using silhouette score."""
        print(f"🔄 Finding best number of spectral clusters using silhouette score...")
        print(f"🔄 Trying between {min_n_clusters} and {max_n_clusters} clusters")
        
        # Use step size to limit iterations (spectral is slower)
        step_size = max(1, (max_n_clusters - min_n_clusters) // 15)  # Max 15 tests
        n_clusters_to_test = range(min_n_clusters, min(max_n_clusters, len(reduced_embeddings)//3), step_size)
        
        results = []
        best_score = -1
        best_n = min_n_clusters
        
        for n_clusters in n_clusters_to_test:
            try:
                print(f"🔄 Trying {n_clusters} clusters")
                spectral = SpectralClustering(
                    n_clusters=n_clusters,
                    affinity=self.config.spectral_affinity,
                    random_state=self.config.spectral_random_state,
                    n_jobs=1  # Avoid parallel processing issues
                )
                labels = spectral.fit_predict(reduced_embeddings)
                
                sil_score = silhouette_score(reduced_embeddings, labels)
                
                results.append({
                    'n_clusters': n_clusters,
                    'silhouette_score': sil_score,
                    'labels': labels
                })
                
                if sil_score > best_score:
                    best_score = sil_score
                    best_n = n_clusters
                    
                print(f"   Clusters={n_clusters}: Silhouette={sil_score:.3f}")
                
            except Exception as e:
                print(f"   ⚠️ Failed for {n_clusters} clusters: {e}")
        
        self.spectral_results = results
        print(f"🚀 Best number of spectral clusters is {best_n} (Silhouette: {best_score:.3f})")
        
        return best_n
    
    def _find_best_n_spectral_eigengap(self, reduced_embeddings: np.ndarray) -> int:
        """Find optimal number of clusters using eigengap heuristic."""
        from sklearn.neighbors import kneighbors_graph
        from scipy.sparse.linalg import eigsh
        from scipy.sparse import csgraph
        
        print(f"🔄 Finding clusters using eigengap heuristic...")
        
        try:
            # Build similarity graph
            if self.config.spectral_affinity == "nearest_neighbors":
                # Use k-nearest neighbors
                k = min(10, len(reduced_embeddings) // 10)
                A = kneighbors_graph(reduced_embeddings, n_neighbors=k, 
                                   mode='connectivity', include_self=True)
            else:  # rbf or other
                from sklearn.metrics.pairwise import rbf_kernel
                # Use RBF kernel (can be memory intensive for large datasets)
                A = rbf_kernel(reduced_embeddings)
                # Sparsify to keep only strong connections
                threshold = np.percentile(A, 95)  # Keep top 5% connections
                A[A < threshold] = 0
            
            # Compute normalized Laplacian
            L = csgraph.laplacian(A, normed=True)
            
            # Find eigenvalues (we need the smallest ones)
            max_k = min(50, len(reduced_embeddings) - 2)  # Don't compute too many
            eigenvals, _ = eigsh(L, k=max_k, which='SM', sigma=0.0)
            eigenvals = np.sort(eigenvals)  # Sort in ascending order
            
            # Find the largest gap in eigenvalues
            gaps = np.diff(eigenvals[1:])  # Skip first eigenvalue (should be ~0)
            
            # The optimal number of clusters is where we see the largest gap
            best_k = np.argmax(gaps) + 2  # +2 because we skipped first eigenval and diff reduces by 1
            
            # Ensure it's within reasonable bounds
            best_k = max(2, min(best_k, len(reduced_embeddings) // 5))
            
            print(f"🚀 Eigengap heuristic suggests {best_k} clusters")
            print(f"   Largest eigenvalue gap: {gaps[best_k-2]:.4f}")
            
            # Store results for visualization
            self.spectral_eigengap_results = {
                'eigenvalues': eigenvals.tolist(),
                'gaps': gaps.tolist(),
                'selected_k': best_k
            }
            
            return best_k
            
        except Exception as e:
            print(f"⚠️ Eigengap method failed: {e}")
            print(f"   Falling back to silhouette method...")
            # Fallback to silhouette method
            return self._find_best_n_spectral_clusters(
                reduced_embeddings,
                min_n_clusters=self.config.spectral_min_clusters,
                max_n_clusters=self.config.spectral_max_clusters
            )
    
    def _create_clustering_results(self, embedding_set_name: str,
                                  original_embeddings: torch.Tensor,
                                  reduced_embeddings: np.ndarray,
                                  cluster_labels: np.ndarray,
                                  master_index: List[Dict]) -> Dict[str, Any]:
        """Create comprehensive clustering results with enhanced master index."""
        
        # Create enhanced master index with cluster information
        enhanced_master_index = []
        cluster_mapping = {}
        
        for i, (record, cluster_id) in enumerate(zip(master_index, cluster_labels)):
            # Add cluster information to existing record
            enhanced_record = record.copy()
            enhanced_record['cluster_id'] = int(cluster_id)  # Convert to Python int
            enhanced_record['reduced_coordinates'] = [float(x) for x in reduced_embeddings[i]]  # Convert to Python floats
            
            enhanced_master_index.append(enhanced_record)
            
            # Build cluster mapping
            cluster_id_key = int(cluster_id)  # Convert to Python int for consistency
            if cluster_id_key not in cluster_mapping:
                cluster_mapping[cluster_id_key] = []
            cluster_mapping[cluster_id_key].append({
                'original_index': record['original_index'],
                'embedding_index': record['embedding_index'],
                'entity_name': record['entity_name'],
                'entity_explanation': record['entity_explanation']
            })
        
        # Calculate cluster statistics
        cluster_stats = {}
        for cluster_id, entities in cluster_mapping.items():
            cluster_stats[cluster_id] = {
                'cluster_size': len(entities),
                'avg_entity_length': float(np.mean([len(e['entity_name']) for e in entities])),
                'avg_explanation_length': float(np.mean([len(e['entity_explanation']) for e in entities])),
                'sample_entities': [e['entity_name'] for e in entities[:5]]
            }
        
        # Calculate clustering quality metrics
        quality_metrics = {}
        if len(set(cluster_labels)) > 1:
            try:
                # For HDBSCAN, exclude noise points; for others, use all points
                if self.config.clustering_method == "hdbscan":
                    non_noise_mask = cluster_labels != -1
                    if non_noise_mask.sum() > 1:
                        quality_metrics['silhouette_score'] = float(silhouette_score(
                            reduced_embeddings[non_noise_mask], 
                            cluster_labels[non_noise_mask]
                        ))
                        quality_metrics['calinski_harabasz_score'] = float(calinski_harabasz_score(
                            reduced_embeddings[non_noise_mask], 
                            cluster_labels[non_noise_mask]
                        ))
                else:
                    quality_metrics['silhouette_score'] = float(silhouette_score(
                        reduced_embeddings, cluster_labels
                    ))
                    quality_metrics['calinski_harabasz_score'] = float(calinski_harabasz_score(
                        reduced_embeddings, cluster_labels
                    ))
            except Exception as e:
                print(f"⚠️ Could not calculate quality metrics: {e}")
        
        # Create comprehensive results
        results = {
            'metadata': {
                'created_at': datetime.now().isoformat(),
                'input_embeddings_folder': self.config.embeddings_folder_name,
                'embedding_set_name': embedding_set_name,
                'embeddings_type_used': self.config.use_embeddings_type,
                'clustering_config': {
                    'clustering_method': self.config.clustering_method,
                    'umap_params': {
                        'n_neighbors': self.config.umap_n_neighbors,
                        'n_components': self.config.umap_n_components,
                        'min_dist': float(self.config.umap_min_dist),
                        'metric': self.config.umap_metric,
                        'random_state': self.config.umap_random_state
                    },
                    'clustering_params': self._get_clustering_params()
                },
                'dimensions': {
                    'original_embedding_dim': int(original_embeddings.shape[1]),
                    'reduced_embedding_dim': int(reduced_embeddings.shape[1]),
                    'total_entities': len(master_index)
                }
            },
            'clustering_summary': {
                'total_entities': len(cluster_labels),
                'n_clusters': len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0),
                'n_noise_points': int(list(cluster_labels).count(-1)) if -1 in cluster_labels else 0,
                'largest_cluster_size': max(len(entities) for entities in cluster_mapping.values()) if cluster_mapping else 0,
                'smallest_cluster_size': min(len(entities) for cluster_id, entities in cluster_mapping.items() 
                                           if cluster_id != -1 and len(entities) > 0) if cluster_mapping else 0,
                'quality_metrics': quality_metrics
            },
            'enhanced_master_index': enhanced_master_index,
            'cluster_mapping': {str(k): v for k, v in cluster_mapping.items()},  # Convert keys to strings
            'cluster_stats': {str(k): v for k, v in cluster_stats.items()},  # Convert keys to strings
            'file_paths': {}
        }
        
        return results
    
    def _get_clustering_params(self) -> Dict[str, Any]:
        """Get the actual clustering parameters used."""
        if self.config.clustering_method == "hdbscan":
            return {
                'min_cluster_size': self.config.hdbscan_min_cluster_size,
                'min_samples': self.config.hdbscan_min_samples,
                'metric': self.config.hdbscan_metric,
                'cluster_selection_epsilon': self.config.hdbscan_cluster_selection_epsilon
            }
        elif self.config.clustering_method == "kmeans":
            params = {
                'fixed_n_clusters': self.config.fixed_n_clusters,
                'random_state': self.config.kmeans_random_state,
                'init': self.config.kmeans_init,
                'max_iter': self.config.kmeans_max_iter
            }
            if self.config.fixed_n_clusters:
                params['n_clusters'] = self.config.kmeans_n_clusters
            else:
                params.update({
                    'selection_method': self.config.kmeans_selection_method,
                    'min_n_clusters': self.config.min_n_clusters,
                    'max_n_clusters': self.config.max_n_clusters,
                    'max_tests': self.config.kmeans_max_tests
                })
            return params
        elif self.config.clustering_method == "gmm":
            return {
                'min_components': self.config.gmm_min_components,
                'max_components': self.config.gmm_max_components,
                'covariance_type': self.config.gmm_covariance_type,
                'random_state': self.config.gmm_random_state
            }
        elif self.config.clustering_method == "spectral":
            return {
                'min_clusters': self.config.spectral_min_clusters,
                'max_clusters': self.config.spectral_max_clusters,
                'affinity': self.config.spectral_affinity,
                'selection_method': self.config.spectral_selection_method,
                'random_state': self.config.spectral_random_state
            }
        return {}
    
    def _save_clustering_results(self, results: Dict[str, Any]):
        """Save all clustering results to files with proper JSON serialization."""
        
        def convert_numpy_types(obj):
            """Recursively convert numpy types to Python native types."""
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj
        
        # Convert all numpy types to JSON-serializable types
        results = convert_numpy_types(results)
        
        # Save enhanced master index (main tracking file)
        master_path = self.results_dir / "enhanced_master_index.json"
        with open(master_path, 'w', encoding='utf-8') as f:
            json.dump(results['enhanced_master_index'], f, indent=2, ensure_ascii=False)
        results['file_paths']['enhanced_master_index'] = str(master_path)
        
        # Save cluster mapping (for cluster-based retrieval)
        cluster_mapping_path = self.results_dir / "cluster_mapping.json"
        with open(cluster_mapping_path, 'w', encoding='utf-8') as f:
            json.dump(results['cluster_mapping'], f, indent=2, ensure_ascii=False)
        results['file_paths']['cluster_mapping'] = str(cluster_mapping_path)
        
        # Save cluster statistics
        cluster_stats_path = self.results_dir / "cluster_statistics.json"
        with open(cluster_stats_path, 'w', encoding='utf-8') as f:
            json.dump(results['cluster_stats'], f, indent=2, ensure_ascii=False)
        results['file_paths']['cluster_statistics'] = str(cluster_stats_path)
        
        # Save complete results with metadata
        complete_results_path = self.results_dir / "clustering_results.json"
        with open(complete_results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        results['file_paths']['complete_results'] = str(complete_results_path)
        
        # Save reduced embeddings and labels as numpy arrays
        reduced_embeddings_path = self.results_dir / "reduced_embeddings.npy"
        reduced_embeddings = np.array([record['reduced_coordinates'] for record in results['enhanced_master_index']])
        np.save(reduced_embeddings_path, reduced_embeddings)
        results['file_paths']['reduced_embeddings'] = str(reduced_embeddings_path)
        
        cluster_labels_path = self.results_dir / "cluster_labels.npy"
        cluster_labels = np.array([record['cluster_id'] for record in results['enhanced_master_index']])
        np.save(cluster_labels_path, cluster_labels)
        results['file_paths']['cluster_labels'] = str(cluster_labels_path)

        config_params_path = self.results_dir / "clustering_config.json"
        detailed_config = self._create_detailed_config_export()
        detailed_config = convert_numpy_types(detailed_config)
        with open(config_params_path, 'w', encoding='utf-8') as f:
            json.dump(detailed_config, f, indent=2, ensure_ascii=False)
        results['file_paths']['clustering_config'] = str(config_params_path)
    
        print(f"💾 Saved {len(results['file_paths'])} result files to: {self.results_dir}")

    def _create_detailed_config_export(self) -> Dict[str, Any]:
        """Create detailed configuration export for saving."""
        config_export = {
            'run_info': {
                'timestamp': self.timestamp,
                'created_at': datetime.now().isoformat(),
                'cluster_dir': str(self.cluster_dir),
                'embeddings_folder': self.config.embeddings_folder_name,
                'embeddings_type': self.config.use_embeddings_type
            },
            'umap_config': {
                'n_neighbors': self.config.umap_n_neighbors,
                'n_components': self.config.umap_n_components,
                'min_dist': float(self.config.umap_min_dist),
                'metric': self.config.umap_metric,
                'random_state': self.config.umap_random_state
            },
            'clustering_method': self.config.clustering_method,
            'processing_config': {
                'use_standardization': self.config.use_standardization,
                'save_visualizations': self.config.save_visualizations,
                'max_entities_for_viz': self.config.max_entities_for_viz
            }
        }
        
        # Add method-specific configurations
        if self.config.clustering_method == "hdbscan":
            config_export['hdbscan_config'] = {
                'min_cluster_size': self.config.hdbscan_min_cluster_size,
                'min_samples': self.config.hdbscan_min_samples,
                'metric': self.config.hdbscan_metric,
                'cluster_selection_epsilon': self.config.hdbscan_cluster_selection_epsilon
            }
            
        elif self.config.clustering_method == "kmeans":
            config_export['kmeans_config'] = {
                'fixed_n_clusters': self.config.fixed_n_clusters,
                'n_clusters': self.config.kmeans_n_clusters,
                'min_n_clusters': self.config.min_n_clusters,
                'max_n_clusters': self.config.max_n_clusters,
                'selection_method': self.config.kmeans_selection_method,
                'max_tests': self.config.kmeans_max_tests,
                'random_state': self.config.kmeans_random_state,
                'init': self.config.kmeans_init,
                'max_iter': self.config.kmeans_max_iter
            }
            
            # Add optimization results if available
            if hasattr(self, 'kmeans_results') and self.kmeans_results:
                config_export['kmeans_optimization_results'] = [
                    {
                        'n_clusters': r['n_clusters'],
                        'silhouette_score': float(r['silhouette_score']),
                        'calinski_harabasz_score': float(r['calinski_harabasz_score']),
                        'inertia': float(r['inertia'])
                    }
                    for r in self.kmeans_results
                ]
            
        elif self.config.clustering_method == "gmm":
            config_export['gmm_config'] = {
                'min_components': self.config.gmm_min_components,
                'max_components': self.config.gmm_max_components,
                'covariance_type': self.config.gmm_covariance_type,
                'random_state': self.config.gmm_random_state
            }
            
            # Add optimization results if available
            if hasattr(self, 'gmm_results') and self.gmm_results:
                config_export['gmm_optimization_results'] = [
                    {
                        'n_components': r['n_components'],
                        'aic': float(r['aic']),
                        'bic': float(r['bic'])
                    }
                    for r in self.gmm_results
                ]
            
        elif self.config.clustering_method == "spectral":
            config_export['spectral_config'] = {
                'min_clusters': self.config.spectral_min_clusters,
                'max_clusters': self.config.spectral_max_clusters,
                'affinity': self.config.spectral_affinity,
                'selection_method': self.config.spectral_selection_method,
                'random_state': self.config.spectral_random_state
            }
            
            # Add optimization results if available
            if hasattr(self, 'spectral_results') and self.spectral_results:
                config_export['spectral_optimization_results'] = [
                    {
                        'n_clusters': r['n_clusters'],
                        'silhouette_score': float(r['silhouette_score'])
                    }
                    for r in self.spectral_results
                ]
                
            # Add eigengap results if available
            if hasattr(self, 'spectral_eigengap_results') and self.spectral_eigengap_results:
                config_export['spectral_eigengap_results'] = self.spectral_eigengap_results
        
        return config_export
    
    def _generate_visualizations(self, reduced_embeddings: np.ndarray, 
                               cluster_labels: np.ndarray, results: Dict[str, Any]):
        """Generate and save visualizations."""
        
        # Limit data for visualization performance
        n_points = min(len(reduced_embeddings), self.config.max_entities_for_viz)
        if n_points < len(reduced_embeddings):
            indices = np.random.choice(len(reduced_embeddings), n_points, replace=False)
            viz_embeddings = reduced_embeddings[indices]
            viz_labels = cluster_labels[indices]
            print(f"⚠️ Using {n_points} random points for visualization")
        else:
            viz_embeddings = reduced_embeddings
            viz_labels = cluster_labels
        
        plt.style.use('default')
        sns.set_palette("husl")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(
            f'{self.config.clustering_method.upper()} Clustering Results: '
            f'{results["metadata"]["embedding_set_name"]}',
            fontsize=16
        )
        
        # 2D scatter plot using self.reduced_embeddings_2d
        if hasattr(self, 'reduced_embeddings_2d') and self.reduced_embeddings_2d is not None:
            # Use the 2D UMAP data specifically created for visualization
            if n_points < len(self.reduced_embeddings_2d):
                # Use the same indices for consistency with the viz_labels
                viz_embeddings_2d = self.reduced_embeddings_2d[indices]
            else:
                viz_embeddings_2d = self.reduced_embeddings_2d
                
            scatter = axes[0, 0].scatter(viz_embeddings_2d[:, 0], viz_embeddings_2d[:, 1], 
                                      c=viz_labels, cmap='tab20', alpha=0.6, s=1)
            axes[0, 0].set_title('UMAP 2D Projection')
            axes[0, 0].set_xlabel('UMAP Component 1')
            axes[0, 0].set_ylabel('UMAP Component 2')
            plt.colorbar(scatter, ax=axes[0, 0])
        else:
            # Fallback to using the first two dimensions of the reduced embeddings
            if viz_embeddings.shape[1] >= 2:
                scatter = axes[0, 0].scatter(viz_embeddings[:, 0], viz_embeddings[:, 1], 
                                           c=viz_labels, cmap='tab20', alpha=0.6, s=1)
                axes[0, 0].set_title('UMAP Projection (First 2 Dimensions)')
                axes[0, 0].set_xlabel('UMAP Component 1')
                axes[0, 0].set_ylabel('UMAP Component 2')
                plt.colorbar(scatter, ax=axes[0, 0])
        
        # Cluster size distribution
        cluster_sizes = [len(entities) for cluster_id, entities in results['cluster_mapping'].items() 
                        if cluster_id != '-1']
        if cluster_sizes:
            axes[0, 1].hist(cluster_sizes, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            axes[0, 1].set_title('Cluster Size Distribution')
            axes[0, 1].set_xlabel('Cluster Size')
            axes[0, 1].set_ylabel('Frequency')
        
        # Top clusters by size
        top_clusters = sorted([(k, len(v)) for k, v in results['cluster_mapping'].items() 
                              if k != '-1'], key=lambda x: x[1], reverse=True)[:10]
        if top_clusters:
            cluster_ids, sizes = zip(*top_clusters)
            axes[1, 0].bar(range(len(cluster_ids)), sizes, color='lightcoral')
            axes[1, 0].set_title('Top 10 Largest Clusters')
            axes[1, 0].set_xlabel('Cluster Rank')
            axes[1, 0].set_ylabel('Cluster Size')
            axes[1, 0].set_xticks(range(len(cluster_ids)))
            axes[1, 0].set_xticklabels([f"C{cid}" for cid in cluster_ids], rotation=45)
                
        # Quality metrics or KMeans optimization plot
        if hasattr(self, 'kmeans_results') and self.kmeans_results:
            try:
                # Clear the axis for the optimization plot
                axes[1, 1].clear()
                
                # Extract data from kmeans_results for the plot
                n_clusters_list = [r['n_clusters'] for r in self.kmeans_results]
                
                # Use the selection method that was actually used
                selection_method = getattr(self.config, 'kmeans_selection_method', 'silhouette')
                
                if selection_method == 'silhouette':
                    scores_list = [r['silhouette_score'] for r in self.kmeans_results]
                    score_label = 'Silhouette Score'
                    higher_is_better = True
                elif selection_method == 'calinski_harabasz':
                    scores_list = [r['calinski_harabasz_score'] for r in self.kmeans_results]
                    score_label = 'Calinski-Harabasz Score'
                    higher_is_better = True
                elif selection_method == 'elbow':
                    scores_list = [r['inertia'] for r in self.kmeans_results]
                    score_label = 'Inertia'
                    higher_is_better = False
                else:
                    # Fallback to silhouette
                    scores_list = [r['silhouette_score'] for r in self.kmeans_results]
                    score_label = 'Silhouette Score'
                    higher_is_better = True
                
                # Create the line plot
                axes[1, 1].plot(n_clusters_list, scores_list, marker='o', linestyle='-', color='blue', linewidth=2)
                axes[1, 1].set_title(f'{score_label} vs Number of Clusters')
                axes[1, 1].set_xlabel('Number of Clusters')
                axes[1, 1].set_ylabel(score_label)
                axes[1, 1].grid(True, linestyle='--', alpha=0.7)
                
                # Mark the best score - FIXED FOR ELBOW METHOD
                if selection_method == 'elbow':
                    # For elbow method, we need to find which K was actually selected
                    # Get the final number of clusters that were actually used
                    actual_selected_k = self.clusterer.n_clusters
                    
                    # Find this K in our test results
                    try:
                        selected_idx = n_clusters_list.index(actual_selected_k)
                        selected_score = scores_list[selected_idx]
                        
                        axes[1, 1].scatter([actual_selected_k], [selected_score], color='red', s=100, zorder=5)
                        axes[1, 1].annotate(f'Elbow: {actual_selected_k} clusters\nInertia: {selected_score:.0f}',
                                         xy=(actual_selected_k, selected_score),
                                         xytext=(10, -30),
                                         textcoords='offset points',
                                         arrowprops=dict(arrowstyle='->', color='black'),
                                         bbox=dict(boxstyle="round,pad=0.3", fc="yellow", ec="red", alpha=0.8))
                    except ValueError:
                        # If the selected K wasn't in our test list, just mark it anyway
                        print(f"⚠️ Selected K={actual_selected_k} not found in test results")
                        # Find closest tested K
                        closest_idx = np.argmin([abs(k - actual_selected_k) for k in n_clusters_list])
                        closest_k = n_clusters_list[closest_idx]
                        closest_score = scores_list[closest_idx]
                        axes[1, 1].scatter([closest_k], [closest_score], color='red', s=100, zorder=5)
                        axes[1, 1].annotate(f'Elbow: ~{actual_selected_k} clusters\nClosest tested: {closest_k}',
                                         xy=(closest_k, closest_score),
                                         xytext=(10, -30),
                                         textcoords='offset points',
                                         arrowprops=dict(arrowstyle='->', color='black'),
                                         bbox=dict(boxstyle="round,pad=0.3", fc="yellow", ec="red", alpha=0.8))
                else:
                    # For other methods, use the original logic
                    if higher_is_better:
                        best_score_idx = np.argmax(scores_list)
                    else:
                        best_score_idx = np.argmin(scores_list)
                    
                    best_n_clusters = n_clusters_list[best_score_idx]
                    best_score = scores_list[best_score_idx]
                    axes[1, 1].scatter([best_n_clusters], [best_score], color='red', s=100, zorder=5)
                    
                    # Format the score display based on method
                    if selection_method == 'calinski_harabasz':
                        score_text = f'{best_score:.0f}'
                    else:
                        score_text = f'{best_score:.3f}'
                    
                    axes[1, 1].annotate(f'Best: {best_n_clusters} clusters\n{score_label}: {score_text}',
                                     xy=(best_n_clusters, best_score),
                                     xytext=(10, -30),
                                     textcoords='offset points',
                                     arrowprops=dict(arrowstyle='->', color='black'),
                                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
                
            except Exception as e:
                print(f"⚠️ Could not generate optimization plot: {e}")
                # Fall back to text display...
                axes[1, 1].axis('off')
                axes[1, 1].text(0.1, 0.9, f"K-means optimization completed\nMethod: {self.config.kmeans_selection_method}", 
                               transform=axes[1, 1].transAxes, fontsize=10)
        else:
            # Original metrics text display
            axes[1, 1].axis('off')
            metrics_text = f"""Clustering Configuration & Metrics:
            Method: {self.config.clustering_method.upper()}
            Embeddings Type: {self.config.use_embeddings_type}
            
            Total Entities: {results['clustering_summary']['total_entities']}
            Number of Clusters: {results['clustering_summary']['n_clusters']}
            Noise Points: {results['clustering_summary']['n_noise_points']}
            Largest Cluster: {results['clustering_summary']['largest_cluster_size']} entities
            
            Quality Scores:"""
    
            if results['clustering_summary']['quality_metrics']:
                for metric, value in results['clustering_summary']['quality_metrics'].items():
                    metrics_text += f"\n{metric}: {value:.3f}"
            else:
                metrics_text += "\nNo quality metrics available"
            
            axes[1, 1].text(0.1, 0.9, metrics_text, transform=axes[1, 1].transAxes, 
                           fontsize=10, verticalalignment='top', 
                           bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray"))
        
        plt.tight_layout()
        
        main_viz_path = self.visualizations_dir / "clustering_overview.png"
        plt.savefig(main_viz_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Generated visualizations in: {self.visualizations_dir}")
    
    def _print_clustering_summary(self, results: Dict[str, Any]):
        """Print comprehensive clustering summary."""
        print(f"\n" + "="*80)
        print(f"📊 CLUSTERING RESULTS SUMMARY")
        print("="*80)
        
        metadata = results['metadata']
        summary = results['clustering_summary']
        
        print(f"📂 Input embeddings folder: {metadata['input_embeddings_folder']}")
        print(f"🏷️ Embedding set: {metadata['embedding_set_name']}")
        print(f"📊 Embeddings type used: {metadata['embeddings_type_used']}")
        print(f"🔧 Clustering method: {metadata['clustering_config']['clustering_method'].upper()}")
        print(f"📅 Created: {metadata['created_at']}")
        
        print(f"\n📊 CLUSTERING STATISTICS:")
        print(f"   Total entities processed: {summary['total_entities']}")
        print(f"   Number of clusters found: {summary['n_clusters']}")
        if summary['n_noise_points'] > 0:
            print(f"   Noise/outlier points: {summary['n_noise_points']}")
        print(f"   Successfully clustered: {summary['total_entities'] - summary['n_noise_points']}")
        print(f"   Largest cluster size: {summary['largest_cluster_size']}")
        if summary['smallest_cluster_size'] > 0:
            print(f"   Smallest cluster size: {summary['smallest_cluster_size']}")
        
        print(f"\n🔧 CONFIGURATION USED:")
        print(f"   UMAP components: {metadata['clustering_config']['umap_params']['n_components']}")
        print(f"   UMAP neighbors: {metadata['clustering_config']['umap_params']['n_neighbors']}")
        
        clustering_params = metadata['clustering_config']['clustering_params']
        
        if self.config.clustering_method == "hdbscan":
            print(f"   Min cluster size: {clustering_params['min_cluster_size']}")
            print(f"   Min samples: {clustering_params['min_samples']}")
            
        elif self.config.clustering_method == "kmeans":
            if clustering_params.get('fixed_n_clusters', False):
                print(f"   Mode: Fixed clusters")
                print(f"   Number of clusters: {clustering_params['n_clusters']}")
            else:
                print(f"   Mode: Automatic selection")
                print(f"   Selection method: {clustering_params['selection_method']}")
                print(f"   Search range: {clustering_params['min_n_clusters']}-{clustering_params['max_n_clusters']}")
                print(f"   Max tests: {clustering_params['max_tests']}")
                print(f"   Selected clusters: {summary['n_clusters']}")
                
        elif self.config.clustering_method == "gmm":
            print(f"   Component range: {clustering_params['min_components']}-{clustering_params['max_components']}")
            print(f"   Covariance type: {clustering_params['covariance_type']}")
            print(f"   Selected components: {summary['n_clusters']}")
            
        elif self.config.clustering_method == "spectral":
            print(f"   Cluster range: {clustering_params['min_clusters']}-{clustering_params['max_clusters']}")
            print(f"   Affinity: {clustering_params['affinity']}")
            print(f"   Selection method: {clustering_params['selection_method']}")
            print(f"   Selected clusters: {summary['n_clusters']}")
        
        if summary['quality_metrics']:
            print(f"\n📈 QUALITY METRICS:")
            for metric, value in summary['quality_metrics'].items():
                print(f"   {metric}: {value:.4f}")
        
        print(f"\n💾 OUTPUT FILES:")
        for file_type, file_path in results['file_paths'].items():
            print(f"   📄 {file_type}: {Path(file_path).name}")
        
        # Show sample clusters
        print(f"\n🗂️ CLUSTER SAMPLES:")
        cluster_stats = results['cluster_stats']
        sorted_clusters = sorted([(int(k), v) for k, v in cluster_stats.items() if int(k) != -1],
                               key=lambda x: x[1]['cluster_size'], reverse=True)
        
        for i, (cluster_id, stats) in enumerate(sorted_clusters[:5]):  # Show top 5 clusters
            print(f"   🏷️ Cluster {cluster_id} ({stats['cluster_size']} entities):")
            for entity in stats['sample_entities'][:3]:  # Show first 3 entities
                print(f"      • {entity}")
        
        print(f"\n📁 All results saved to: {self.cluster_dir}")
        print("="*80)

def main():
    """Main execution function."""
    
    # Load configuration
    current_dir = os.path.dirname(__file__)  
    relative_config_path = os.path.join(current_dir, '../../config/data_config.yaml')
    relative_config_path = os.path.abspath(relative_config_path)
    config = load_config(relative_config_path)
    
    # Extract clustering configuration from parameters section
    clustering_yaml = config['parameters'].get('clustering', {})
    
    # Create clustering configuration from YAML
    clustering_config = ClusteringConfig(
        # Input/Output
        embeddings_folder_name=clustering_yaml.get('embeddings_folder_name', 'embeddings_20250803_152101'),
        use_embeddings_type=clustering_yaml.get('use_embeddings_type', 'explanation'),
        
        # UMAP parameters
        umap_n_neighbors=clustering_yaml.get('umap', {}).get('n_neighbors', 15),
        umap_n_components=clustering_yaml.get('umap', {}).get('n_components', 50),
        umap_min_dist=clustering_yaml.get('umap', {}).get('min_dist', 0.1),
        umap_metric=clustering_yaml.get('umap', {}).get('metric', 'cosine'),
        umap_random_state=clustering_yaml.get('umap', {}).get('random_state', 42),
        
        # Clustering method
        clustering_method=clustering_yaml.get('clustering_method', 'hdbscan'),
        
        # HDBSCAN parameters
        hdbscan_min_cluster_size=clustering_yaml.get('hdbscan', {}).get('min_cluster_size', 5),
        hdbscan_min_samples=clustering_yaml.get('hdbscan', {}).get('min_samples', 3),
        hdbscan_metric=clustering_yaml.get('hdbscan', {}).get('metric', 'euclidean'),
        hdbscan_cluster_selection_epsilon=clustering_yaml.get('hdbscan', {}).get('cluster_selection_epsilon', 0.0),
        
        # K-Means parameters (used also for GMM and Spectral)
        fixed_n_clusters=clustering_yaml.get('kmeans', {}).get('fixed_n_clusters', False),
        kmeans_n_clusters=clustering_yaml.get('kmeans', {}).get('n_clusters', 20),
        min_n_clusters=clustering_yaml.get('kmeans', {}).get('min_n_clusters', 5),
        max_n_clusters=clustering_yaml.get('kmeans', {}).get('max_n_clusters', 50),
        kmeans_selection_method=clustering_yaml.get('kmeans', {}).get('selection_method', 'silhouette'),
        kmeans_max_tests=clustering_yaml.get('kmeans', {}).get('max_tests', 20),
        kmeans_random_state=clustering_yaml.get('kmeans', {}).get('random_state', 42),
        kmeans_init=clustering_yaml.get('kmeans', {}).get('init', 'k-means++'),
        kmeans_max_iter=clustering_yaml.get('kmeans', {}).get('max_iter', 100),

         # GMM parameters
        gmm_min_components=clustering_yaml.get('gmm', {}).get('min_components', 5),
        gmm_max_components=clustering_yaml.get('gmm', {}).get('max_components', 50),
        gmm_covariance_type=clustering_yaml.get('gmm', {}).get('covariance_type', 'full'),
        gmm_random_state=clustering_yaml.get('gmm', {}).get('random_state', 42),
        
        # Spectral parameters
        spectral_min_clusters=clustering_yaml.get('spectral', {}).get('min_clusters', 5),
        spectral_max_clusters=clustering_yaml.get('spectral', {}).get('max_clusters', 50),
        spectral_affinity=clustering_yaml.get('spectral', {}).get('affinity', 'rbf'),
        spectral_selection_method=clustering_yaml.get('spectral', {}).get('selection_method', 'silhouette'),
        spectral_random_state=clustering_yaml.get('spectral', {}).get('random_state', 42),
        
        
        # Processing parameters
        use_standardization=clustering_yaml.get('use_standardization', False),
        save_visualizations=clustering_yaml.get('save_visualizations', True),
        max_entities_for_viz=clustering_yaml.get('max_entities_for_viz', 5000)
    )
    
    # Base directory for embeddings (from config)
    storage_base_dir = os.path.join(config['paths']['output'], "embeddings")
    output_dir = config['paths']['output']
    
    print(f"🔧 Configuration loaded from YAML:")
    print(f"   Embeddings folder: {clustering_config.embeddings_folder_name}")
    print(f"   Storage base directory: {storage_base_dir}")
    print(f"   Output directory: {output_dir}")
    print(f"   Embeddings type: {clustering_config.use_embeddings_type}")
    print(f"   Clustering method: {clustering_config.clustering_method}")
    print(f"   UMAP components: {clustering_config.umap_n_components}")
    
    if clustering_config.clustering_method == "hdbscan":
        print(f"   Min cluster size: {clustering_config.hdbscan_min_cluster_size}")
        print(f"   Min samples: {clustering_config.hdbscan_min_samples}")
    else:
        print(f"   Number of clusters: {clustering_config.kmeans_n_clusters}")
    
    # Verify embeddings folder exists
    embeddings_path = Path(storage_base_dir) / clustering_config.embeddings_folder_name
    if not embeddings_path.exists():
        print(f"❌ Error: Embeddings folder not found at: {embeddings_path}")
        print(f"   Available folders in {storage_base_dir}:")
        base_path = Path(storage_base_dir)
        if base_path.exists():
            available_folders = list(base_path.glob("embeddings_*"))
            if available_folders:
                for folder in sorted(available_folders, reverse=True):  # Show newest first
                    print(f"     📁 {folder.name}")
                
                # Suggest using the most recent folder
                most_recent = max(available_folders, key=lambda x: x.name)
                print(f"\n💡 Suggestion: Update your config to use the most recent folder:")
                print(f"   embeddings_folder_name: \"{most_recent.name}\"")
            else:
                print(f"     No embeddings folders found!")
        else:
            print(f"     Base directory does not exist: {storage_base_dir}")
    
    # Initialize clusterer
    print(f"\n🚀 Initializing EmbeddingClusterer...")
    try:
        clusterer = EmbeddingClusterer(clustering_config, output_dir)
    except Exception as e:
        print(f"❌ Error initializing clusterer: {e}")
    
    try:
        # Run clustering
        print(f"\n🔄 Starting clustering process...")
        results = clusterer.cluster_embeddings(storage_base_dir)
        
        # Save the original clustering config separately
        config_params_path = clusterer.results_dir / "input_config.json" 
        with open(config_params_path, 'w', encoding='utf-8') as f:
            json.dump(clustering_yaml, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ Clustering completed successfully!")
        print(f"📂 Results directory: {clusterer.cluster_dir}")
        
        # Show basic results summary
        summary = results['clustering_summary']
        print(f"\n📊 CLUSTERING RESULTS:")
        print(f"   Total entities processed: {summary['total_entities']}")
        print(f"   Number of clusters found: {summary['n_clusters']}")
        if summary['n_noise_points'] > 0:
            print(f"   Noise/outlier points: {summary['n_noise_points']}")
        print(f"   Successfully clustered: {summary['total_entities'] - summary['n_noise_points']}")
        print(f"   Largest cluster size: {summary['largest_cluster_size']}")
        if summary['smallest_cluster_size'] > 0:
            print(f"   Smallest cluster size: {summary['smallest_cluster_size']}")
        
        # Show quality metrics if available
        if summary['quality_metrics']:
            print(f"\n📈 QUALITY METRICS:")
            for metric, value in summary['quality_metrics'].items():
                print(f"   {metric}: {value:.4f}")
        
        # Show file structure
        print(f"\n📁 Generated file structure:")
        def print_tree(path, prefix="", max_depth=2, current_depth=0):
            if current_depth >= max_depth or not path.exists():
                return
            try:
                items = sorted(path.iterdir(), key=lambda x: (x.is_file(), x.name))
                for i, item in enumerate(items):
                    is_last = i == len(items) - 1
                    current_prefix = "└── " if is_last else "├── "
                    print(f"{prefix}{current_prefix}{item.name}")
                    if item.is_dir() and current_depth < max_depth - 1:
                        next_prefix = prefix + ("    " if is_last else "│   ")
                        print_tree(item, next_prefix, max_depth, current_depth + 1)
            except PermissionError:
                pass
        
        print(f"📁 {clusterer.cluster_dir.name}/")
        print_tree(clusterer.cluster_dir, "")
        
        # Show top clusters
        cluster_mapping = results['cluster_mapping']
        print(f"\n🗂️ TOP CLUSTERS:")
        top_clusters = sorted([(k, len(v)) for k, v in cluster_mapping.items() if k != '-1'], 
                            key=lambda x: x[1], reverse=True)
        
        for i, (cluster_id, size) in enumerate(top_clusters[:5]):  # Show top 5 clusters
            sample_entities = [e['entity_name'] for e in cluster_mapping[cluster_id][:3]]
            print(f"   🏷️ Cluster {cluster_id}: {size} entities")
            print(f"      Sample: {', '.join(sample_entities)}")
        
        # Save a simple cluster summary for quick reference - FIXED VERSION
        simple_summary = {
            'cluster_folder': clusterer.cluster_dir.name,
            'input_embeddings_folder': clustering_config.embeddings_folder_name,
            'total_entities': summary['total_entities'],
            'n_clusters': summary['n_clusters'],
            'clustering_method': clustering_config.clustering_method,
            'embeddings_type': clustering_config.use_embeddings_type,
            'created_at': datetime.now().isoformat(),
            'key_files': {
                'enhanced_master_index': str(clusterer.results_dir / "enhanced_master_index.json"),
                'cluster_mapping': str(clusterer.results_dir / "cluster_mapping.json"),
                'complete_results': str(clusterer.results_dir / "clustering_results.json")
            },
            'largest_clusters': top_clusters[:10]
        }
        
        summary_path = clusterer.cluster_dir / "quick_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(simple_summary, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 KEY OUTPUT FILES:")
        print(f"   📄 enhanced_master_index.json - Main tracking file with cluster info")
        print(f"   📄 cluster_mapping.json - Entities grouped by cluster")
        print(f"   📄 clustering_results.json - Complete metadata and statistics")
        print(f"   📄 quick_summary.json - Quick reference summary")
        if clustering_config.save_visualizations:
            print(f"   📊 clustering_overview.png - Visual analysis")
        
        print(f"\n✨ Clustering complete! Results saved to: {clusterer.cluster_dir}")
        
    except Exception as e:
        print(f"❌ Error during clustering: {e}")
        import traceback
        traceback.print_exc()
        
        # Provide debugging information
        print(f"\n🔍 DEBUGGING INFORMATION:")
        print(f"   Config file path: {relative_config_path}")
        print(f"   Config exists: {os.path.exists(relative_config_path)}")
        print(f"   Storage base dir: {storage_base_dir}")
        print(f"   Storage base exists: {os.path.exists(storage_base_dir)}")
        print(f"   Embeddings folder: {clustering_config.embeddings_folder_name}")
        print(f"   Expected path: {embeddings_path}")


if __name__ == "__main__":
    main()