import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from umap import UMAP


class DimRed():

    def __init__(
        self,
        n_components: int = 32,
        rescale: bool = False,
        random_state: int = 42,
    ):
        self.n_components = n_components
        self.rescale = rescale
        self.random_state = random_state
        self.pca = None

    def run(self, embeddings):
        if self.rescale:
            x = StandardScaler().fit_transform(embeddings)
        else:
            x = embeddings

        self.pca = PCA(
            n_components=self.n_components,
            random_state=self.random_state
        ).fit(x)

        return self.pca.transform(embeddings)
    
    def transform(self, embeddings):
        if self.pca is None:
            raise ValueError("PCA model has not been fitted yet. Please run 'run' method first.")
        return self.pca.transform(embeddings)

class Project():

    def __init__(self, random_state: int = 42, umap = None):
        self.random_state = random_state
        self.umap = umap

    def spherical_to_cartesian(self, spherical: np.ndarray):
        x = np.sin(spherical[:, 0]) * np.cos(spherical[:, 1])
        y = np.sin(spherical[:, 0]) * np.sin(spherical[:, 1])
        z = np.cos(spherical[:, 0])
        return np.stack((x, y, z), axis=1)
    
    def fit(self, embeddings):
        # 2D spherical space using haversine output
        self.umap = UMAP(
            n_components=2,
            n_neighbors=15,
            output_metric='haversine',
            random_state=self.random_state,
            n_jobs=1,
        ).fit(embeddings)

    def run(self, embeddings):
        if self.umap is None:
            self.fit(embeddings)

        flat_2d = self.umap.transform(embeddings)
        spherical = self.spherical_to_cartesian(flat_2d)

        return flat_2d, spherical