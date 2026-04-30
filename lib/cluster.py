from sklearn.cluster import KMeans as SKLearnKMeans


class KMeans():

    def __init__(
        self,
        n_clusters: int = 15,
        random_state: int = 42,
    ):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.clustering_model = None

    def run(self, embeddings):
        self.clustering_model = SKLearnKMeans(
            n_clusters=self.n_clusters,
            n_init='auto',
            random_state=self.random_state,
        ).fit(embeddings)
        cluster_labels = self.clustering_model.labels_
        return cluster_labels
