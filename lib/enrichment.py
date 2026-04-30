from scipy.stats import hypergeom
import pandas as pd

# Define hypergeometric test function
def calculate_hypergeometric_pvalue(cluster_size, category_in_cluster, total_papers, category_total):
    """Calculate hypergeometric p-value for enrichment"""
    if category_in_cluster == 0 or cluster_size == 0:
        return 1.0
    
    # Hypergeometric test
    p_value = hypergeom.sf(
        category_in_cluster - 1,
        total_papers,
        category_total,
        cluster_size
    )
    
    return p_value

def calculate_fold_enrichment(cluster_size, category_in_cluster, total_papers, category_total):
    """Calculate fold enrichment"""
    if category_in_cluster == 0 or cluster_size == 0:
        return 0.0
    
    observed_freq = category_in_cluster / cluster_size
    expected_freq = category_total / total_papers
    
    if expected_freq == 0:
        return 0.0
    
    return observed_freq / expected_freq


# Calculate enrichment for each cluster-subfield pair
def calculate_enrichments(df, cluster_col, ground_truth_col):
    enrichments = []
    total_papers = len(df)

    for cluster_id in df[cluster_col].unique():
        cluster_mask = df[cluster_col] == cluster_id
        cluster_size = cluster_mask.sum()

        cluster_subfields = df[ground_truth_col][cluster_mask]  # true_labels should be subfield values
        
        for subf in cluster_subfields.unique():
            category_in_cluster = (cluster_subfields == subf).sum()
            category_total = (df[ground_truth_col] == subf).sum()
            
            if category_in_cluster == 0:
                continue
            
            p_value = calculate_hypergeometric_pvalue(
                cluster_size, category_in_cluster, total_papers, category_total
            )
            
            fold_enrichment = calculate_fold_enrichment(
                cluster_size, category_in_cluster, total_papers, category_total
            )
            
            pct_of_cluster = (category_in_cluster / cluster_size) * 100
            
            enrichments.append({
                'cluster': cluster_id,
                'subfield': subf,
                'p_value': p_value,
                'fold_enrichment': fold_enrichment,
                'pct_of_cluster': pct_of_cluster,
                'category_in_cluster': category_in_cluster,
                'cluster_size': cluster_size
            })
    
    # Aggregate metrics for this combination
    return pd.DataFrame(enrichments)