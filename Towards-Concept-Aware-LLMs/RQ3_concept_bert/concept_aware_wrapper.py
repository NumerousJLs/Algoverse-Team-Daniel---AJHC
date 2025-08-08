import sys
import os
from typing import Dict, Any
from transformers import BertTokenizer, BertForMaskedLM, BertModel
import torch
import numpy as np
from collections import defaultdict

# Add the current directory to the path so we can import concept_bert_utilities
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from concept_bert_utilities import (
    get_bert_completion, 
    get_aggr_data, 
    drop_sparse_completions,
    get_embd_dim_red,
    get_agglo_clusters,
    cluster_processing,
    get_ranked_clusters
)

# Initialize BERT model and tokenizer (this will be done once when the module is imported)
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
pred_mlm = BertForMaskedLM.from_pretrained("bert-base-uncased")
pred_mlm.eval()
embd_lm = BertModel.from_pretrained("bert-base-uncased", output_hidden_states=True)
embd_lm.eval()

def concept_aware_predict(input_data: Dict[str, Any]) -> str:
    """
    A function that uses the concept-aware BERT approach to predict masked words.
    This implements a simplified version of the concept_bert_main.py pipeline.
    """
    text = input_data.get("input", "")
    
    if "[MASK]" not in text:
        return "no_mask_found"
    
    try:
        # Step 1: Get BERT's top completion
        result = get_bert_completion(text, pred_mlm, embd_lm, tokenizer, topk=1)
        if isinstance(result, str):
            # Extract just the predicted word from the full sentence
            original_parts = text.split("[MASK]")
            if len(original_parts) == 2:
                before_mask = original_parts[0]
                after_mask = original_parts[1]
                predicted_word = result
                if before_mask:
                    predicted_word = predicted_word.replace(before_mask, "", 1)
                if after_mask:
                    predicted_word = predicted_word.replace(after_mask, "", 1)
                top_comp = predicted_word.strip()
            else:
                top_comp = result
        else:
            top_comp = "unknown"
        
        # Step 2: Create simple paraphrases (simplified version)
        # In the original, this uses WordTune API, but we'll create simple variations
        completed_sentence = text.replace("[MASK]", top_comp)
        
        # Create simple paraphrases by changing articles and adding context
        paraphrases = [text]  # Original sentence
        if text.startswith("The "):
            paraphrases.append(text.replace("The ", "A "))
        elif text.startswith("A "):
            paraphrases.append(text.replace("A ", "The "))
        
        # Add some context variations
        paraphrases.append(f"This {text.split('[MASK]')[1]}")
        paraphrases.append(f"Here is {text.split('[MASK]')[1]}")
        
        # Step 3: Get aggregated completions from all paraphrases
        completions_agg, weights_agg, embeddings_agg, rankings_agg, completions_counter = get_aggr_data(
            paraphrases, pred_mlm, embd_lm, tokenizer, topk=10)  # Use top 10 for efficiency
        
        # Step 4: Drop sparse completions
        drop_ratio = 0.3  # Drop 30% of sparse completions
        n_drop = int(len(paraphrases) * drop_ratio)
        
        # Create a simple stopwords set
        stopwords_set = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by"}
        
        completions_list, embeddings_list, completion2weight, completion2embeddings, completion2rank, completion2rep = \
            drop_sparse_completions(n_drop, completions_counter, stopwords_set,
                                    completions_agg, weights_agg, embeddings_agg, rankings_agg)
        
        # Step 5: Reduce dimensionality
        embeddings_agg_reduced, completion2embeddings_red = get_embd_dim_red(
            "pca", embeddings_list, completions_agg, 10)  # Reduce to 10 dimensions
        
        # Step 6: Cluster the completions
        clusters, normalized_dist_mat, trained_cluster_algo = get_agglo_clusters(
            completion2embeddings_red, completions_list, completion2rank, 
            rank_weight=0.5, dist_func="cosine_similarity")
        
        # Step 7: Process clusters and get ranked results
        cluster2word_dict, cluster2weight_dict, cluster2rank_dict, cluster2rep_dict, cluster2best_comp_dict = \
            cluster_processing(clusters, completions_list, completion2weight,
                               completion2rank, completion2rep, 10, alpha=0.7)
        
        # Step 8: Rank clusters and get the best prediction
        keys = list(cluster2word_dict.keys())
        weights = [0.7 * cluster2weight_dict[label_key] + 0.3 * cluster2rep_dict[label_key] for label_key in keys]
        sorted_keys = [label_key for _, label_key in sorted(zip(weights, keys), reverse=True)]
        
        # Get the best completion from the top-ranked cluster
        if sorted_keys and cluster2best_comp_dict[sorted_keys[0]]:
            best_prediction = cluster2best_comp_dict[sorted_keys[0]]
            return best_prediction
        else:
            # Fallback to original BERT prediction
            return top_comp
            
    except Exception as e:
        return f"error: {str(e)}"
