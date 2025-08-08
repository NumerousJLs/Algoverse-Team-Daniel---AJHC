import sys
import os
from typing import Dict, Any
from transformers import BertTokenizer, BertForMaskedLM, BertModel
import torch
import numpy as np
from collections import defaultdict

# Add the current directory to the path so we can import concept_bert_utilities
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from concept_bert_utilities import get_bert_completion

# Initialize BERT model and tokenizer (this will be done once when the module is imported)
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
pred_mlm = BertForMaskedLM.from_pretrained("bert-base-uncased")
pred_mlm.eval()
embd_lm = BertModel.from_pretrained("bert-base-uncased", output_hidden_states=True)
embd_lm.eval()

def simple_concept_aware_predict(input_data: Dict[str, Any]) -> str:
    """
    A simplified concept-aware BERT approach that uses multiple paraphrases
    to get better predictions.
    """
    text = input_data.get("input", "")
    
    if "[MASK]" not in text:
        return "no_mask_found"
    
    try:
        # Create multiple paraphrases of the input sentence
        paraphrases = [text]  # Original sentence
        
        # Add variations by changing articles
        if text.startswith("The "):
            paraphrases.append(text.replace("The ", "A "))
        elif text.startswith("A "):
            paraphrases.append(text.replace("A ", "The "))
        
        # Add context variations
        if " is a " in text:
            paraphrases.append(text.replace(" is a ", " can be a "))
            paraphrases.append(text.replace(" is a ", " represents a "))
        
        # Get predictions from all paraphrases
        all_predictions = []
        all_weights = []
        
        for paraphrase in paraphrases:
            try:
                result = get_bert_completion(paraphrase, pred_mlm, embd_lm, tokenizer, topk=5)
                
                if isinstance(result, str):
                    # Extract the predicted word
                    original_parts = paraphrase.split("[MASK]")
                    if len(original_parts) == 2:
                        before_mask = original_parts[0]
                        after_mask = original_parts[1]
                        predicted_word = result
                        if before_mask:
                            predicted_word = predicted_word.replace(before_mask, "", 1)
                        if after_mask:
                            predicted_word = predicted_word.replace(after_mask, "", 1)
                        all_predictions.append(predicted_word.strip())
                        all_weights.append(1.0)  # Equal weight for now
                else:
                    # Handle tuple return (completions, weights, embeddings)
                    completions, weights, _ = result
                    for i, completion in enumerate(completions[:3]):  # Take top 3
                        all_predictions.append(completion)
                        all_weights.append(float(weights[i]))
                        
            except Exception as e:
                continue
        
        if not all_predictions:
            return "no_predictions"
        
        # Count predictions and return the most common one
        prediction_counts = defaultdict(float)
        for pred, weight in zip(all_predictions, all_weights):
            prediction_counts[pred] += weight
        
        # Return the prediction with highest weighted count
        best_prediction = max(prediction_counts.items(), key=lambda x: x[1])[0]
        return best_prediction
            
    except Exception as e:
        return f"error: {str(e)}"
