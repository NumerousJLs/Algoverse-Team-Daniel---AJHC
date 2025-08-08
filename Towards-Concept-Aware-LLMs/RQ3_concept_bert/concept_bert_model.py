import sys
import os
from typing import Dict, Any
from transformers import BertTokenizer, BertForMaskedLM
import torch

# Add the current directory to the path so we can import concept_bert_utilities
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from concept_bert_utilities import get_bert_completion

# Initialize BERT model and tokenizer (this will be done once when the module is imported)
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertForMaskedLM.from_pretrained("bert-base-uncased")
model.eval()

def concept_bert_predict(input_data: Dict[str, Any]) -> str:
    """
    A function that uses BERT to predict masked words.
    This can be used with the benchmark harness.
    """
    text = input_data.get("input", "")
    
    if "[MASK]" not in text:
        return "no_mask_found"
    
    try:
        # Get the top completion from BERT
        result = get_bert_completion(text, model, model, tokenizer, topk=1)
        
        # When topk=1, get_bert_completion returns the full sentence with [MASK] replaced
        if isinstance(result, str):
            # Extract just the predicted word by comparing original and result
            original_parts = text.split("[MASK]")
            if len(original_parts) == 2:
                # Find what was inserted between the parts
                before_mask = original_parts[0]
                after_mask = original_parts[1]
                
                # Remove the before and after parts from the result to get just the predicted word
                predicted_word = result
                if before_mask:
                    predicted_word = predicted_word.replace(before_mask, "", 1)
                if after_mask:
                    predicted_word = predicted_word.replace(after_mask, "", 1)
                
                return predicted_word.strip()
            else:
                return result
        else:
            return "unexpected_result_format"
            
    except Exception as e:
        return f"error: {str(e)}"
