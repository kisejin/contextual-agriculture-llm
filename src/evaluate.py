#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluation script.
"""

import argparse
from pathlib import Path


import sys
sys.path.append('../')
from pydantic import BaseModel, Field
import json
import multiprocessing as mp
import os
from alive_progress import alive_bar
from tqdm import tqdm
import time
from datasets import Dataset
import multiprocessing
import copy
from itertools import islice
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import datetime
from zoneinfo import ZoneInfo
from src.utils import process_images, pil_to_base64, sample_to_dict
# from src.utils_vis_tokens import find_all_image_ranges, raw_attention_multi, attention_rollout_multi, visualize_comparison, visualize_per_token, visualize_image_importance_bar, save_token_attention_json, compute_image_relevance_scores
# from src.identify_multi_image import classify_image_relevance



class ScoreEvaluationIdentification:
    pass

class ScoreEvaluationManagementGuidance:
    pass

class Generate:
    def __init__(
        self,
        dataset,
        model,
        model_name,
        output_folder,
        output_file,
        num_processes=None,
        num_size=1,
    ):
        self.dataset = dataset
        self.model = model
        self.output_dir = output_folder

        self.num_processes = num_processes if num_processes is not None else os.cpu_count()
        self.num_size = num_size
        
        model_folder_name = model_name.split('/')[-1]
        self.output_folder = os.path.join(self.output_dir, model_folder_name)
        # Create all parent directories + the folder in one call
        os.makedirs(self.output_folder, exist_ok=True)
        self.output_file = os.path.join(self.output_folder, output_file)
        
    
    # Function to handle item processing
    def process_item(self, item, find_tokens_attr: bool = False, top_k_tokens: int = 8):
        print(f"Processing {item['id']}")
        print(f"System: {item.get('messages', None)[0]['content']}")
        print(f"Prompt: {item.get('messages', None)[1:]}")
        response = self.model.generate_response(
            # system=item.get('messages', None)[0]['content'],
            prompt=item.get('messages', None),
            full_prompt=find_tokens_attr
        )
 
        print(f'item: {item}')
        item_save = {k: v for k, v in item.items()}
        item_save['error'] = response.get('error', None)
        item_save['response'] = response.get('response', None)
        
        
        sample = sample_to_dict(item_save.pop('sample', None))
        item_save = {**item_save, **sample}
        item_save.pop('config', None)
        item_save.pop('messages', None)
        images = item_save.pop('images', None)
        item_id = item_save.get('id', None)
        full_input_dict = response.get('full_input_dict', None)
        prompt_length = response.get('prompt_length', None)
        all_attentions = response.get('all_attentions', None)
        
        # vis_tokens_dir = None
        # if find_tokens_attr:
        #     image_grid_thw = full_input_dict.get("image_grid_thw", None)
        #     print(f"image_grid_thw: {image_grid_thw}")
        #     print(f'images: {images}')
        #     ranges = find_all_image_ranges(full_input_dict["input_ids"][0], self.model.processor, image_grid_thw)
            
        #     # Raw attention
        #     raw_attention = raw_attention_multi(all_attentions, prompt_length, ranges)
            
        #     # Attention rollout
        #     roll = attention_rollout_multi(all_attentions, prompt_length, ranges)
            
        #     method_results: dict[str, dict[int, np.ndarray]] = {
        #         "Raw Attention":     raw_attention,
        #         "Attention Rollout": roll,
        #     }
            
        #     # ── Decode generated tokens for per-token plot labels ──────────────────
        #     gen_ids    = full_input_dict["input_ids"][0, prompt_length:].tolist()
        #     gen_tokens = [self.model.processor.tokenizer.decode([i]) for i in gen_ids]
            
        #     # Check if the output directory exists
        #     vis_tokens_dir = self.output_dir + '/vis_tokens/id_' + item_id
        #     if not os.path.exists(vis_tokens_dir):
        #         os.makedirs(vis_tokens_dir)
                
        #     visualize_comparison(
        #         images, 
        #         item_save['question'], 
        #         item_save['response'], 
        #         ranges, 
        #         method_results,
        #         save_path=f"{vis_tokens_dir}/{item_id}_comparison.png",
        #     )
            
        #     item_save[f'{item_id}_comparison'] = f"{vis_tokens_dir}/{item_id}_comparison.png"
            
        #     for method_name, attn_dict in method_results.items():
        #         safe = method_name.lower().replace(" ", "_").replace("×", "x")
        #         visualize_per_token(
        #             images, 
        #             gen_tokens, 
        #             ranges, 
        #             method_name, 
        #             attn_dict,
        #             top_k=top_k_tokens,
        #             save_path=f"{vis_tokens_dir}/{item_id}_{safe}_per_token.png",
        #         )
        #         item_save[f'{item_id}_{safe}_per_token'] = f"{vis_tokens_dir}/{item_id}_{safe}_per_token.png"
            
        #     visualize_image_importance_bar(
        #         ranges, 
        #         method_results, 
        #         gen_tokens, 
        #         item_save['question'], 
        #         item_save['response'],
        #         top_k=top_k_tokens,
        #         save_path=f"{vis_tokens_dir}/{item_id}_image_importance.png",
        #     )
        #     item_save[f'{item_id}_image_importance'] = f"{vis_tokens_dir}/{item_id}_image_importance.png"
            
        #     save_file_json = save_token_attention_json(
        #         gen_tokens,
        #         ranges,
        #         method_results,
        #         save_dir=vis_tokens_dir,
        #         item_id=item_id,
        #         filter_whitespace=True,
        #     )
        #     item_save.update(save_file_json)
        #     if images is not None:
        #         if len(images) > 1:
        #             print(f"[RELEVANCE] Computing relevance for {len(images)} images")
        #             image_relevance_scores = compute_image_relevance_scores(
        #                 method_results=method_results,
        #                 ranges=ranges,
        #                 aggregation="mean"
        #             )
                    
        #             relevance_result = classify_image_relevance(
        #                 model_handler=self.model,
        #                 original_prompt=item.get('messages'),
        #                 answer=item_save['response'],
        #                 images=images,
        #                 attention_scores=image_relevance_scores,
        #             )
                    
        #             relevance_path = f"{vis_tokens_dir}/{item_id}_image_relevance.json"
        #             with open(relevance_path, "w", encoding='utf-8') as f:
        #                 json.dump(relevance_result, f, indent=2, ensure_ascii=False)
                        
        #             item_save['image_relevance'] = relevance_path
        #             item_save['image_relevance_data'] = relevance_result
                                   
        
        print(f"item_save: {item_save}")
        with open(self.output_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(item_save, ensure_ascii=False) + '\n')
        
        print(f"\n[DONE] All outputs saved to: {self.output_dir}")
        return item_id
    
    
    def generate(self, find_tokens_attr: bool = False, top_k_tokens: int = 8):
        new_data = self.dataset

        if self.num_size != -1:
            new_data = new_data[:self.num_size]
            
        
        
        # Check if the output file exists and read processed items
        processed_ids = set()
        if os.path.exists(self.output_file):
            with open(self.output_file, "r", encoding='utf-8') as f:
                for line in f:
                    try:
                        item = json.loads(line)
                        processed_ids.add(item['id'])
                    except json.JSONDecodeError:
                        # Handle potentially corrupt JSON lines
                        continue
        
        items_to_process = [item for item in new_data if item.get('id') not in processed_ids]
        print(f"Processing {len(items_to_process)} items.")
        
        
        if items_to_process:
            
            with alive_bar(len(items_to_process), title="Evaluating items", bar='smooth', spinner='waves', stats=True) as bar:
                for item in items_to_process:
                    bar.text = f"{datetime.datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y-%m-%d %H:%M:%S')} - INFO - Evaluating {item['id']}"
                    self.process_item(item, find_tokens_attr, top_k_tokens)
                    bar()
        
        print("Evaluation completed.")