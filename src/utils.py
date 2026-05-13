import json
import os
import requests
from openai import APIError, RateLimitError
from io import BytesIO
from PIL import Image
import re
from dotenv import load_dotenv
from bs4 import BeautifulSoup as bs
import time
import base64
import random
import torch
import openai
import anthropic
import functools
from anthropic import Anthropic, AsyncAnthropic, AnthropicFoundry, AsyncAnthropicFoundry
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, AutoProcessor, Qwen3VLForConditionalGeneration, AutoModel, AutoModelForImageTextToText
from tqdm import tqdm
from langchain_openai.chat_models import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
import asyncio
from typing import List, Any, Optional
from openai import InternalServerError, APIConnectionError, APITimeoutError
import yaml
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)
from abc import abstractmethod
from tenacity.asyncio import AsyncRetrying
from qwen_vl_utils import process_vision_info

from enum import Enum



def exponential_backoff(func, *args, max_retries=100, delay=1):
    cnt = 0
    while cnt < max_retries:
        try:
            return func(*args)
        except RateLimitError as e:
            time.sleep(delay)
            delay *= 2
            cnt += 1
        except Exception as e:
            print(e)
            break
    raise Exception(f"Failed to execute {func.__name__} after {max_retries} retries.")

def load_data(data_path):
    with open(data_path, 'r') as file:
        data = json.load(file)
    return data

def load_image(image_file):

    if image_file.startswith('http://') or image_file.startswith('https://'):
        response = requests.get(image_file)
        image = Image.open(BytesIO(response.content))
    else:
        image = Image.open(image_file)
    return image


def add_item_to_json(file_path, new_item):
    if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
        with open(file_path) as file:
            data = json.load(file)
    else:
        with open(file_path, 'w') as json_file:
            json.dump([], json_file)
        data = []
    if isinstance(new_item,list):
        data.extend(new_item)
    else:
        data.append(new_item)
    
    with open(file_path, 'w') as file:
        json.dump(data, file, indent=4)
        

def load_config(config_path: str):
    with open(config_path, 'r') as file:
        return yaml.load(file, Loader=yaml.FullLoader)


def clean_response(response):
    # response = re.sub(r"([a-zA-Z])'(s|t|m|r|ve|d|ll)", r"\1'\2", response)
    # response = response.replace("'", '"')
    # response = re.sub(r"^```json|```$", "", response, flags=re.MULTILINE)
    response = response.strip()
    # response = re.sub(r"^``(?:json\text\markdown)?\s\n?", "", response)
    # response = re.sub(r"\n?```\s$", "", response)
    

    return response


def _question_and_images_from_openai_multimodal_prompt(prompt: List[dict]) -> tuple[str, List[Any]]:
    """First user message: text block + optional image blocks (HF ``image`` or OpenAI ``image_url``)."""
    if len(prompt) < 2:
        return "", []
    content = prompt[1].get("content")
    if not isinstance(content, list) or not content:
        return "", []
    first = content[0]
    if isinstance(first, dict) and first.get("type") == "text":
        question = str(first.get("text", ""))
    else:
        question = str(first) if first is not None else ""
    image_paths: List[Any] = []
    for item in content[1:]:
        if not isinstance(item, dict):
            continue
        if "image" in item:
            image_paths.append(item["image"])
        elif item.get("type") == "image_url":
            iu = item.get("image_url")
            if isinstance(iu, dict):
                image_paths.append(iu.get("url"))
            elif iu is not None:
                image_paths.append(iu)
    return question, image_paths


def normalize_chat_model_response(response: Any) -> Optional[str]:
    """Stringify ChatOpenAI.invoke() results (AIMessage, structured Pydantic model, or str)."""
    if response is None:
        return None
    model_dump_json = getattr(response, "model_dump_json", None)
    if callable(model_dump_json):
        return model_dump_json(ensure_ascii=False)
    content = getattr(response, "content", None)
    if isinstance(content, str):
        return clean_response(content)
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return clean_response("\n".join(parts)) if parts else None
    if content is not None:
        return clean_response(str(content))
    return clean_response(str(response))


def pil_to_base64(image: Image.Image, fmt: str = "JPEG", max_size: int = 1024) -> str:
    image = image.copy()
    # image.thumbnail((max_size, max_size))
    buf = BytesIO()

    # Ensure it's JPEG-compatible mode
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    image.save(buf, format=fmt, quality=95)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def base64_str_to_pil(b64_str: str) -> Image.Image:
    new_b64_str = b64_str.split("base64,")[-1]
    return Image.open(BytesIO(base64.b64decode(new_b64_str)))


def process_images(images: List[Image.Image], mode):
    if mode == 'encode':
        return [pil_to_base64(image) for image in images]
    elif mode == 'decode':
        return [base64_str_to_pil(image) for image in images]
    else:
        raise ValueError(f"Invalid mode: {mode}")
    


def encode_image(image_path):
    """Encodes an image to Base64 for OpenAI API."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')
    
    
def sample_to_dict(sample):
    d = {}
    for k, v in vars(sample).items():
        if isinstance(v, list) and v and isinstance(v[0], Image.Image):
            d[k] = [img for img in v]
        elif isinstance(v, Enum):
            d[k] = v.value
        else:
            d[k] = v
    return d


def create_message(provider_name='', system=None, prompt=None, image_paths: Optional[List[str]] = None):
    message = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt,
                }
            ]
        }
    ]

    if system:
        message.insert(0, {
            "role": "system",
            "content": system
        })

    if image_paths:
        for image_path in image_paths:
            
            if provider_name == 'openai':
                base64_image = encode_image(image_path)
                message[1]["content"].append({
                    "type": "image",
                    "image": 
                        f"data:image/jpeg;base64{base64_image}"
                })
            elif provider_name == 'hf':
                message[1]["content"].append({
                    "type": "image",
                    "image": image_path
                })
            else:
                raise ValueError(f"Unsupported provider: {provider_name}")

    return message


def async_retry(max_attempts: int = 5):
    def decorator(func):
        async def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_attempts):
                try:
                    return await func(*args, **kwargs)
                except (
                    openai.InternalServerError,
                    openai.RateLimitError,
                    openai.APIConnectionError,
                    openai.APITimeoutError,
                ) as e:
                    last_exception = e
                    wait_time = min(2 ** attempt, 120)
                    await asyncio.sleep(wait_time)
            raise last_exception
        return wrapper
    return decorator
    

@async_retry(max_attempts=5)
async def ainvoke_with_retry(
    model,
    messages: List
) -> Any:
    "Async invoke with retry"
    return await model.ainvoke(messages)


async def invoke_with_retry_async(model, messages):
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=120),
        retry=retry_if_exception_type((
            openai.InternalServerError, 
            openai.RateLimitError,
            openai.APIConnectionError,
            openai.APITimeoutError,
        ))
    ):
        with attempt:
            return await model.ainvoke(messages)


def retry(max_attempts: int = 5):
    def decorator(func):
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except (
                    openai.InternalServerError,
                    openai.RateLimitError,
                    openai.APIConnectionError,
                    openai.APITimeoutError,
                ) as e:
                    last_exception = e
                    wait_time = min(2 ** attempt, 120)
                    print(f"Attempt {attempt + 1}/{max_attempts} failed: {e}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
            raise last_exception
        return wrapper
    return decorator

@retry(max_attempts=5)
def invoke_with_retry(model, messages: List) -> Any:
    return model.invoke(messages)

class ModelHandler:
    
    @abstractmethod
    def __generate_response(self, system: str, prompt: str):
        pass


class OpenAIModelHandler(ModelHandler):
    def __init__(
        self,
        model_name="gpt-4.1",
        provider_name="azure",
        model_configs=None,
        structured_output: Optional[Any] = None,
        structured_output_kwargs: Optional[dict] = None,
    ):
        super(OpenAIModelHandler, self).__init__()
        self.model_name = model_name
        self.model_configs = model_configs or {}
        self.structured_output = structured_output

        if provider_name == 'azure':
            base_model = ChatOpenAI(
                model=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
                api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                base_url=os.getenv("AZURE_OPENAI_API_INSTANCE_NAME") + 'openai/v1/',
                **self.model_configs
            )
        elif provider_name in ('openai', 'vllm'):
            base_model = ChatOpenAI(
                model=model_name,
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_API_INSTANCE_NAME"),
                **self.model_configs
            )
        else:
            raise ValueError(f"Unsupported provider: {provider_name}")

        if structured_output is not None:
            so_kwargs = structured_output_kwargs or {}
            self.model = base_model.with_structured_output(structured_output, **so_kwargs)
        else:
            self.model = base_model

    def generate_response(self, prompt: List[dict]):
        
        # messages=[
        #     SystemMessage(content=system),
        #     HumanMessage(content=prompt)
        # ]

        question, image_paths = _question_and_images_from_openai_multimodal_prompt(prompt)
        try: 
            # response = await ainvoke_with_retry(self.model, prompt)
            response = invoke_with_retry(self.model, prompt)

            cleaned_response = normalize_chat_model_response(response)
            
            results = {
                'question': question,
                'image_paths': image_paths,
                'response': cleaned_response,
                'error': None
            }
        except Exception as e:
            results = {
                'question': question,
                'image_paths': image_paths,
                'response': None,
                'error': str(e)
            }
        return results



class HFModelHandler(ModelHandler):
    def __init__(self, model_name="Qwen/Qwen2.5-7B-Instruct", model_configs=None):
        super(HFModelHandler, self).__init__()
        self.model_name = model_name
        self.model_configs = model_configs
        if 'Qwen3-VL' in self.model_name:
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_name,
                dtype="auto",
                device_map=torch.cuda.current_device(),
                attn_implementation="flash_attention_2", # flash_attention_2, eager
            )
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_name,
                dtype="auto",
                device_map=torch.cuda.current_device(),
                attn_implementation="flash_attention_2", # flash_attention_2, eager
            )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        self.processor = AutoProcessor.from_pretrained(model_name)
        
    def _encode(self, prompt: List[dict], add_gen: bool = True):
        
        input_dict = None
        if self.model_name in ['Qwen2.5-VL', 'Qwen3-VL']:
            text = self.processor.apply_chat_template(
                prompt,
                tokenize=False,
                add_generation_prompt=add_gen
            )
            
            image_inputs, _ = process_vision_info(prompt)
            
            input_dict = self.processor(
                text=[text],
                images=image_inputs,
                # images=None,
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)
            
        
        else:
            
            text = self.tokenizer.apply_chat_template(
                prompt,
                tokenize=False,
                add_generation_prompt=add_gen
            )
            
            input_dict = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        
        return input_dict

    
    def _decode(self, input_dict, generated_ids):
        
        response = None
        generated_ids_trimmed = [
            out_ids[len(in_ids):] 
            for in_ids, out_ids in zip(input_dict.input_ids, generated_ids)
        ]
        
        if 'Qwen' in self.model_name:
            response = self.processor.batch_decode(
                generated_ids_trimmed, 
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )
        else:
            response = self.tokenizer.batch_decode(generated_ids_trimmed, skip_special_tokens=True)
        
        return clean_response(response[0]) if response is not None else None
            
    def generate_response(self, prompt: List[dict], full_prompt: bool = True):
        
        # messages = [
        #     {"role": "system", "content": system},
        #     {"role": "user", "content": prompt}
        # ]
        images = None
        all_attentions = None
        full_input_dict = None
        
        input_dict = self._encode(prompt, add_gen=True)
        generated_ids = self.model.generate(
            **input_dict,
            **self.model_configs
        )
        cleaned_response = self._decode(input_dict, generated_ids)

        # Full prompt
        
        if full_prompt:
            full_prompt = prompt.copy()
            full_prompt.append(
                {
                    "role": "assistant",
                    "content": cleaned_response
                }
            )
            
            full_input_dict = self._encode(full_prompt, add_gen=False)
            
            # Get attention weights
            extra = {k: full_input_dict[k] for k in ("pixel_values", "image_grid_thw") if k in full_input_dict}
            with torch.no_grad():
                out = self.model(
                    input_ids=full_input_dict["input_ids"],
                    attention_mask=full_input_dict.get("attention_mask"),
                    output_attentions=True,
                    use_cache=False,
                    **extra
                )
                # out.attentions: tuple[L] each [B, H, S, S]  →  stack to [L, H, S, S]
                all_attentions = torch.stack([a[0] for a in out.attentions], dim=0).float()
        
        results = {
            'question': prompt[1]['content'][-1]['text'],
            'image_paths': [item['image'] for item in prompt[1]['content'][:-1]],
            'all_attentions': all_attentions,
            'full_input_dict': full_input_dict,
            'prompt_length': input_dict['input_ids'].shape[1],
            'response': cleaned_response,
            'error': None
        }
        return results
    


def retry_anthropic(max_attempts: int = 5):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except (
                    anthropic.InternalServerError,
                    anthropic.RateLimitError,
                    anthropic.APIConnectionError,
                    anthropic.APITimeoutError,
                    anthropic.APIStatusError,
                ) as e:
                    last_exception = e
                    wait_time = min(2 ** attempt, 120)
                    time.sleep(wait_time)
            raise last_exception
        return wrapper
    return decorator


@retry_anthropic(max_attempts=5)
def invoke_with_retry_anthropic(client, messages: List, configs: dict) -> Any:
    "Async invoke with retry"
    return client.messages.create(
        system="You are a helpful assistant.",
        messages=messages,
        **configs
    )


    
class AnthropicModelHandler(ModelHandler):
    def __init__(self, model_configs=None):
        super(AnthropicModelHandler, self).__init__()
        self.model_name = os.getenv("AZURE_ANTHROPIC_DEPLOYMENT_NAME")
        self.model_configs = model_configs
        self.model_configs['model'] = self.model_name
        self.model = Anthropic(
            api_key=os.getenv("AZURE_ANTHROPIC_API_KEY"),
            base_url=os.getenv("AZURE_ANTHROPIC_API_ENDPOINT"),
            
        )
    
    def generate_response(self, prompt: List[dict]):
        
        error = None
        try: 
            response = invoke_with_retry_anthropic(self.model, prompt, self.model_configs)
            model_response = response.content
            print(f"Model response: {model_response}")
            cleaned_response = clean_response(model_response) if model_response is not None else None
            print(cleaned_response)
        except Exception as e:
            cleaned_response = None
            error = str(e)
            print(f"Error: {error}")
        
        
        if len(prompt) == 1:
            question = prompt[0]['content']
        else:
            question = prompt[1]['content'][-1]['text']
        
        results = {
            'question': question,
            'image_paths': [item['image'] for item in prompt[1]['content'][:-1]],
            'response': cleaned_response,    
            'error': error
        }
        return results
    
    