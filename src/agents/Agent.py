from abc import ABC, abstractmethod
from .utils import *

import mimetypes
import os
from pathlib import Path

import warnings
warnings.filterwarnings("ignore")

import dotenv

SRC_DIR = Path(__file__).resolve().parents[1]
dotenv.load_dotenv(SRC_DIR / ".env", override=False)
dotenv.load_dotenv(SRC_DIR / ".env.local", override=True)


def _positive_int_env(name, default):
  value = os.getenv(name, str(default))
  try:
    value = int(value)
  except (TypeError, ValueError):
    value = default
  return value if value > 0 else None


class Agent(ABC):
  def __init__(self, name, model_name, **kwargs):
    self.name = name
    self.model_name = model_name
    self.config = kwargs
    self.api_model_name = kwargs.get("api_model") or os.getenv("OPENAI_MODEL") or model_name
    if name == "EvaluationAgent" or name == "VerificationAgent":
      self.model = None
    else:
      self.model = self._load_model(model_name)
    print(f"{name} loaded.")
    
    
  def _load_model(self, model_name):
    os.environ["CUDA_VISIBLE_DEVICES"] = self.config.get("cuda_device", "0")

    if model_name == "llama3_2":
      import torch
      from transformers import MllamaForConditionalGeneration, AutoProcessor
      model_id = "meta-llama/Llama-3.2-11B-Vision-Instruct"
      model = MllamaForConditionalGeneration.from_pretrained(
      model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
      )
      processor = AutoProcessor.from_pretrained(model_id)
      return model, processor

    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
      raise ValueError("OPENAI_API_KEY is not configured in src/.env or src/.env.local")

    base_url = os.getenv("OPENAI_BASE_URL") or None
    return OpenAI(
      api_key=api_key,
      base_url=base_url,
      timeout=float(os.getenv("OPENAI_TIMEOUT", "180")),
      max_retries=_positive_int_env("OPENAI_MAX_RETRIES", 3),
    )
    
  def t2t_generate(self, user_prompt, system_prompt="You are a helpful assistant."):
    
    model_name = self.model_name

    if model_name == "llama3_2":
      model, processor = self.model
      messages = [
          {"role": "system", "content": system_prompt},
          {"role": "user", "content": [
              {"type": "text", "text": user_prompt}
          ]}
      ]
      input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
      inputs = processor(
          None,
          input_text,
          add_special_tokens=False,
          return_tensors="pt"
          ).to(model.device)

      output = model.generate(**inputs, max_new_tokens=1000)
      response = processor.decode(output[:, inputs["input_ids"].shape[-1]:][0], skip_special_tokens=True)
      return response.strip()

    request = {
      "model": self.api_model_name,
      "messages": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
      ],
      "temperature": float(os.getenv("AGENT_TEMPERATURE", "0.7")),
    }
    max_tokens = _positive_int_env("AGENT_MAX_TOKENS", 8192)
    if max_tokens:
      request["max_tokens"] = max_tokens
    thinking_mode = os.getenv("AGENT_THINKING")
    if self.model_name.startswith("deepseek-") and thinking_mode:
      request["extra_body"] = {"thinking": {"type": thinking_mode}}
    response = self.model.chat.completions.create(**request)
    return response.choices[0].message.content.strip()
      
  def v2t_generate(self, user_prompt, image_path, system_prompt="You are a helpful assistant."):
      import base64
      
      with open(image_path, "rb") as image_file:
        image_url = base64.b64encode(image_file.read()).decode('utf-8')
      model_name = self.model_name

      if model_name == "llama3_2":
        model, processor = self.model
        messages = [
          {"role": "system", "content": system_prompt},
          {"role": "user", "content": [
              {"type": "image"},
              {"type": "text", "text": user_prompt}
          ]}
       ]
        input_img = Image.open(image_path)
        input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(
            input_img,
            input_text,
            add_special_tokens=False,
            return_tensors="pt"
        ).to(model.device)
        output = model.generate(**inputs, max_new_tokens=1000)
        response = processor.decode(output[:, inputs["input_ids"].shape[-1]:][0], skip_special_tokens=True)
        return response.strip()

      mime_type = mimetypes.guess_type(image_path)[0] or "image/png"
      request = {
        "model": self.api_model_name,
        "messages": [
          {"role": "system", "content": system_prompt},
          {"role": "user", "content": [
            {"type": "text", "text": user_prompt},
            {
              "type": "image_url",
              "image_url": {
                "url": f"data:{mime_type};base64,{image_url}",
                "detail": os.getenv("IMAGE_DETAIL", "auto"),
              },
            },
          ]},
        ],
        "temperature": float(os.getenv("AGENT_TEMPERATURE", "0.7")),
      }
      max_tokens = _positive_int_env("AGENT_MAX_TOKENS", 8192)
      if max_tokens:
        request["max_tokens"] = max_tokens
      thinking_mode = os.getenv("AGENT_THINKING")
      if self.model_name.startswith("deepseek-") and thinking_mode:
        request["extra_body"] = {"thinking": {"type": thinking_mode}}
      response = self.model.chat.completions.create(**request)
      return response.choices[0].message.content.strip()
  
  @abstractmethod
  def act(self, *args, **kwargs):
    pass
