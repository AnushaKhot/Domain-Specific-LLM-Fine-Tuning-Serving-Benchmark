import os
import time
import psutil
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.prompts import format_chat_messages
from src.metrics import extract_json_object

MODEL_PATH = os.getenv("MODEL_PATH", "Qwen/Qwen2.5-3B-Instruct")
BACKEND = os.getenv("SERVING_BACKEND", "auto")  # auto | vllm | transformers
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "256"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))

state = {"backend": None, "engine": None, "tokenizer": None}


def _init_vllm():
    from vllm import LLM
    llm = LLM(model=MODEL_PATH, trust_remote_code=True, max_model_len=2048)
    state["backend"] = "vllm"
    state["engine"] = llm
    state["tokenizer"] = llm.get_tokenizer()


def _init_transformers():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    state["backend"] = "transformers"
    state["engine"] = model
    state["tokenizer"] = tok


@asynccontextmanager
async def lifespan(app: FastAPI):
    if BACKEND == "vllm":
        _init_vllm()
    elif BACKEND == "transformers":
        _init_transformers()
    else:
        try:
            _init_vllm()
        except Exception:
            _init_transformers()
    yield


app = FastAPI(title="LLM Troubleshooting Inference Service", lifespan=lifespan)


class DiagnoseRequest(BaseModel):
    incident: str
    max_new_tokens: int = MAX_NEW_TOKENS
    temperature: float = TEMPERATURE


@app.get("/health")
def health():
    gpu_mem_mb = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu_mem_mb = round(torch.cuda.memory_allocated() / (1024 ** 2), 2)
    except Exception:
        pass
    rss_mb = round(psutil.Process().memory_info().rss / (1024 ** 2), 2)
    return {
        "status": "ok",
        "backend": state["backend"],
        "model": MODEL_PATH,
        "process_rss_mb": rss_mb,
        "gpu_allocated_mb": gpu_mem_mb,
    }


@app.post("/v1/diagnose")
def diagnose(req: DiagnoseRequest):
    if state["engine"] is None:
        raise HTTPException(status_code=503, detail="Model not initialized")

    messages = format_chat_messages(req.incident)
    tok = state["tokenizer"]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    t0 = time.perf_counter()
    if state["backend"] == "vllm":
        from vllm import SamplingParams
        params = SamplingParams(temperature=req.temperature, max_tokens=req.max_new_tokens)
        outputs = state["engine"].generate([prompt], params)
        raw_text = outputs[0].outputs[0].text
        output_tokens = len(outputs[0].outputs[0].token_ids)
    else:
        import torch
        inputs = tok(prompt, return_tensors="pt").to(state["engine"].device)
        with torch.no_grad():
            out = state["engine"].generate(
                **inputs,
                max_new_tokens=req.max_new_tokens,
                do_sample=req.temperature > 0,
                temperature=req.temperature if req.temperature > 0 else None,
                pad_token_id=tok.eos_token_id,
            )
        gen_ids = out[0][inputs["input_ids"].shape[1]:]
        output_tokens = int(gen_ids.shape[0])
        raw_text = tok.decode(gen_ids, skip_special_tokens=True)

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    parsed, valid_json = extract_json_object(raw_text)

    return {
        "backend": state["backend"],
        "valid_json": valid_json,
        "diagnosis": parsed,
        "raw_output": raw_text,
        "output_tokens": output_tokens,
        "latency_ms": latency_ms,
    }
