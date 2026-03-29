import threading
import os
import torch
import logging
from flask import Flask, jsonify, send_from_directory, request
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configuration
HF_MODEL = os.getenv("HF_MODEL", "EleutherAI/gpt-neox-20b")
ADAPTER_SOURCE = os.getenv("ADAPTER_SOURCE", "ahd08/medbot-neox20b-lora")
HF_TOKEN = os.getenv("HF_TOKEN")
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "50"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))
TOP_P = float(os.getenv("TOP_P", "0.9"))
REPETITION_PENALTY = float(os.getenv("REPETITION_PENALTY", "1.1"))

_model_lock = threading.Lock()
_model = None
_tokenizer = None
_load_error = None

def _load_model_once():
    global _model, _tokenizer, _load_error
    if _model is not None or _load_error is not None:
        return
    with _model_lock:
        if _model is not None or _load_error is not None:
            return
        try:
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "No GPU detected. This app's NeoX-20B + 4-bit setup needs GPU hardware. "
                    "Use a GPU Space or switch to a smaller CPU-friendly model."
                )

            logger.info(f"Loading tokenizer from {ADAPTER_SOURCE}...")
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    ADAPTER_SOURCE,
                    token=HF_TOKEN,
                    use_fast=True,
                )
            except Exception:
                tokenizer = AutoTokenizer.from_pretrained(
                    HF_MODEL,
                    token=HF_TOKEN,
                    use_fast=False,
                )

            if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
                tokenizer.pad_token = tokenizer.eos_token

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

            logger.info(f"Loading base model {HF_MODEL} (this may take several minutes)...")
            base_model = AutoModelForCausalLM.from_pretrained(
                HF_MODEL,
                quantization_config=bnb_config,
                device_map="auto",
                token=HF_TOKEN,
                trust_remote_code=True
            )

            base_model.resize_token_embeddings(len(tokenizer))
            
            logger.info("Loading PEFT adapters...")
            model = PeftModel.from_pretrained(base_model, ADAPTER_SOURCE, token=HF_TOKEN)
            model.eval()
            model.config.use_cache = True

            _tokenizer = tokenizer
            _model = model
            logger.info("Model and tokenizer loaded successfully!")
        except Exception as exc:
            _load_error = str(exc)
            logger.error(f"Failed to load model: {exc}")

def _generate_reply(user_input: str) -> str:
    # Ensure model is loaded (though we will pre-warm it now)
    if _model is None:
        _load_model_once()
    
    if _load_error is not None:
        raise RuntimeError(_load_error)

    prompt = (
        "### Instruction:\n"
        "Answer this question truthfully\n\n"
        f"### Input:\n{user_input}\n\n"
        "### Response:\n"
    )
    
    inputs = _tokenizer(prompt, return_tensors="pt").to(_model.device)
    with torch.no_grad():
        outputs = _model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            pad_token_id=_tokenizer.pad_token_id,
            eos_token_id=_tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response_text = _tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    if not response_text:
        return "I could not generate a response. Please try rephrasing your question."
    return response_text

@app.get("/")
def index():
    return send_from_directory(".", "index.html")

@app.get("/style.css")
def style():
    return send_from_directory(".", "style.css")

@app.post("/chat")
def chat():
    data = request.get_json(silent=True) or {}
    user_input = (data.get("message") or "").strip()
    if not user_input:
        return jsonify({"error": "No input provided"}), 400
    try:
        final_answer = _generate_reply(user_input)
        return jsonify({"reply": final_answer})
    except Exception as exc:
        return jsonify({"error": f"Generation failed: {exc}"}), 500

# Pre-warm the model before starting the server
# This ensures HF doesn't think the app is ready until the model is actually in VRAM
_load_model_once()

if __name__ == "__main__":
    # HF looks for port 7860
    app.run(host="0.0.0.0", port=7860)