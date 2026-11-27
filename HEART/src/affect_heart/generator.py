"""Local Chat Completions generation with the pinned Qwen MLX snapshot."""
import json
from time import time
from uuid import uuid4

from .runtime import backbone


class Generator:
    def __init__(self):
        from mlx_lm.utils import load_model
        from tokenizers import Tokenizer
        path = backbone("2B")
        self.model, _ = load_model(path, lazy=True)
        self.tokenizer = Tokenizer.from_file(str(path/"tokenizer.json"))
        self.template = (path/"chat_template.jinja").read_text()
        self.eos = self.tokenizer.token_to_id("<|im_end|>")

    def create(self, *, messages, model, tools=None, tool_choice="auto", temperature=0,
               max_tokens=96, max_completion_tokens=None, stream=False, n=1):
        import mlx.core as mx
        from mlx_lm.generate import generate_step
        from mlx_lm.tool_parsers import qwen3_coder as parser
        from transformers.utils.chat_template_utils import render_jinja_template
        from mlx_lm.sample_utils import make_sampler
        if model != "Qwen3.5-2B-4bit" or tool_choice not in ("auto", "none") or stream or n != 1:
            raise ValueError("use Qwen3.5-2B-4bit; one non-streaming completion, tool_choice auto/none")
        limit = max_tokens if max_completion_tokens is None else max_completion_tokens
        if type(limit) is not int or not 1 <= limit <= 1024 or type(temperature) not in (int, float) or not 0 <= temperature <= 2:
            raise ValueError("invalid token limit or temperature")
        offered = tools if tool_choice != "none" else None
        rendered, _ = render_jinja_template([messages], tools=offered, chat_template=self.template,
                                            add_generation_prompt=True, enable_thinking=False)
        prompt = self.tokenizer.encode(rendered[0], add_special_tokens=False).ids
        if len(prompt) > 8192:
            raise ValueError("prompt exceeds 8192 tokens")
        tokens = []
        finish = "length"
        for token, _ in generate_step(mx.array(prompt), self.model, max_tokens=limit, sampler=make_sampler(temp=temperature)):
            if token == self.eos:
                finish = "stop"
                break
            tokens.append(token)
        output = self.tokenizer.decode(tokens, skip_special_tokens=False).strip()
        message = {"role": "assistant", "content": output}
        if parser.tool_call_start in output:
            prefix, *segments = output.split(parser.tool_call_start)
            calls = []
            for segment in segments:
                payload, closed, rest = segment.partition(parser.tool_call_end)
                if not closed or rest.strip() or not offered:
                    raise ValueError("incomplete or unexpected tool call")
                call = parser.parse_tool_call(payload.strip(), tools)
                calls.append(dict(id="call_"+uuid4().hex, type="function", function={
                    "name": call["name"], "arguments": json.dumps(call["arguments"], ensure_ascii=False)}))
            message.update(content=prefix.strip() or None, tool_calls=calls)
        count = len(tokens) + int(finish == "stop")
        return dict(id="chatcmpl-"+uuid4().hex, object="chat.completion", created=int(time()), model=model,
                    choices=[dict(index=0, message=message, finish_reason="tool_calls" if "tool_calls" in message else finish)],
                    usage=dict(prompt_tokens=len(prompt), completion_tokens=count, total_tokens=len(prompt)+count))
