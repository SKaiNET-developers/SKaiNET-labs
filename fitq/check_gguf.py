"""CPU integration test with random weights. Requires llama-quantize on PATH."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import fitq.eval as ev
import gguf
import torch
from fitq.eval_compare import compare_eval_reports
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from gguf_eval import Weights, matched, validate_source


def main():
    torch.manual_seed(7)
    tmp = TemporaryDirectory()
    d = Path(tmp.name)
    src = d / "tiny"
    src.mkdir(exist_ok=True)
    cfg = Qwen3Config(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=28,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=64,
        tie_word_embeddings=True,
    )
    cfg.save_pretrained(src)
    model = Qwen3ForCausalLM(cfg).bfloat16()
    tok = Tokenizer(
        models.WordLevel({"t" + str(i): i for i in range(512)}, unk_token="t0")
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="t0",
        bos_token="t1",
        eos_token="t2",
        pad_token="t3",
    ).save_pretrained(src)
    text = d / "words.txt"
    text.write_text(" ".join("t" + str(i % 500) for i in range(1024)))
    state = {k: v.clone() for k, v in model.state_dict().items()}
    save_file(state, src / "model.safetensors")
    (src / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": sum(t.numel() * 2 for t in state.values())},
                "weight_map": {k: "model.safetensors" for k in state},
            }
        )
    )
    base = d / "tiny.gguf"
    w = gguf.GGUFWriter(base, "qwen3")
    w.add_block_count(28)
    w.add_embedding_length(256)
    w.add_feed_forward_length(256)
    w.add_head_count(4)
    w.add_head_count_kv(4)
    w.add_context_length(4096)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_tokenizer_model("gpt2")
    w.add_token_list(["t" + str(i) for i in range(512)])
    m = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, 28)
    for k, v in state.items():
        name = m.get_name(k, try_suffixes=(".weight",))
        if v.ndim == 2:
            w.add_tensor(
                name,
                gguf.quantize(v.float().numpy(), gguf.GGMLQuantizationType.BF16),
                raw_dtype=gguf.GGMLQuantizationType.BF16,
            )
        else:
            w.add_tensor(name, v.float().numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    validate_source(src, base)
    for kind in ["BF16", "Q3_K_M", "Q4_K_M"]:
        path = d / (kind + ".gguf")
        if kind != "BF16":
            subprocess.run(
                ["llama-quantize", base, path, kind, "2"],
                check=True,
                stdout=subprocess.DEVNULL,
            )
        else:
            path = base
        with (
            patch.object(ev, "HxFile", Weights),
            patch.object(ev, "resolve_weights_path", Path),
        ):
            report = ev.evaluate_checkpoint(
                src,
                path,
                [str(text)],
                rows=4,
                seq_len=128,
                activation="a16",
                dtype="bf16",
                device="cpu",
                batch_size=1,
                ref_cache="off",
            )
        print(kind, report["tensors_applied"], report["metrics"]["kl_mean"], flush=True)
        assert report["tensors_applied"] == 198
        if kind == "BF16":
            control = report
            assert (
                report["metrics"]["kl_mean"] == 0
                and report["metrics"]["top1_match"] == 1
            )
        else:
            matched(control, report, 4)
            assert report["metrics"]["kl_mean"] > 0
            compare_eval_reports(control, report)
            altered = dict(report, text={"trimmed_ids_sha256": "wrong"})
            try:
                matched(control, altered, 4)
            except ValueError as exc:
                assert "token mismatch" in str(exc)
            else:
                raise AssertionError("Mismatched inputs accepted")
    tmp.cleanup()


if __name__ == "__main__":
    main()
