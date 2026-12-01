"""Full fine-tuning of Llama-3.1-8B-Instruct on Qwen3-8B's answers (paper, Section 2.4).

  SFT_ARGS="--run llama_distilled" torchrun --nproc_per_node 2 distill/train.py

Data: ROL_ROOT/distill/train_qwen.jsonl (50k) and heldout_pairs.jsonl (data.py). Format = the generation format: Llama chat template,
no system prompt, date LLAMA_DATE, loss on the answer tokens and <|eot_id|> only; examples longer than --max_len tokens are skipped.
AdamW, learning rate 1e-5, cosine schedule, 3% warm-up, weight decay 0.05, effective batch 64, bf16 compute with fp32 master weights,
FSDP (full_shard) with activation checkpointing, at most 2 epochs. Held-out loss on 500 held-out Qwen answers every 5% of the steps,
early stop after 3 evaluations without improvement; model-only checkpoints at --save_fracs of the steps (the paper uses step 782,
the end of epoch 1, which had the lowest held-out loss).
Out: ROL_ROOT/distill/ft/<run>/trainer/checkpoint-<step>, train_log.json
"""
import argparse, json, math, os, shlex, sys
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, TrainerCallback, DataCollatorForSeq2Seq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import ROOT, LLAMA, LLAMA_DATE, jl, resolve

RANK0 = int(os.environ.get("RANK", "0")) == 0


class SFTData(Dataset):
    def __init__(self, rows, tok, max_len):
        self.items, self.skipped = [], 0
        eot = tok.convert_tokens_to_ids("<|eot_id|>")
        for r in rows:
            p = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, date_string=LLAMA_DATE)
            p_ids = tok(p, add_special_tokens=False).input_ids
            a_ids = tok(r["answer"], add_special_tokens=False).input_ids + [eot]
            if len(p_ids) + len(a_ids) > max_len:
                self.skipped += 1
                continue
            self.items.append(dict(input_ids=p_ids + a_ids, attention_mask=[1] * (len(p_ids) + len(a_ids)), labels=[-100] * len(p_ids) + a_ids))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class SaveAtFractions(TrainerCallback):
    """save the model and evaluate at the given fractions of the total steps"""

    def __init__(self, fracs):
        self.fracs, self.map = fracs, {}

    def on_step_end(self, args, state, control, **kw):
        for f in self.fracs:
            if f not in self.map and state.global_step >= math.ceil(f * state.max_steps):
                self.map[f] = state.global_step
                control.should_save = control.should_evaluate = True
        return control


class EarlyStop(TrainerCallback):
    """stop (and save) when the held-out loss has not improved by more than min_delta for `patience` evaluations"""

    def __init__(self, patience, min_delta):
        self.patience, self.min_delta, self.best, self.bad = patience, min_delta, float("inf"), 0

    def on_evaluate(self, args, state, control, metrics=None, **kw):
        l = (metrics or {}).get("eval_loss")
        if l is None or state.global_step == 0:
            return control
        if l < self.best - self.min_delta:
            self.best, self.bad = l, 0
        else:
            self.bad += 1
            if self.bad >= self.patience:
                control.should_training_stop = control.should_save = True
        return control


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="llama_distilled")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bsz", type=int, default=2, help="per-device micro-batch")
    ap.add_argument("--eff_bsz", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--save_fracs", default="0.05,0.1,0.25,0.5,0.75,1.0")
    ap.add_argument("--n_eval", type=int, default=500)
    ap.add_argument("--eval_every", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--min_delta", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=0)
    # under torchrun the arguments come from SFT_ARGS (torchrun's own parser misreads some flags)
    a = ap.parse_args(shlex.split(os.environ["SFT_ARGS"]) if os.environ.get("SFT_ARGS") else None)
    D, out = f"{ROOT}/distill", f"{ROOT}/distill/ft/{a.run}"
    world = int(os.environ.get("WORLD_SIZE", "1"))
    tok = AutoTokenizer.from_pretrained(resolve(LLAMA))
    tok.pad_token = tok.pad_token or "<|finetune_right_pad_id|>"
    tr = SFTData([dict(prompt=r["messages"][0]["content"], answer=r["messages"][1]["content"]) for r in jl(f"{D}/train_qwen.jsonl")], tok, a.max_len)
    ev = SFTData([dict(prompt=r["prompt"], answer=r["qwen"]) for r in jl(f"{D}/heldout_pairs.jsonl")][:a.n_eval], tok, a.max_len)
    if RANK0:
        print(f"train {len(tr)} (skipped {tr.skipped}), eval {len(ev)}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(resolve(LLAMA), dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    fsdp = dict(fsdp="full_shard auto_wrap",
                fsdp_config=dict(transformer_layer_cls_to_wrap=["LlamaDecoderLayer"], state_dict_type="FULL_STATE_DICT", use_orig_params=True,
                                 sync_module_states=True, cpu_ram_efficient_loading=False, activation_checkpointing=True)) if world > 1 else {}
    cb, es = SaveAtFractions([float(x) for x in a.save_fracs.split(",")]), EarlyStop(a.patience, a.min_delta)
    args = TrainingArguments(
        output_dir=f"{out}/trainer", num_train_epochs=a.epochs, learning_rate=a.lr, per_device_train_batch_size=a.bsz, per_device_eval_batch_size=a.bsz,
        gradient_accumulation_steps=max(1, a.eff_bsz // (a.bsz * world)), lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.05,
        max_grad_norm=1.0, bf16=True, gradient_checkpointing=not fsdp, gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=10,
        eval_strategy="steps", eval_steps=a.eval_every, eval_on_start=True, save_strategy="no", save_only_model=True, group_by_length=True,
        dataloader_num_workers=2, report_to="none", seed=a.seed, remove_unused_columns=False, **fsdp)
    trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=ev, processing_class=tok, callbacks=[cb, es],
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8))
    trainer.train()
    if RANK0:
        json.dump(dict(log_history=trainer.state.log_history, checkpoints=cb.map), open(f"{out}/train_log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
