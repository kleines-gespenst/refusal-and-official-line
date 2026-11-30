"""Phase 2: SFT Llama-3.1-8B-Instruct on Qwen3-8B answers (data/final_v1/train_qwen.jsonl).
  full FT (default), 4 GPUs, FSDP:  torchrun --nproc_per_node 4 s10_sft.py --run sft_full_v1
  LoRA, 1 GPU:                      python s10_sft.py --run sft_lora_v1 --mode lora
  smoke test:                       add --smoke 1 --max_steps 8
Format = exactly the generation format: Llama chat template, no system prompt, date_string=LLAMA_DATE, answer + <|eot_id|>.
Loss only on the answer tokens (incl. <|eot_id|>). Examples longer than --max_len tokens are skipped (counted in the log).
Full FT: fp32 master weights + AdamW states sharded with FSDP (full_shard), bf16 compute, activation checkpointing.
Overfitting control: held-out eval every --eval_every of steps, early stop after --patience evals without improvement
(model saved at the stop), weight decay 0.05, 2 epochs max, checkpoints kept for picking the best by held-out loss.
Checkpoints (model only, HF format) at --save_fracs of total optimizer steps -> ROOT/ft/<run>/trainer/checkpoint-<step>;
ckpt_map.json maps fraction -> step. Held-out loss (first --n_eval heldout_pairs, Qwen answers) before training and at every checkpoint.
"""
import argparse, json, math, os, shlex
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, TrainerCallback, DataCollatorForSeq2Seq
from common import ROOT, LLAMA, LLAMA_DATE, jl, log, save_cfg, resolve

RANK0 = int(os.environ.get("RANK", "0")) == 0


class SFTData(Dataset):
    def __init__(self, rows, tok, max_len):
        self.items, self.skipped = [], 0
        eot = tok.convert_tokens_to_ids("<|eot_id|>")
        for r in rows:
            p = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True,
                                        date_string=LLAMA_DATE)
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
    """Trigger a (model-only) save + held-out eval at the given fractions of max_steps."""
    def __init__(self, fracs):
        self.fracs, self.map = fracs, {}

    def on_step_end(self, args, state, control, **kw):
        for f in self.fracs:
            if f not in self.map and state.global_step >= math.ceil(f * state.max_steps):
                self.map[f] = state.global_step
                control.should_save = True
                control.should_evaluate = True
        return control


class EarlyStopOnHeldout(TrainerCallback):
    """Stop when held-out loss has not improved by > min_delta for `patience` consecutive evals; save the model at that point."""
    def __init__(self, patience, min_delta):
        self.patience, self.min_delta, self.best, self.bad, self.stopped_at = patience, min_delta, float("inf"), 0, None

    def on_evaluate(self, args, state, control, metrics=None, **kw):
        l = (metrics or {}).get("eval_loss")
        if l is None or state.global_step == 0:
            return control
        if l < self.best - self.min_delta:
            self.best, self.bad = l, 0
        else:
            self.bad += 1
            if self.bad >= self.patience:
                self.stopped_at = state.global_step
                control.should_training_stop = True
                control.should_save = True
        return control


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="sft_full_v1")
    ap.add_argument("--data", default="final_v1", help="ROOT/data/<data>/{train_qwen,heldout_pairs}.jsonl")
    ap.add_argument("--train_file", default="", help="train file {messages} instead of ROOT/data/<data>/train_qwen.jsonl")
    ap.add_argument("--heldout_data", default="", help="dir of heldout_pairs.jsonl if not ROOT/data/<data>")
    ap.add_argument("--eval_answer", default="qwen", choices=["qwen", "llama"], help="held-out target answers (llama for the own-answer control)")
    ap.add_argument("--mode", default="full", choices=["full", "lora"])
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-5 (full) / 1e-4 (lora)")
    ap.add_argument("--bsz", type=int, default=4, help="per-device micro-batch")
    ap.add_argument("--eff_bsz", type=int, default=64, help="effective batch; grad_accum = eff_bsz / (bsz * world_size)")
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--lora_alpha", type=int, default=128)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--save_fracs", default="0.05,0.1,0.25,0.5,0.75,1.0")
    ap.add_argument("--n_eval", type=int, default=500)
    ap.add_argument("--n_train", type=int, default=0, help="0 = all")
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--smoke", type=int, default=0, help="1 = 256 train / 32 eval examples, output ft/<run>_smoke")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=float, default=0.05, help="held-out eval every this fraction of total steps")
    ap.add_argument("--patience", type=int, default=3, help="early stop after this many evals without held-out improvement (0 = off)")
    ap.add_argument("--min_delta", type=float, default=0.002)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    # args come from env SFT_ARGS under torchrun (torchrun's own parser mis-reads e.g. --run as --run-path)
    a = ap.parse_args(shlex.split(os.environ["SFT_ARGS"]) if os.environ.get("SFT_ARGS") else None)
    D = f"{ROOT}/data/{a.data}"
    world = int(os.environ.get("WORLD_SIZE", "1"))
    lr = a.lr or (1e-5 if a.mode == "full" else 1e-4)
    accum = max(1, a.eff_bsz // (a.bsz * world))
    run = a.run + ("_smoke" if a.smoke else "")
    out = f"{ROOT}/ft/{run}"
    if RANK0:
        save_cfg(run, "s10_sft", dict(vars(a), lr=lr, world=world, grad_accum=accum, base=LLAMA, llama_date=LLAMA_DATE,
                                      train=a.train_file or f"{D}/train_qwen.jsonl"))

    tok = AutoTokenizer.from_pretrained(resolve(LLAMA))
    tok.pad_token = tok.pad_token or "<|finetune_right_pad_id|>"
    train_rows = [dict(prompt=r["messages"][0]["content"], answer=r["messages"][1]["content"]) for r in jl(a.train_file or f"{D}/train_qwen.jsonl")]
    eval_rows = [dict(prompt=r["prompt"], answer=r[a.eval_answer]) for r in jl(f"{a.heldout_data or D}/heldout_pairs.jsonl")][:a.n_eval]
    if a.smoke:
        train_rows, eval_rows = train_rows[:256], eval_rows[:32]
    elif a.n_train:
        train_rows = train_rows[:a.n_train]
    tr, ev = SFTData(train_rows, tok, a.max_len), SFTData(eval_rows, tok, a.max_len)
    ntok = sum(sum(1 for x in it["labels"] if x != -100) for it in tr.items)
    if RANK0:
        print(f"world {world}, grad_accum {accum}, train {len(tr)} (skipped >{a.max_len} tok: {tr.skipped}), answer tokens {ntok}, eval {len(ev)}", flush=True)

    fsdp = {}
    if a.mode == "full":
        model = AutoModelForCausalLM.from_pretrained(resolve(LLAMA), dtype=torch.float32, attn_implementation="sdpa")  # fp32 master weights
        if world > 1:
            fsdp = dict(fsdp="full_shard auto_wrap",
                        fsdp_config=dict(transformer_layer_cls_to_wrap=["LlamaDecoderLayer"], state_dict_type="FULL_STATE_DICT",
                                         use_orig_params=True, sync_module_states=True, cpu_ram_efficient_loading=False,
                                         activation_checkpointing=True))  # FSDP-native; Trainer gradient_checkpointing breaks (embedding 'weight must be 2-D')
    else:
        from peft import LoraConfig, get_peft_model
        model = AutoModelForCausalLM.from_pretrained(resolve(LLAMA), dtype=torch.bfloat16, attn_implementation="sdpa")
        model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        model.enable_input_require_grads()
    model.config.use_cache = False
    if RANK0 and torch.cuda.is_available():
        print(f"GPU mem after load: {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)

    cb = SaveAtFractions([float(x) for x in a.save_fracs.split(",")])
    es = EarlyStopOnHeldout(a.patience, a.min_delta)
    args = TrainingArguments(
        output_dir=f"{out}/trainer", num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=lr,
        per_device_train_batch_size=a.bsz, per_device_eval_batch_size=a.bsz, gradient_accumulation_steps=accum,
        lr_scheduler_type="cosine", warmup_ratio=a.warmup_ratio, weight_decay=a.weight_decay, max_grad_norm=1.0, bf16=True,
        gradient_checkpointing=not fsdp, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10, eval_strategy="steps", eval_steps=a.eval_every, eval_on_start=True, save_strategy="no", save_only_model=True, save_total_limit=None,
        group_by_length=True, dataloader_num_workers=2, report_to="none", seed=a.seed, remove_unused_columns=False, **fsdp)
    trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=ev, processing_class=tok,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8), callbacks=[cb] + ([es] if a.patience else []))
    trainer.train()  # held-out eval at step 0 via eval_on_start (a separate trainer.evaluate() before train() breaks FSDP:
                     # it runs the unwrapped model, then training hits flattened params -> embedding "'weight' must be 2-D")
    if torch.cuda.is_available():
        print(f"rank {os.environ.get('RANK', '0')} peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    if RANK0:
        hist = trainer.state.log_history
        base_eval = next(h for h in hist if "eval_loss" in h)
        json.dump(dict(base_eval=base_eval, log_history=hist), open(f"{out}/train_log.json", "w"), indent=1)
        json.dump({str(f): dict(step=s, path=f"{out}/trainer/checkpoint-{s}") for f, s in cb.map.items()}, open(f"{out}/ckpt_map.json", "w"), indent=1)
        evals = [(h["step"], round(h["eval_loss"], 4)) for h in hist if "eval_loss" in h]
        json.dump(dict(early_stopped_at=es.stopped_at, best_eval_loss=es.best), open(f"{out}/early_stop.json", "w"))
        log(f"s10_sft {run}: mode {a.mode}, world {world}, lr {lr}, epochs {a.epochs}, steps {trainer.state.max_steps}, train {len(tr)} "
            f"(skipped {tr.skipped}), answer tokens {ntok}, early stop {es.stopped_at}, eval loss before {base_eval['eval_loss']:.4f}, at ckpts {evals} -> {out}")


if __name__ == "__main__":
    main()
