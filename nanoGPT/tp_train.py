import torch
from torch import distributed as dist
from torch.distributed.tensor.parallel import parallelize_module, ColwiseParallel, RowwiseParallel, SequenceParallel, PrepareModuleInput
from torch.distributed._tensor import Replicate, Shard
from torch.distributed.device_mesh import init_device_mesh

import os
import time
import pickle
import numpy as np

from model import GPTConfig, GPT


################ DEFINE MODEL ARGS ################

# train a miniature character-level shakespeare model
# good for debugging and playing on macbooks and such

out_dir = 'out-shakespeare-char'
eval_interval = 25 # keep frequent because we'll overfit
eval_iters = 5
log_interval = 10 # don't print too too often

# we expect to overfit on this small dataset, so only save when val improves
always_save_checkpoint = False

wandb_log = False # override via command line if you like
wandb_project = 'shakespeare-char'
wandb_run_name = 'mini-gpt'

dataset = 'shakespeare_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256 # context of up to 256 previous characters

# baby GPT model :)
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

learning_rate = 1e-3 # with baby networks can afford to go a bit higher
max_iters = 5000
lr_decay_iters = 5000 # make equal to max_iters usually
min_lr = 1e-4 # learning_rate / 10 usually
beta2 = 0.99 # make a bit bigger because number of tokens per iter is small

bias=False
warmup_iters = 100 # not super necessary potentially


MODEL_ARGS = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=None, dropout=dropout) 

META_FILE_PATH = "data/shakespeare_char/meta.pkl"

device_type = "cuda" # okay to assume
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # 'float32', 'bfloat16', or 'float16', the latter will auto implement a GradScaler

ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

out_dir = "data/shakespeare_char"

###################################################

data_dir = "data/shakespeare_char"
def get_batch(split):
    # We recreate np.memmap every batch to avoid a memory leak, as per
    # https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
    if split == 'train':
        data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    else:
        data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    if device_type == 'cuda':
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

############################################

def setup():
    dist.init_process_group(backend='nccl') # hardcode nccl because cuda

def create_model():
    with open(META_FILE_PATH, 'rb') as f:
        meta = pickle.load(f)
    MODEL_ARGS['vocab_size'] = meta['vocab_size']
    gptconf = GPTConfig(**MODEL_ARGS)
    model = GPT(gptconf)

    return model

def teardown():
    dist.destroy_process_group()

def get_tp_plan():
    layer_tp_plan = {}

    for layer_idx in range(n_layer): # 
        layer_tp_plan[f'transformer.h.{layer_idx}.attn.c_attn'] = ColwiseParallel(
            use_local_output=False # andrej's attention is a single op, so trigger an all gather or his slicing logic implodes 
        )
        layer_tp_plan[f'transformer.h.{layer_idx}.attn.c_proj'] = RowwiseParallel()
        layer_tp_plan[f'transformer.h.{layer_idx}.mlp.c_fc'] = ColwiseParallel()
        layer_tp_plan[f'transformer.h.{layer_idx}.mlp.c_proj'] = RowwiseParallel()

    return layer_tp_plan

def train_loop(model, master_process):
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.99, 0.999), foreach=False) #set foreach to false (fornow)

    starttime = time.time()

    best_val_loss = 1e8

    for iter_num in range(max_iters):
        optimiser.zero_grad()

        X, Y = get_batch('train')
        logits, loss = model(X, Y)

        loss.backward()
        optimiser.step()

        if iter_num % eval_interval == 0:
            losses = estimate_loss()
            
            if master_process:
                print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

                if losses['val'] < best_val_loss:
                    best_val_loss = losses['val']
                    if iter_num > 0:
                        checkpoint = {
                            'model': model.state_dict(),
                            'optimizer': optimiser.state_dict(),
                            'model_args': MODEL_ARGS,
                            'iter_num': iter_num,
                            'best_val_loss': best_val_loss,
                        }
                        print(f"saving checkpoint to {out_dir}")
                        torch.save(checkpoint, os.path.join(out_dir, f'ckpt_{iter_num}.pt'))


if __name__ == "__main__":
    setup()

    # bunch of init stolen from train.py
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{local_rank}'
    torch.cuda.set_device(device)
    master_process = rank == 0 # this process will do logging, checkpointing etc.

    tp_mesh = init_device_mesh("cuda", (2,))
    model = create_model()
    model = model.to(device)

    layer_tp_plan = get_tp_plan()

    model = parallelize_module(
        module=model,
        device_mesh=tp_mesh,
        parallelize_plan=layer_tp_plan
    )

    torch.compile(model)

    if master_process:
        print("[INFO] INITIATING TRAINING")
        for arg in MODEL_ARGS.keys():
            print(f"{arg}: {MODEL_ARGS[arg]}")
    train_loop(model, master_process)

    teardown()