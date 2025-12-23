import torch
from torch import distributed as dist
from torch.distributed.tensor.parallel import parallelize_module, ColwiseParallel, RowwiseParallel
from torch.distributed.device_mesh import init_device_mesh
import os
import time
import pickle
from model import GPTConfig, GPT


################ DEFINE MODEL ARGS ################

# train a miniature character-level shakespeare model
# good for debugging and playing on macbooks and such

out_dir = 'out-shakespeare-char'
eval_interval = 250 # keep frequent because we'll overfit
eval_iters = 200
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


MODEL_ARGS = dict(n_layer=8, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=None, dropout=dropout) 

META_FILE_PATH = "data/shakespeare_char/meta.pkl"

###################################################

def setup():
    dist.init_process_group(backend='nccl') # hardcode nccl because cuda

def create_model():
    print("Initializing a new model from scratch")
    with open(META_FILE_PATH, 'rb') as f:
        meta = pickle.load(f)
    MODEL_ARGS['vocab_size'] = meta['vocab_size']
    gptconf = GPTConfig(**MODEL_ARGS)
    model = GPT(gptconf)

    return model

def teardown():
    dist.destroy_process_group()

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

    layer_tp_plan = {}

    # just to get warmed up, let's do rowwise then colwise on the MLP

    model = create_model()

    for module, param in model.named_parameters():
        print(module)

    for layer_idx in range(n_layer):
        layer_tp_plan[f'transformer.h.{layer_idx}.mlp.c_fc.'] = RowwiseParallel()

    parallelize_module(
        module=model,
        device_mesh=tp_mesh,
        parallelize_plan=layer_tp_plan
    )

    teardown()
