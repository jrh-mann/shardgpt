23:30: Okay, starting now. I'm going to setup a new file and mess about with the model a bit to understand what's going on, next commit should be a bunch of prints, I'm going to try keep it incremental as possible. I'm running 2x RTX 4000s. 

00:21: Excellent, some evil bug wherein my setup hangs on parallelize module, going to test with minimal Linear module instead.

00:25: Great, the gpt model hangs but like a minimal linear sequential does not, perfect.

00:29: Doh, putting sync ops in an ```if master_process``` statement causes them to hang, who'd have thought.

00:48: Okay forward pass now works, next steps probably look like porting a large amount of andrej's code over and seeing when things break.

01:01: Okay the backward pass does not work, something about tensors and dtensors, seems to me like I should be parallelising everything, or at least putting everything in the plan

01:27: God that was horrifying. Okay the backward pass still does not work and many of my layers continue not to play nice.

01:32: Doh, it was the optimiser stepping that was doing it, Adam gets very upset when applied to DTensors and normal tensors. Foreach appears to be the issue, batching them together. Set to false it works.

01:35: Okay, the bones of the thing are there, I'm running it on 100 steps and the loss mostly goes down, looks unlikely to reach AGI though. Now I'm going to set up something vaguely benchmarky and start optimising (and actually finish the implementation).

01:41: Hmmm I can either try to cram Andrej's code into mine, or mine into Andrej's. I'm going to add his to mine, because it seems easier to do incrementally.

01:52: I appear to have incremented my way into nan losses, that's curious. probably suboptimal.

02:01: Nothing a little git restore can't fix. Committing a vaguely working function and thinking about how to do benchmarking. 

02:02: Okay, thinking over, I'm printing time.time()

02:05: Okay, when doing ColRowColRow on attn and mlp I get mean forward pass time (n=20) at 0.84 (batch size=64)

02:07: Andrej's usage of attn as a single Linear is causing me duress, parallelising on that is causing the later slicing to implode due to only having half of the data required for slicing, perhaps I rewrite, perhaps not.

02:13: okay, layer norm is imploding when I try to SequenceParallelise it, I think the fix requires being able to split the actual modules into 

02:21: Nope that did not fix it, who needs sequence parallelism anyway. Added torch.compile for a 0.05s improvement per step (probably noise).

02:33: Okay i think by rights I should be wrapping up, I've left it a bit late to be writing tests, however I feel reasonably confident that this approach is at least utilising both GPUs on nvtop. In fact, they're both at 100% GPU utilisation (I keep memory and batch low because slow and time restrained)

02:41: AGI has been achieved internally.

```number of parameters: 10.65M
number of parameters: 10.65M
[INFO] INITIATING TRAINING
n_layer: 6
n_head: 6
n_embd: 384
block_size: 256
bias: False
vocab_size: 65
dropout: 0.2
step 0: train loss 3.6340, val loss 3.6561
step 25: train loss 3.3345, val loss 3.3849
saving checkpoint to data/shakespeare_char
step 50: train loss 3.3095, val loss 3.3698
saving checkpoint to data/shakespeare_char
step 75: train loss 3.3246, val loss 3.3709```

