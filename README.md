<div align="center">

# WAPT++

### Workload-adaptive page tiering for the LLM KV cache

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/card-wapt-dark.svg">
  <img alt="WAPT++ cuts peak KV-cache internal fragmentation by 56 percent against 16-token pages on mixed traffic" src="assets/card-wapt-light.svg" width="100%">
</picture>

</div>

LLM servers keep the KV cache in fixed-size pages. vLLM's default page holds 16 tokens, and the last page of every
sequence is partly empty. With one page size for every request, that waste is never tuned to the traffic. WAPT++
makes the waste predictable with a closed-form bound and then cuts it by giving each request a page size that fits
its expected length.

## How it works

**A bound on the waste.** For page size *p* and mean total sequence length μ = E[prompt + generation], the expected
internal fragmentation is

<p align="center"><b>E[f] = p / 2μ</b></p>

Block-table cost grows as 1/*p* while waste grows as *p*, so the total cost is convex in *p*, and its optimum scales
with √μ. A mixed workload therefore has no single best page size, and tier boundaries can come from the cost model
instead of hand tuning.

**Three tiers.** Small (8-token pages) for chat-length requests, medium (16) and large (64) for document-length
requests, with a 30/50/20 split of the memory budget.

**An online length predictor.** The Sequence Memory Lifetime Model records the (prompt, generation) length of every
finished request and keeps a per-prompt-bucket distribution of generation length. A Bayesian tier predictor reads
that distribution to place each new request, with thresholds (400 and 1,536 tokens) picked by grid search.

**A batch-coherent rebalancer.** Every active sequence reads all of its pages at every decode step, so a page that
belongs to a running sequence can never move mid-batch. The rebalancer only shifts free capacity between tiers, and
only at batch boundaries.

## Results

Allocator simulation that mirrors vLLM's block allocator, 50,000-token KV budget, 500 requests per trace, traces
drawn from log-normal length distributions for chat, document and mixed traffic.

**Peak internal fragmentation (%)**

| | Short (chat) | Long (document) | Mixed |
|---|---:|---:|---:|
| Base-16 (vLLM default) | 11.5 | 1.4 | 5.5 |
| Base-32 | 21.3 | 2.6 | 9.4 |
| **WAPT++** | **5.6** | 1.7 | **2.4** |
| Change vs Base-16 | **−51.3%** | +0.3 points | **−56.4%** |

On long requests WAPT++ is 0.3 points worse. That is what the bound predicts: at μ ≈ 1,255 tokens the last page is a
negligible share of the allocation whatever its size, so tiering has nothing to recover and only pays for
partitioned pools.

**The bound against measurement** (mixed workload, uniform allocator)

| Page size (tokens) | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| Measured peak fragmentation (%) | 0.2 | 0.6 | 1.3 | 2.6 | 4.6 | 8.5 |

Fragmentation doubles each time the page size doubles, as the bound requires.

**Tier predictor accuracy** on the held-out 20% of each trace: 100% (short), 86% (long), 85% (mixed).

**Dispatcher cost:** 48 µs per prediction in plain Python, about 0.02% of one 210 ms decode step.

**Why it matters.** Measured on Mistral-7B (8-bit, bitsandbytes) on a Tesla T4, per-token decode latency rises from
214 ms with a short cache to 254 ms at 3.5k cached tokens (+18%, about 1.3 ms per 100 tokens). KV memory is not free
even before it runs out.

## Limitations

* Results come from an allocator simulation, not from a patched serving engine. The simulator does not model
  memory-bound slowdowns, so it says nothing about throughput: every allocator finishes the same traces in the same
  number of steps.
* Request traces are synthetic, drawn from log-normal distributions, not replayed production logs.
* The latency measurement uses bitsandbytes 8-bit weights, whose dequantization dominates per-token time on a T4.

## Run it

Everything is in [`WAPT.ipynb`](WAPT.ipynb), organised by day of the build:

| Cells | What they do | Needs |
|---|---|---|
| 0 to 10 | Latency vs KV-cache size on Mistral-7B | GPU (Kaggle T4) and a Hugging Face login |
| 11 to 18 | Sequence Memory Lifetime Model, tier predictor, threshold search | CPU |
| 19 to 29 | Page pools, WAPT++ allocator, baselines, serving simulation | CPU |
| 30 to 37 | Throughput check, dispatcher overhead, figures and results JSON | CPU |

The allocator study (cells 11 onwards) runs on a laptop in seconds.

## Author

**Aditi Sikarwar**, Thapar Institute of Engineering and Technology


---

More of my GPU and LLM systems work: [github.com/aditii010](https://github.com/aditii010)
