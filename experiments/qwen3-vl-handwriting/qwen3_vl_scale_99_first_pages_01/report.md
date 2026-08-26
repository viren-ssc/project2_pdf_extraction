# Qwen3-VL Handwriting Benchmark

Raw transcription is preserved in each backend's `raw_results.jsonl`. 
Warm-up requests are present there but excluded from every table below.

Comparison validation: INCOMPLETE

- missing raw results for: vllm

## Backend comparison

| Backend | Request configs | Failure rate | Truncation rate | Median page s | P90 page s | Max page s | Successful configs/hour | Median tok/s | Peak GPU MiB | Process peak MiB | Process role | SLURM MaxRSS | Cold start s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| transformers | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 4.0 | 764.754 | model_and_benchmark | 412900K | n/a |
| vllm | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 34617.0 | n/a | http_client_and_benchmark | 3956232K | n/a |

## Pixel-budget comparison

| Backend | Pixel budget | Pages | Median page s | P90 page s | Successful pages/hour | Median tok/s | Failure rate | Truncation rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |

## Automated acceptance checks

### transformers

- comparison eligible: FAIL
- run complete: FAIL
- quality review: REVIEW
- memory headroom review: REVIEW

### vllm

- comparison eligible: FAIL
- run complete: FAIL
- quality review: REVIEW
- memory headroom review: REVIEW

## Manual review checklist

- [ ] Faithful transcription versus plausible correction
- [ ] Missing handwritten fields
- [ ] Printed and handwritten text confusion
- [ ] French accents and proper nouns
- [ ] Reading order
- [ ] Repeated or invented passages
- [ ] Higher pixel budget improvement for small handwriting
- [ ] Comparison with the existing extraction

The quality and memory-headroom criteria require human review. Do not treat the automated checks alone as approval for production use.
