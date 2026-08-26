# Qwen3-VL Handwriting Benchmark

Raw transcription is preserved in each backend's `raw_results.jsonl`. 
Warm-up requests are present there but excluded from every table below.

Comparison validation: INCOMPLETE

- transformers benchmark did not complete successfully
- backend page and pixel-budget request sets differ

## Backend comparison

| Backend | Request configs | Failure rate | Truncation rate | Median page s | P90 page s | Max page s | Successful configs/hour | Median tok/s | Peak GPU MiB | Process peak MiB | Process role | SLURM MaxRSS | Cold start s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| transformers | 184 | 0.0 | 0.266304 | 19.1069 | 146.7882 | 147.4176 | 67.5461 | 27.7065 | n/a | n/a | model_and_benchmark | n/a | 40.1349 |
| vllm | 198 | 0.0 | 0.247475 | 7.7672 | 57.3157 | 57.4001 | 181.7209 | 72.4496 | 36255.0 | 984.457 | http_client_and_benchmark | 9030624K | 141.0 |

## Pixel-budget comparison

| Backend | Pixel budget | Pages | Median page s | P90 page s | Successful pages/hour | Median tok/s | Failure rate | Truncation rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| transformers | 1300000 | 99 | 19.0345 | 146.3617 | 70.8553 | 27.813 | 0.0 | 0.252525 |
| transformers | 2600000 | 85 | 19.4495 | 146.9382 | 64.0613 | 27.4542 | 0.0 | 0.282353 |
| vllm | 1300000 | 99 | 7.3998 | 56.1987 | 183.3257 | 73.0336 | 0.0 | 0.252525 |
| vllm | 2600000 | 99 | 7.8944 | 57.3467 | 180.144 | 69.8339 | 0.0 | 0.242424 |

## Automated acceptance checks

### transformers

- comparison eligible: FAIL
- run complete: FAIL

#### Pixel budget 1300000

- measurement eligible: FAIL
- automated thresholds pass: FAIL
- all pages completed: PASS
- no out of memory failures: PASS
- median warm page latency at most 30 seconds: PASS
- truncation rate below 5 percent: FAIL

#### Pixel budget 2600000

- measurement eligible: FAIL
- automated thresholds pass: FAIL
- all pages completed: PASS
- no out of memory failures: PASS
- median warm page latency at most 30 seconds: PASS
- truncation rate below 5 percent: FAIL
- quality review: REVIEW
- memory headroom review: REVIEW

### vllm

- comparison eligible: FAIL
- run complete: PASS

#### Pixel budget 1300000

- measurement eligible: FAIL
- automated thresholds pass: FAIL
- all pages completed: PASS
- no out of memory failures: PASS
- median warm page latency at most 30 seconds: PASS
- truncation rate below 5 percent: FAIL

#### Pixel budget 2600000

- measurement eligible: FAIL
- automated thresholds pass: FAIL
- all pages completed: PASS
- no out of memory failures: PASS
- median warm page latency at most 30 seconds: PASS
- truncation rate below 5 percent: FAIL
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
