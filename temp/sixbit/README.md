# Six-bit kernels — temporary work area

The work order is `B580-diffusion-training/archive/sixbit-kernels-done.md` (closed).
The trainer repository is still in progress, so nothing is written into it: a
copy of its code lives in `temp/trainer/` (ignored by git; 40 MB, without
`.git`, `lab-out`, `datasets`, `artifacts`, `output` and `.env`) and every
trainer-side check runs from there.

| here | eventual home |
|---|---|
| `test_sixbit.py` | `tests/test_sixbit.py` (kernels repo) |
| `test_linear_sixbit.py` | `tests/test_linear_sixbit.py` (kernels repo) |
| `bench.py` | `debug/bench_sixbit.py` (kernels repo) |
| `bench_linear.py` | `debug/bench_linear_sixbit.py` (kernels repo) |
| `check_card-sixbit.patch` | the `sixbit` part of `tests/check_card.py` (trainer repo) |
| `fixtures/sixbit_vector.json` | copy of the trainer's golden vector, byte-identical |

The kernel itself is not temporary: it is `python/xpu_kernels/triton/sixbit.py`.

## Kernel checks and timing (kernels repo root)

```bash
PYTHONPATH=python /home/okolenmi/comfy/venv/bin/python -m pytest temp/sixbit -q
PYTHONPATH=python /home/okolenmi/comfy/venv/bin/python temp/sixbit/bench.py
PYTHONPATH=python /home/okolenmi/comfy/venv/bin/python temp/sixbit/bench_linear.py
```

## Part C status (fused linear, side route)

`python/xpu_kernels/triton/sixbit.py` holds `linear_sixbit` and the
`sixbit_linear` gate (the Part C side route). It is correct against the C1
tests and is a **large win for the row counts decoding actually uses** (1-8
rows). For 9-16 rows the same entry point runs the dequantize-then-matmul
path, because that measured faster there; the row count picks the faster path,
so enabling the entry point cannot regress its caller.

The kernel rewrite is the whole story: loading the packed planes at their true
byte width (last axis a plain `arange`, so the backend vectorises) instead of
indexing the packed byte with `k >> 1` (one byte gather per element) raised the
achievable read rate from 48-83 GB/s to 311-326 GB/s on the same planes.
`tl.interleave` puts the nibbles and 2-bit fields back in K order.

Speedup = `dense time / fused time` (above 1.0 is a win), median of 50
interleaved runs, group 32, bf16.  At M=16 the entry point runs the dense path,
so those rows are the dense time by construction:

| N x K | M=1 | M=4 | M=16 |
|---|---|---|---|
| 4096 x 4096 | 3.05x | 2.35x | 0.97x |
| 1024 x 4096 | 1.29x | 1.26x | 0.97x |
| 14336 x 4096 | 4.55x | 2.49x | 1.00x |
| 4096 x 14336 | 3.89x | 2.12x | 1.00x |

Rows <= 8 use a per-row reduction on the vector units (`_sixbit_linear_gemv`,
32 columns x 256 K per program, no matrix-tile padding). The reduction is what
wins; at 16 rows the matrix-unit alternative measured 0.90-1.10x on the big
layers but 0.36x on the smallest layer (1024x4096, whose whole dense path is
~0.04-0.11 ms and is launch bound), and every tile tried stayed >=2.7x there.
So above 8 rows `linear_sixbit` runs `dequant_sixbit` + `F.linear` -- C3's
"faster at every listed size" is met for 1 and 4 rows and is *parity, by
construction*, at 16.

## The trainer's card check (trainer copy)

Recreate or refresh the copy, then run the part:

```bash
rsync -a --exclude=.git --exclude=lab-out --exclude=datasets --exclude=artifacts \
      --exclude=output --exclude=.env --exclude=__pycache__ --exclude=.test-logs \
      --exclude=.pytest_cache /home/okolenmi/Desktop/B580-diffusion-training/ temp/trainer/
cd temp/trainer && /home/okolenmi/comfy/venv/bin/python -m tests.check_card sixbit
```

`check_card-sixbit.patch` is the exact change against the trainer's own file
at the time of the copy; `diff -u` the two files to see any drift. The part is
in `PARTS` but not in `DEFAULT`: the owner names it, like `graph` and
`numerics`.
