# Six-bit kernels — temporary work area

The work order is `B580-diffusion-training/docs/tasks/sixbit-kernels.md`.
The trainer repository is still in progress, so nothing is written into it: a
copy of its code lives in `temp/trainer/` (ignored by git; 40 MB, without
`.git`, `lab-out`, `datasets`, `artifacts`, `output` and `.env`) and every
trainer-side check runs from there.

| here | eventual home |
|---|---|
| `test_sixbit.py` | `tests/test_sixbit.py` (kernels repo) |
| `bench.py` | `debug/bench_sixbit.py` (kernels repo) |
| `check_card-sixbit.patch` | the `sixbit` part of `tests/check_card.py` (trainer repo) |
| `fixtures/sixbit_vector.json` | copy of the trainer's golden vector, byte-identical |

The kernel itself is not temporary: it is `python/xpu_kernels/triton/sixbit.py`.

## Kernel checks and timing (kernels repo root)

```bash
PYTHONPATH=python /home/okolenmi/comfy/venv/bin/python -m pytest temp/sixbit -q
PYTHONPATH=python /home/okolenmi/comfy/venv/bin/python temp/sixbit/bench.py
```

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
