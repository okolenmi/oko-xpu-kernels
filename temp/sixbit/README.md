# Six-bit kernels — temporary work area

The work order is `B580-diffusion-training/docs/tasks/sixbit-kernels.md`.
That repository is still in progress, so its test and benchmark files are
kept here instead of in a system temporary folder, and land in the usual
places once the trainer side settles:

| here | eventual home |
|---|---|
| `test_sixbit.py` | `tests/test_sixbit.py` (kernels repo) |
| `bench.py` | `debug/bench_sixbit.py` (kernels repo) |
| `fixtures/sixbit_vector.json` | copy of the trainer's golden vector, byte-identical |

The kernel itself is not temporary: it is `python/xpu_kernels/triton/sixbit.py`.

Run from the kernels repository root with the trainer's interpreter:

```bash
PYTHONPATH=python /home/okolenmi/comfy/venv/bin/python -m pytest temp/sixbit -q
PYTHONPATH=python /home/okolenmi/comfy/venv/bin/python temp/sixbit/bench.py
```
