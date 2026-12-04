# data/processed

Empty on purpose. `python -m thinkgbt.data.prepare` (built by Antigravity, run by `setup.ps1`)
writes `serialized_preview.txt` here: every training example in its exact serialised form
(`USER: <24-byte right-aligned prompt>\nGBT: <response><END>`), with byte and bit counts.
