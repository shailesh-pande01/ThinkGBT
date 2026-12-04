"""Acceptance evaluation suite for ThinkGBT v0.1."""


def __getattr__(name: str):
    if name == "run_acceptance":
        from thinkgbt.evaluation.acceptance import run_acceptance

        return run_acceptance
    raise AttributeError(name)
