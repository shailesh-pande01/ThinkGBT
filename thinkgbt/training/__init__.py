"""Training pipeline for ThinkGBT."""


def __getattr__(name: str):
    if name == "train":
        from thinkgbt.training.train import train

        return train
    raise AttributeError(name)
