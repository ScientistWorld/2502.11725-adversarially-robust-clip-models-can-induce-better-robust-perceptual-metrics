"""Failed run: the method crashes. Old gym: an unlisted failed method was
simply absent from the scores (the rank skips missing values)."""


def load_encoder(device):
    raise RuntimeError("simulated failure: training diverged, no checkpoint")
