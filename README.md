# SG-MCL core model

Core PyTorch model implementation: bounded spectral residual adapter, adaptive RGB encoding, frozen CLIP encoders, spectrum-conditioned prompts, class anchors and joint classification/alignment loss.

## Installation

Use Python 3.10+ and install requirements.txt. OpenAI CLIP weights are downloaded on first use.

## Usage

    from model import SGMCL, Variant, objective
    model = SGMCL()
    logits, features, anchors = model(amplitude, profile)
    loss = objective(logits, features, anchors, target, weight=0.5, temperature=0.07)
    logits, features, _ = model(amplitude, profile, with_text=False)

Inputs are one participant's precomputed, quantile-scaled CWT amplitude tensor [windows, 3, 89, 1000] in [0, 0.5], and relative band-power profile [1, 3, 5]. Frequencies span 1 to 45 Hz at 0.5 Hz intervals. MODMA electrode order is Fp1/Fpz/Fp2. For MPHC use SGMCL(channels=("Fp1", "Fz", "Fp2")).

Both candidate class anchors are constructed during training without a diagnosis argument; the target enters the loss only. EEG-only inference omits the text branch.
