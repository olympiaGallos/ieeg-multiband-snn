"""Spiking decoder, INT4 weight-only quantization, and streaming inference.

The same decoder is used for both encodings; only the input dimension differs:

    wideband   input_dim = n_channels
    multiband  input_dim = n_bands * n_channels   (bio: n_bands = 6)

Training is done elsewhere. This module loads a trained, BatchNorm-folded
checkpoint, optionally replaces the linear weights with their INT4
reconstruction, and runs stateful streaming inference.
"""

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


# Simulation step (s), rolling readout length (bins), spiking threshold.
DT = 0.1
WINDOW = 30
THRESHOLD = 1.0

# Streaming chunk size. Chunks are a memory device only; they do not reset
# the network state or the readout history.
STREAM_CHUNK_BINS = 512

# Default synaptic / membrane time constants for the multiband (bio) encoding.
BIO_TAU_SYN = 0.3
BIO_TAU_MEM = 0.2


class SynapticSpikeSNN(nn.Module):
    """Two-layer synaptic-LIF decoder.

    State tuple: (hidden synaptic current, hidden membrane,
                  output synaptic current, output membrane).
    state=None starts from zero; passing the returned state continues the
    sequence. BatchNorm is applied during training only and is folded into
    fc1 before inference (eval-mode BN is an exact affine map).
    """

    def __init__(self, input_dim, tau_syn, tau_mem):
        super().__init__()

        self.input_dim = int(input_dim)
        self.hidden_dim = max(1, input_dim // 2)
        self.tau_syn = float(tau_syn)
        self.tau_mem = float(tau_mem)

        self.bn_input = nn.BatchNorm1d(input_dim)
        self.fc1 = nn.Linear(input_dim, self.hidden_dim)
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(self.hidden_dim, 2)

        self.register_buffer(
            "fc1_folded_weight", torch.zeros_like(self.fc1.weight)
        )
        self.register_buffer(
            "fc1_folded_bias", torch.zeros_like(self.fc1.bias)
        )
        self.register_buffer("folded", torch.zeros((), dtype=torch.bool))

        options = dict(
            alpha=math.exp(-DT / tau_syn),
            beta=math.exp(-DT / tau_mem),
            threshold=THRESHOLD,
            learn_alpha=False,
            learn_beta=False,
            learn_threshold=False,
            init_hidden=False,
            reset_mechanism="subtract",
            reset_delay=True,
        )

        self.lif1 = snn.Synaptic(spike_grad=surrogate.atan(), **options)
        self.lif_out = snn.Synaptic(spike_grad=surrogate.fast_sigmoid(), **options)

    @torch.no_grad()
    def fold_batchnorm(self):
        """Fold eval-mode bn_input into fc1 so inference runs without BN."""
        bn = self.bn_input
        if bn.running_mean is None or bn.weight is None:
            raise RuntimeError(
                "bn_input must be affine and track running statistics."
            )

        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        shift = bn.bias - bn.running_mean * scale

        self.fc1_folded_weight.copy_(self.fc1.weight * scale)
        self.fc1_folded_bias.copy_(self.fc1.bias + self.fc1.weight @ shift)
        self.folded.fill_(True)
        return self

    def train(self, mode=True):
        if mode:
            self.folded.fill_(False)
        return super().train(mode)

    def initial_state(self, x):
        hidden = x.new_zeros(x.shape[0], self.hidden_dim)
        output = x.new_zeros(x.shape[0], 2)
        return hidden, hidden.clone(), output, output.clone()

    def forward(self, x, state=None):
        if x.ndim != 3 or x.shape[2] != self.input_dim or x.shape[1] < 1:
            raise ValueError(f"Expected nonempty [B,T,{self.input_dim}].")
        if not self.training and not bool(self.folded):
            raise RuntimeError("Call fold_batchnorm() before inference.")

        if state is None:
            state = self.initial_state(x)

        syn1, mem1, syn2, mem2 = state
        outputs = []

        for t in range(x.shape[1]):
            if self.training:
                current1 = self.fc1(self.bn_input(x[:, t]))
            else:
                current1 = nn.functional.linear(
                    x[:, t], self.fc1_folded_weight, self.fc1_folded_bias
                )

            spk1, syn1, mem1 = self.lif1(current1, syn1, mem1)

            current2 = self.fc2(self.dropout(spk1))
            spk2, syn2, mem2 = self.lif_out(current2, syn2, mem2)
            outputs.append(spk2)

        return torch.stack(outputs, dim=1), (syn1, mem1, syn2, mem2)


@torch.no_grad()
def quantize_weight_int4(weight):
    """Symmetric per-output-channel INT4 weight-only quantization.

    weight: [out_features, in_features]. Integer codes lie in [-7, 7] with
    one FP32 scale per output neuron and no calibration data. Returns the
    integer codes, the scales, and the dequantized reconstruction.
    """
    if weight.ndim != 2 or not torch.isfinite(weight).all():
        raise ValueError("Expected a finite two-dimensional weight matrix.")

    maximum = weight.abs().amax(dim=1, keepdim=True)
    scale = torch.where(maximum > 0, maximum / 7.0, torch.ones_like(maximum))
    integers = torch.round(weight / scale).clamp(-7, 7).to(torch.int8)
    reconstructed = integers.to(weight.dtype) * scale

    return integers, scale, reconstructed


@torch.no_grad()
def quantize_model_int4(model):
    """Return a copy of a folded model with INT4-reconstructed fc1/fc2 weights.

    Biases and neuron states stay FP32. BatchNorm is not re-folded.
    """
    if not bool(model.folded):
        raise RuntimeError("Fold BatchNorm before quantizing.")

    q_model = copy.deepcopy(model).eval()

    _, _, fc1_recon = quantize_weight_int4(model.fc1_folded_weight)
    _, _, fc2_recon = quantize_weight_int4(model.fc2.weight)

    q_model.fc1_folded_weight.copy_(fc1_recon)
    q_model.fc2.weight.copy_(fc2_recon)
    return q_model


@torch.no_grad()
def streaming_predictions(model, x, chunk_bins=STREAM_CHUNK_BINS,
                          return_traces=False):
    """Stateful streaming inference over a single recording.

    x: [T, input_dim]. Each bin is processed once; synaptic/membrane state
    and the output-spike history carry across chunks. A window prediction is
    emitted once WINDOW output bins are available, giving T - WINDOW + 1
    predictions from the trailing-window firing-rate argmax.
    """
    model.eval()
    device = next(model.parameters()).device

    state = None
    history = x.new_empty((0, 2), device=device)
    predictions = []
    rate_chunks = []
    spike_chunks = []

    for start in range(0, len(x), chunk_bins):
        chunk = x[start:start + chunk_bins].to(device).unsqueeze(0)
        spikes, state = model(chunk, state=state)
        spikes = spikes[0]

        if return_traces:
            spike_chunks.append(spikes.cpu())

        combined = torch.cat([history, spikes], dim=0)

        if len(combined) >= WINDOW:
            prefix = torch.cat(
                [combined.new_zeros(1, 2), combined.cumsum(dim=0)], dim=0
            )
            rates = (prefix[WINDOW:] - prefix[:-WINDOW]) / WINDOW
            predictions.append(rates.argmax(dim=1).cpu())

            if return_traces:
                rate_chunks.append(rates.cpu())

        history = (
            combined[-(WINDOW - 1):].clone() if WINDOW > 1 else combined[:0]
        )

    if not predictions:
        raise ValueError("Recording shorter than the readout window.")

    prediction = torch.cat(predictions).numpy()
    assert len(prediction) == len(x) - WINDOW + 1

    if return_traces:
        rates_out = torch.cat(rate_chunks).numpy().astype(np.float32)
        spikes_out = torch.cat(spike_chunks).numpy().astype(np.float32)
        return prediction, rates_out, spikes_out

    return prediction


def load_folded_model(checkpoint_path, device="cpu"):
    """Load a trained checkpoint and return the FP32 folded model."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    model = SynapticSpikeSNN(
        input_dim=int(checkpoint["input_dim"]),
        tau_syn=float(checkpoint["tau_syn"]),
        tau_mem=float(checkpoint["tau_mem"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    if not bool(model.folded):
        raise RuntimeError(f"Checkpoint is not BatchNorm-folded: {checkpoint_path}")
    return model


def _self_test():
    """Build both encodings, fold, quantize, and run streaming inference."""
    torch.manual_seed(0)
    n_channels, n_bands, T = 8, 6, 200

    for name, input_dim in (
        ("wideband", n_channels),
        ("multiband", n_bands * n_channels),
    ):
        model = SynapticSpikeSNN(input_dim, BIO_TAU_SYN, BIO_TAU_MEM)
        # Populate running statistics, then fold as after training.
        model.train()
        model(torch.randn(4, 20, input_dim))
        model.eval()
        model.fold_batchnorm()

        x = (torch.rand(T, input_dim) < 0.1).float()
        fp32_pred = streaming_predictions(model, x)

        q_model = quantize_model_int4(model)
        int4_pred = streaming_predictions(q_model, x)

        codes, scales, _ = quantize_weight_int4(model.fc1_folded_weight)
        assert int(codes.min()) >= -7 and int(codes.max()) <= 7
        assert len(fp32_pred) == len(int4_pred) == T - WINDOW + 1
        agree = float(np.mean(fp32_pred == int4_pred))
        print(f"{name:10s} D={input_dim:3d}  preds={len(fp32_pred)}  "
              f"FP32/INT4 agreement={agree:.3f}")

    print("self-test OK")


if __name__ == "__main__":
    _self_test()
