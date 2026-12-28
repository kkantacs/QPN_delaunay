"""The Quantum Pointer Network (QPN) and the classical Pointer Network (Ptr-Net).

Both models share the same pointer-network skeleton. The QPN replaces the LSTM cells and the two
matrices W_1, W_2 of the attention with quantum neural networks.
"""
import math

import torch
import torch.nn as nn

from .circuit import cnot_chain_index, run_circuit, z_eigenvalues


class QNN(nn.Module):
    """`groups` independent quantum neural networks Q(x) = o of the same shape, evaluated in parallel.

    1. Encoding layer:        phi = pi * tanh(W_in x + b_in)   (Bounded Angle Projection), then U(phi)
    2. Parameterized circuit: L trainable layers with data re-uploading switches s_l
    3. Measurement layer:     z_k = <Z_k>, then o = W_out z + b_out
    """

    def __init__(self, d_in, d_out, qubits, layers=2, reupload=(0, 1), groups=1):
        super().__init__()
        assert len(reupload) == layers, 'give one switch s_l for every layer'
        self.reupload = tuple(reupload)
        self.w_in = nn.Parameter(torch.randn(groups, d_in, qubits) / math.sqrt(d_in))
        self.b_in = nn.Parameter(torch.zeros(groups, 1, qubits))
        self.theta = nn.Parameter(torch.rand(groups, layers, qubits, 3) * 2 * math.pi)
        self.w_out = nn.Parameter(torch.randn(groups, qubits, d_out) / math.sqrt(qubits))
        self.b_out = nn.Parameter(torch.zeros(groups, 1, d_out))
        self.register_buffer('cnot', cnot_chain_index(qubits), persistent=False)
        self.register_buffer('z_eig', z_eigenvalues(qubits), persistent=False)

    def forward(self, x):
        """x (B, d_in) is given to every group; returns (groups, B, d_out)."""
        phi = torch.tanh(torch.einsum('bi,giq->gbq', x, self.w_in) + self.b_in) * math.pi
        z = run_circuit(phi, self.theta, self.reupload, self.cnot, self.z_eig)
        return torch.einsum('gbq,gqo->gbo', z, self.w_out) + self.b_out


class QLSTMCell(nn.Module):
    """LSTM cell in which the three gates and the candidate cell state are computed by four QNNs."""

    def __init__(self, d_in, d_h, qubits, layers, reupload):
        super().__init__()
        self.q = QNN(d_in + d_h, d_h, qubits, layers, reupload, groups=4)   # Q_f, Q_in, Q_c, Q_out

    def forward(self, p, state):
        h, c = state
        f, i, cand, o = self.q(torch.cat([p, h], -1))
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(cand)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class QuantumAttention(nn.Module):
    """u_i^j = v^t tanh(Q_1(h_j^enc) + Q_2(h_i^dec))"""

    def __init__(self, d_h, qubits, layers, reupload):
        super().__init__()
        self.q1 = QNN(d_h, d_h, qubits, layers, reupload)
        self.q2 = QNN(d_h, d_h, qubits, layers, reupload)
        self.v = nn.Parameter(torch.randn(d_h) / d_h ** 0.5)

    def encode(self, H):
        """Q_1 on all encoder states; computed once for each input."""
        B, m, d = H.shape
        return self.q1(H.reshape(B * m, d))[0].reshape(B, m, d)

    def forward(self, ref, h):
        return torch.tanh(ref + self.q2(h)[0].unsqueeze(1)) @ self.v


class ClassicalAttention(nn.Module):
    """u_i^j = v^t tanh(W_1 h_j^enc + W_2 h_i^dec)"""

    def __init__(self, d_h):
        super().__init__()
        self.w1 = nn.Linear(d_h, d_h, bias=False)
        self.w2 = nn.Linear(d_h, d_h, bias=False)
        self.v = nn.Parameter(torch.randn(d_h) / d_h ** 0.5)

    def encode(self, H):
        return self.w1(H)

    def forward(self, ref, h):
        return torch.tanh(ref + self.w2(h).unsqueeze(1)) @ self.v


class PointerNetwork(nn.Module):
    """Shared skeleton. Subclasses set `embed`, `encoder`, `decoder` and `attention`.

    The input sequence is (e, p_1, ..., p_n), where e is a trainable end symbol. Pointer 0 selects the
    end symbol and pointer j selects the point p_j.
    """

    def _init_symbols(self, d_h):
        self.d_h = d_h
        self.y0 = nn.Parameter(torch.zeros(1, 2))              # start vector of the decoder
        self.end = nn.Parameter(0.1 * torch.randn(1, 1, 2))    # end symbol

    def forward(self, points, task, target=None):
        """points (B, n, 2).

        With `target` (B, T), padded with -1: teacher forcing. Returns the log-probabilities of the target
        pointers (B, T) and a mask of the real (not padded) steps.
        Without `target`: greedy decoding. Returns the predicted pointers (B, T').
        """
        B, n, _ = points.shape
        x = self.embed(torch.cat([self.end.expand(B, -1, -1), points], 1))
        h = c = x.new_zeros(B, self.d_h)
        H = []
        for j in range(n + 1):
            h, c = self.encoder(x[:, j], (h, c))
            H.append(h)
        ref = self.attention.encode(torch.stack(H, 1))

        rows = torch.arange(B)
        mask = task.init_state(B, n)
        y = self.embed(self.y0).expand(B, -1)
        log_probs, pointers, real = [], [], []
        for t in range(target.shape[1] if target is not None else task.max_len(n)):
            if target is None and mask['done'].all():
                break
            h, c = self.decoder(y, (h, c))
            u = self.attention(ref, h).masked_fill(task.forbidden(mask, t), float('-inf'))
            logp = torch.log_softmax(u, -1)
            if target is not None:
                idx = target[:, t].clamp_min(0)
                log_probs.append(logp[rows, idx])
                real.append(~mask['done'] & (target[:, t] >= 0))
            else:
                idx = logp.argmax(-1)
                pointers.append(idx)
            task.update(mask, idx, t)
            y = x[rows, idx]
        if target is not None:
            return torch.stack(log_probs, 1), torch.stack(real, 1)
        return torch.stack(pointers, 1)


class QPN(PointerNetwork):
    """Quantum Pointer Network: ten QNNs (4 encoder, 4 decoder, 2 attention)."""

    def __init__(self, d_in, d_h, qubits, layers=2, reupload=(0, 1)):
        super().__init__()
        self.embed = nn.Linear(2, d_in)
        self.encoder = QLSTMCell(d_in, d_h, qubits, layers, reupload)
        self.decoder = QLSTMCell(d_in, d_h, qubits, layers, reupload)
        self.attention = QuantumAttention(d_h, qubits, layers, reupload)
        self._init_symbols(d_h)


class PtrNet(PointerNetwork):
    """Classical Pointer Network (Vinyals et al., 2015)."""

    def __init__(self, d_in, d_h):
        super().__init__()
        self.embed = nn.Linear(2, d_in)
        self.encoder = nn.LSTMCell(d_in, d_h)
        self.decoder = nn.LSTMCell(d_in, d_h)
        self.attention = ClassicalAttention(d_h)
        self._init_symbols(d_h)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
