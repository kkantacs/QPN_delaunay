"""Exact state-vector simulation of the QNN circuit in PyTorch.

A batch of states has shape (G, B, 2**q): G independent circuits, B inputs, q qubits.
Qubit 0 is the most significant bit of the basis index.
"""
import torch


def rx(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    z = torch.zeros_like(c)
    return torch.stack([torch.complex(c, z), torch.complex(z, -s),
                        torch.complex(z, -s), torch.complex(c, z)], -1).reshape(*t.shape, 2, 2)


def ry(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    z = torch.zeros_like(c)
    return torch.stack([torch.complex(c, z), torch.complex(-s, z),
                        torch.complex(s, z), torch.complex(c, z)], -1).reshape(*t.shape, 2, 2)


def rz(t):
    z = torch.zeros_like(t)
    e_m = torch.complex(torch.cos(t / 2), -torch.sin(t / 2))
    e_p = torch.complex(torch.cos(t / 2), torch.sin(t / 2))
    zc = torch.complex(z, z)
    return torch.stack([e_m, zc, zc, e_p], -1).reshape(*t.shape, 2, 2)


def apply_1q(state, U, wire, q):
    """Apply the one-qubit gate U (..., 2, 2) to qubit `wire` of state (..., 2**q)."""
    lead = state.shape[:-1]
    st = state.reshape(*lead, 2 ** wire, 2, 2 ** (q - wire - 1))
    st = torch.einsum('...ab,...ibj->...iaj', U, st)
    return st.reshape(*lead, 2 ** q)


def cnot_chain_index(q):
    """Index array `inv` with new_state = old_state[inv] for CNOT(0,1), CNOT(1,2), ..., CNOT(q-2,q-1)."""
    inv = [0] * 2 ** q
    for idx in range(2 ** q):
        bits = [(idx >> (q - 1 - w)) & 1 for w in range(q)]
        for w in range(q - 1):
            bits[w + 1] ^= bits[w]
        inv[sum(b << (q - 1 - w) for w, b in enumerate(bits))] = idx
    return torch.tensor(inv, dtype=torch.long)


def z_eigenvalues(q):
    """Matrix (2**q, q) with the eigenvalue of Z_k on every basis state."""
    return torch.tensor([[1.0 - 2.0 * ((idx >> (q - 1 - w)) & 1) for w in range(q)]
                         for idx in range(2 ** q)])


def run_circuit(phi, theta, reupload, cnot, z_eig):
    """Run the circuit and return the expectation values z_k = <Z_k>, shape (G, B, q).

    phi      (G, B, q)     encoding angles; the encoding is U(phi) = prod_k R_y(phi_k) R_x(phi_k)
    theta    (G, L, q, 3)  trainable angles (R_z, R_y, R_x); V_l = CNOT chain * prod_k R_x R_y R_z
    reupload (s_1,...,s_L) s_l = 1 applies U(phi) again after the trainable layer V_l
    """
    G, B, q = phi.shape
    U = torch.matmul(ry(phi), rx(phi))          # R_x acts first
    col = U[..., :, 0]                          # one-qubit states U(phi_k)|0>
    state = col[:, :, 0, :]
    for w in range(1, q):
        state = (state.unsqueeze(-1) * col[:, :, w, :].unsqueeze(-2)).reshape(G, B, -1)
    for l, s_l in enumerate(reupload):
        t = theta[:, l]
        V = rx(t[..., 2]) @ ry(t[..., 1]) @ rz(t[..., 0])   # R_z acts first
        for w in range(q):
            state = apply_1q(state, V[:, w].unsqueeze(1), w, q)
        state = state[..., cnot]
        if s_l:
            for w in range(q):
                state = apply_1q(state, U[:, :, w], w, q)
    probs = state.real ** 2 + state.imag ** 2
    return probs @ z_eig
