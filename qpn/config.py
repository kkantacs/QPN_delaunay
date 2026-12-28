"""Settings of the three experiments in the paper."""

LR = {'qpn': 0.03, 'ptr': 0.01}      # selected on validation data, see `lr_search`
LR_GRID = [0.01, 0.03, 0.1]
COMMON = dict(epochs=50, batch_size=128, val_size=500, lr=LR)

# number of parameters (approx.) -> configuration, n = 4
SWEEP_QPN = {300: dict(d_in=3, d_h=2, qubits=2),      # a 3-qubit QPN has at least 312 parameters
             **{100 * (k + 2): dict(d_in=k, d_h=k, qubits=3) for k in range(2, 14)}}
SWEEP_PTR = {size: dict(d_in=d_in, d_h=d_h) for size, d_in, d_h in [
    (300, 2, 4), (400, 5, 4), (500, 4, 5), (600, 6, 5), (700, 5, 6), (800, 7, 6), (900, 5, 7),
    (1000, 10, 6), (1100, 8, 7), (1200, 10, 7), (1300, 8, 8), (1400, 9, 8), (1500, 7, 9)]}

EXPERIMENTS = {
    # main comparison
    'n4': dict(COMMON, n=4, train_size=8000, test_size=800, seeds=[0, 1, 2, 3, 4],
               models=[('qpn', 1000, dict(d_in=8, d_h=8, qubits=3)),      # 998 parameters
                       ('ptr', 1000, dict(d_in=10, d_h=6))]),             # 976
    'n5': dict(COMMON, n=5, train_size=10000, test_size=1000, seeds=[0, 1, 2, 3, 4],
               models=[('qpn', 1300, dict(d_in=8, d_h=8, qubits=4)),      # 1,292
                       ('ptr', 1300, dict(d_in=8, d_h=8))]),              # 1,316
    # number of trainable parameters, n = 4
    'sweep_n4': dict(COMMON, n=4, train_size=5000, test_size=500, seeds=[0, 1, 2],
                     models=[(kind, size, table[size]) for size in SWEEP_QPN
                             for kind, table in (('ptr', SWEEP_PTR), ('qpn', SWEEP_QPN))]),
}
