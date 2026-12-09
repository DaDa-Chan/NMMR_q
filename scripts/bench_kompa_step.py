# Time one training step of Kompa NMMR (Demand MLP b=1000; dSprites CNN b=256) on GPU.
import sys, time, torch
sys.path.insert(0, sys.argv[1])
from src.models.NMMR.NMMR_model import MLP_for_NMMR, cnn_for_dsprite
from src.models.NMMR.NMMR_loss import NMMR_loss
from src.models.NMMR.kernel_utils import calculate_kernel_matrix
dev = 'cuda'

def timeit(step, n_warm=50, n=300):
    for _ in range(n_warm): step()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): step()
    torch.cuda.synchronize(); return (time.time() - t) / n

# Demand
for depth in (3, 4):
    m = MLP_for_NMMR(2, {"network_width": 80, "network_depth": depth}).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=3e-6)
    AW, AZ, y = torch.randn(1000, 2, device=dev), torch.randn(1000, 2, device=dev), torch.randn(1000, 1, device=dev)
    def step():
        opt.zero_grad(); loss = NMMR_loss(m(AW), y, calculate_kernel_matrix(AZ), "V_statistic"); loss.backward(); opt.step()
    print(f"demand depth{depth} b=1000: {timeit(step)*1e3:.2f} ms/step")

# dSprites
m = cnn_for_dsprite({"batch_size": 256}).to(dev)
opt = torch.optim.Adam(m.parameters(), lr=3e-5, weight_decay=3e-7)
A, W = torch.rand(256, 4096, device=dev), torch.rand(256, 4096, device=dev)
Z, y = torch.randn(256, 3, device=dev), torch.randn(256, 1, device=dev)
def step():
    opt.zero_grad()
    pred = m(A.reshape(-1, 1, 64, 64), W.reshape(-1, 1, 64, 64))
    K = calculate_kernel_matrix(torch.cat((0.05 * A, Z), 1))
    loss = NMMR_loss(pred, y, K, "V_statistic"); loss.backward(); opt.step()
print(f"dsprite b=256: {timeit(step, 10, 60)*1e3:.2f} ms/step, peak mem {torch.cuda.max_memory_allocated()/2**30:.2f} GB")

# dSprites predict: 588 test A x 1000 W, batches of 200 pairs
torch.cuda.synchronize(); t = time.time()
with torch.no_grad():
    Wv = torch.rand(1000, 1, 64, 64, device=dev)
    for a in range(588):
        Ai = torch.rand(1, 1, 64, 64, device=dev).expand(200, -1, -1, -1)
        for j in range(0, 1000, 200): m(Ai, Wv[j:j+200])
torch.cuda.synchronize(); print(f"dsprite predict: {time.time()-t:.1f} s")
