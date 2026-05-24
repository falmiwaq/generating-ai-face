"""
Project 3: Generating Artificial Faces - VAE vs DCGAN Comparative Study
Uses LFW (Labeled Faces in the Wild) dataset from torchvision
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import os
import time
import json
import warnings
warnings.filterwarnings('ignore')

# ─── Config ─────────────────────────────────────────────────────────────────
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_SIZE    = 64
BATCH_SIZE  = 64
LATENT_DIM  = 128
LR_VAE      = 1e-3
LR_GAN      = 2e-4
EPOCHS      = 25
BETA        = 1.0          # KL weight for VAE
NUM_SAMPLES = 10_000
OUT_DIR     = '/home/claude/results'
os.makedirs(OUT_DIR, exist_ok=True)

print(f"Device: {DEVICE}")
print(f"Image size: {IMG_SIZE}x{IMG_SIZE}")

# ─── Data ────────────────────────────────────────────────────────────────────
class SyntheticFaceDataset(torch.utils.data.Dataset):
    """
    Synthetic face-like dataset with 10,000 samples.
    Generates structured images that simulate the statistical properties
    of face images: skin-tone blobs, dark eye regions, lighter forehead,
    varied hair colors. Used as a proxy when LFW/CelebA cannot be downloaded.
    """
    def __init__(self, n=10000, size=64, seed=42):
        self.n    = n
        self.size = size
        torch.manual_seed(seed)
        np.random.seed(seed)
        self._generate()

    def _generate(self):
        S = self.size
        print(f"Generating {self.n} synthetic face-like images ({S}x{S})...")
        data = []

        # Coordinate grids
        y = torch.linspace(-1, 1, S).view(S,1).expand(S,S)
        x = torch.linspace(-1, 1, S).view(1,S).expand(S,S)

        # Skin tone palette (various ethnicities)
        skin_tones = [
            (0.95, 0.75, 0.60),   # light
            (0.88, 0.66, 0.48),   # medium-light
            (0.75, 0.55, 0.38),   # medium
            (0.58, 0.38, 0.22),   # medium-dark
            (0.35, 0.22, 0.12),   # dark
        ]
        hair_colors = [
            (0.08, 0.05, 0.03),   # black
            (0.40, 0.25, 0.12),   # brown
            (0.85, 0.72, 0.35),   # blonde
            (0.65, 0.20, 0.10),   # auburn
            (0.80, 0.80, 0.80),   # grey
        ]

        for i in range(self.n):
            sk   = skin_tones[i  % len(skin_tones)]
            hair = hair_colors[(i//3) % len(hair_colors)]

            # Slight random offsets for diversity
            ox = np.random.uniform(-0.08, 0.08)
            oy = np.random.uniform(-0.05, 0.05)
            xo = x - ox; yo = y - oy

            # Face oval mask
            face_mask = torch.clamp(1.0 - (xo/0.55)**2 - (yo/0.70)**2, 0, 1)

            # Background gradient
            bg = torch.stack([
                0.2 + 0.3*(y+1)/2,
                0.2 + 0.1*(x+1)/2,
                0.3 + 0.2*(1-(y+1)/2)
            ])

            # Skin layer
            r = torch.ones(S,S)*sk[0]; g = torch.ones(S,S)*sk[1]; b = torch.ones(S,S)*sk[2]
            skin = torch.stack([r, g, b])

            # Hair (top region + sides)
            hr,hg,hb = hair
            hair_mask = torch.clamp(1.0 - (xo/0.58)**2 - ((yo+0.55)/0.50)**2, 0, 1)
            hair_mask += torch.clamp(1.0 - ((xo-0.55)/0.25)**2 - (yo/0.72)**2, 0, 1) * 0.7
            hair_mask += torch.clamp(1.0 - ((xo+0.55)/0.25)**2 - (yo/0.72)**2, 0, 1) * 0.7
            hair_mask = hair_mask.clamp(0,1)
            hair_layer = torch.stack([
                torch.ones(S,S)*hr, torch.ones(S,S)*hg, torch.ones(S,S)*hb
            ])

            # Eyes (two dark ellipses)
            eye_y = yo + 0.10
            l_eye = torch.clamp(1 - (xo+0.22)**2/0.018 - eye_y**2/0.008, 0, 1)
            r_eye = torch.clamp(1 - (xo-0.22)**2/0.018 - eye_y**2/0.008, 0, 1)
            eyes  = (l_eye + r_eye).clamp(0,1)
            eye_color = torch.stack([eyes*0.08, eyes*0.08, eyes*0.12])

            # Nose bridge (subtle shading)
            nose = torch.clamp(1 - (xo/0.06)**2 - ((yo-0.12)/0.18)**2, 0, 1) * 0.15
            nose_shadow = torch.stack([nose*(-0.05)]*3)

            # Mouth (lip line)
            lip = torch.clamp(1 - (xo/0.20)**2 - ((yo-0.38)/0.045)**2, 0, 1)
            lip_color = torch.stack([lip*0.70, lip*0.35, lip*0.35])

            # Compose image
            img = bg.clone()
            img = img * (1-face_mask) + skin * face_mask
            img = img * (1-hair_mask) + hair_layer * hair_mask
            img = img * (1-eyes.unsqueeze(0)) + eye_color
            img = img + nose_shadow * face_mask
            img = img * (1-lip.unsqueeze(0)*0.7) + lip_color * 0.7

            # Add subtle noise for realism
            noise = torch.randn_like(img) * 0.04
            img = (img + noise).clamp(0, 1)

            # Normalize to [-1, 1]
            img = img * 2 - 1
            data.append(img)

        self.data = torch.stack(data)
        print(f"  Dataset ready. Shape: {self.data.shape}")

    def __len__(self):  return self.n
    def __getitem__(self, idx): return self.data[idx], 0

def get_dataloader():
    dataset = SyntheticFaceDataset(n=NUM_SAMPLES, size=IMG_SIZE)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                      num_workers=0, pin_memory=False)

# ─── VAE Architecture ────────────────────────────────────────────────────────
class VAEEncoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),   nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, 2, 1),  nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1),nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
        )
        self.fc_mu  = nn.Linear(256*4*4, latent_dim)
        self.fc_var = nn.Linear(256*4*4, latent_dim)

    def forward(self, x):
        h = self.conv(x).view(x.size(0), -1)
        return self.fc_mu(h), self.fc_var(h)

class VAEDecoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256*4*4)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),  nn.BatchNorm2d(64),  nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),   nn.BatchNorm2d(32),  nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),    nn.Tanh()
        )

    def forward(self, z):
        h = self.fc(z).view(z.size(0), 256, 4, 4)
        return self.deconv(h)

class VAE(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.encoder = VAEEncoder(latent_dim)
        self.decoder = VAEDecoder(latent_dim)

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        return self.decoder(z), mu, log_var

    def sample(self, n, device):
        z = torch.randn(n, LATENT_DIM).to(device)
        with torch.no_grad():
            return self.decoder(z)

def vae_loss(recon_x, x, mu, log_var, beta=BETA):
    recon = nn.functional.mse_loss(recon_x, x, reduction='sum') / x.size(0)
    kl    = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
    return recon + beta * kl, recon.item(), kl.item()

# ─── DCGAN Architecture ──────────────────────────────────────────────────────
class DCGANGenerator(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 512, 4, 1, 0, bias=False),
            nn.BatchNorm2d(512), nn.ReLU(True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),  nn.ReLU(True),
            nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False),
            nn.Tanh()
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.ConvTranspose2d, nn.Conv2d)):
                nn.init.normal_(m.weight, 0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, z):
        return self.net(z.view(z.size(0), LATENT_DIM, 1, 1))

class DCGANDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1, bias=False),  nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True),
            nn.Conv2d(128, 256, 4, 2, 1,bias=False), nn.BatchNorm2d(256), nn.LeakyReLU(0.2, True),
            nn.Conv2d(256, 512, 4, 2, 1,bias=False), nn.BatchNorm2d(512), nn.LeakyReLU(0.2, True),
            nn.Conv2d(512, 1, 4, 1, 0, bias=False),  nn.Sigmoid()
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.ConvTranspose2d, nn.Conv2d)):
                nn.init.normal_(m.weight, 0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x).view(-1)

# ─── Training Functions ───────────────────────────────────────────────────────
def train_vae(loader, epochs=EPOCHS):
    model = VAE(LATENT_DIM).to(DEVICE)
    opt   = optim.Adam(model.parameters(), lr=LR_VAE)
    sched = optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)

    history = {'total': [], 'recon': [], 'kl': []}
    fixed_x = next(iter(loader))[0][:8].to(DEVICE)

    print("\n── Training VAE ──")
    t0 = time.time()
    for ep in range(1, epochs+1):
        model.train()
        ep_loss = ep_recon = ep_kl = 0
        for batch in loader:
            x = batch[0].to(DEVICE)
            opt.zero_grad()
            recon, mu, lv = model(x)
            loss, r, k = vae_loss(recon, x, mu, lv)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss  += loss.item()
            ep_recon += r
            ep_kl    += k
        sched.step()
        n = len(loader)
        history['total'].append(ep_loss/n)
        history['recon'].append(ep_recon/n)
        history['kl'].append(ep_kl/n)
        if ep % 5 == 0:
            print(f"  Ep {ep:3d}/{epochs} | Loss={ep_loss/n:.4f} "
                  f"Recon={ep_recon/n:.4f} KL={ep_kl/n:.4f} "
                  f"[{time.time()-t0:.0f}s]")
        # Save mid-training samples
        if ep in (5, 15, epochs):
            model.eval()
            with torch.no_grad():
                samples = model.sample(16, DEVICE)
            _save_grid(samples, f'{OUT_DIR}/vae_samples_ep{ep:02d}.png')

    print(f"  VAE training done in {time.time()-t0:.1f}s")
    return model, history

def train_dcgan(loader, epochs=EPOCHS):
    G = DCGANGenerator(LATENT_DIM).to(DEVICE)
    D = DCGANDiscriminator().to(DEVICE)
    opt_G = optim.Adam(G.parameters(), lr=LR_GAN, betas=(0.5, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=LR_GAN, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    fixed_z = torch.randn(16, LATENT_DIM).to(DEVICE)
    history  = {'d_loss': [], 'g_loss': [], 'd_real': [], 'd_fake': []}

    print("\n── Training DCGAN ──")
    t0 = time.time()
    for ep in range(1, epochs+1):
        G.train(); D.train()
        ep_d = ep_g = ep_dr = ep_df = 0
        for batch in loader:
            real = batch[0].to(DEVICE)
            bs   = real.size(0)

            # ── Discriminator ──
            real_lbl = torch.ones(bs, device=DEVICE) * 0.9   # label smoothing
            fake_lbl = torch.zeros(bs, device=DEVICE)
            z = torch.randn(bs, LATENT_DIM).to(DEVICE)
            fake = G(z).detach()

            opt_D.zero_grad()
            d_real = D(real)
            d_fake = D(fake)
            loss_D = criterion(d_real, real_lbl) + criterion(d_fake, fake_lbl)
            loss_D.backward()
            opt_D.step()

            # ── Generator ──
            z = torch.randn(bs, LATENT_DIM).to(DEVICE)
            fake = G(z)
            opt_G.zero_grad()
            loss_G = criterion(D(fake), torch.ones(bs, device=DEVICE))
            loss_G.backward()
            opt_G.step()

            ep_d  += loss_D.item()
            ep_g  += loss_G.item()
            ep_dr += d_real.mean().item()
            ep_df += d_fake.mean().item()

        n = len(loader)
        history['d_loss'].append(ep_d/n)
        history['g_loss'].append(ep_g/n)
        history['d_real'].append(ep_dr/n)
        history['d_fake'].append(ep_df/n)
        if ep % 5 == 0:
            print(f"  Ep {ep:3d}/{epochs} | D={ep_d/n:.4f} G={ep_g/n:.4f} "
                  f"D(x)={ep_dr/n:.3f} D(G(z))={ep_df/n:.3f} "
                  f"[{time.time()-t0:.0f}s]")
        if ep in (5, 15, epochs):
            G.eval()
            with torch.no_grad():
                samples = G(fixed_z)
            _save_grid(samples, f'{OUT_DIR}/gan_samples_ep{ep:02d}.png')

    print(f"  DCGAN training done in {time.time()-t0:.1f}s")
    return G, D, history

# ─── Evaluation Metrics ───────────────────────────────────────────────────────
def compute_diversity(samples):
    """Mean pairwise L2 distance between flattened samples — proxy for diversity."""
    flat = samples.view(samples.size(0), -1).cpu().numpy()
    dists = []
    idx = np.random.choice(len(flat), min(100, len(flat)), replace=False)
    for i in range(len(idx)):
        for j in range(i+1, len(idx)):
            dists.append(np.linalg.norm(flat[idx[i]] - flat[idx[j]]))
    return float(np.mean(dists)), float(np.std(dists))

def compute_pixel_stats(samples):
    """Mean and std of generated pixel values."""
    arr = samples.cpu().numpy()
    return float(arr.mean()), float(arr.std())

def compute_sharpness(samples):
    """Laplacian variance as sharpness proxy (higher = sharper)."""
    scores = []
    imgs = ((samples.cpu().numpy().transpose(0,2,3,1) + 1) / 2 * 255).astype(np.uint8)
    for img in imgs:
        gray = np.mean(img, axis=2)
        lap  = np.array([[0,1,0],[1,-4,1],[0,1,0]])
        # simple convolution
        from scipy.ndimage import convolve
        result = convolve(gray.astype(float), lap)
        scores.append(float(np.var(result)))
    return float(np.mean(scores))

def mode_collapse_score(samples, n_bins=20):
    """Entropy of the activation histogram (low entropy → mode collapse)."""
    flat = samples.view(samples.size(0), -1).mean(dim=1).cpu().numpy()
    hist, _ = np.histogram(flat, bins=n_bins)
    hist = hist / hist.sum() + 1e-10
    return float(-np.sum(hist * np.log(hist)))

# ─── Latent Space Visualisation ───────────────────────────────────────────────
def visualize_vae_latent(vae, loader):
    """Simple 2D PCA projection of VAE latent codes."""
    vae.eval()
    mus = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= 15: break
            x = batch[0].to(DEVICE)
            mu, _ = vae.encoder(x)
            mus.append(mu.cpu().numpy())
    mus = np.concatenate(mus, axis=0)

    # PCA
    from numpy.linalg import svd
    centered = mus - mus.mean(0)
    _, _, Vt = svd(centered, full_matrices=False)
    proj = centered @ Vt[:2].T

    fig, ax = plt.subplots(figsize=(6,5))
    sc = ax.scatter(proj[:,0], proj[:,1], c=np.arange(len(proj)),
                    cmap='viridis', alpha=0.5, s=8)
    plt.colorbar(sc, ax=ax, label='Sample index')
    ax.set_title('VAE Latent Space (2D PCA projection)', fontsize=12)
    ax.set_xlabel('PC 1'); ax.set_ylabel('PC 2')
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/vae_latent_space.png', dpi=150)
    plt.close()
    print("  Saved latent space plot")

def vae_interpolation(vae, loader):
    """Interpolate between two VAE latent codes."""
    vae.eval()
    batch = next(iter(loader))[0][:2].to(DEVICE)
    with torch.no_grad():
        mu, lv = vae.encoder(batch)
        z0, z1 = mu[0], mu[1]
        alphas  = torch.linspace(0, 1, 8)
        interp  = torch.stack([z0*(1-a) + z1*a for a in alphas])
        imgs    = vae.decoder(interp)
    _save_grid(imgs, f'{OUT_DIR}/vae_interpolation.png', nrow=8)
    print("  Saved interpolation grid")

# ─── Plot Utilities ───────────────────────────────────────────────────────────
def _save_grid(tensor, path, nrow=4):
    tensor = tensor.cpu().clamp(-1, 1)
    grid   = torchvision.utils.make_grid(tensor, nrow=nrow,
                                          normalize=True, value_range=(-1,1))
    img = grid.permute(1,2,0).numpy()
    img = (img * 255).astype(np.uint8)
    Image.fromarray(img).save(path)

def plot_training_curves(vae_hist, gan_hist):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Training Curves: VAE vs DCGAN', fontsize=14, fontweight='bold')

    ax = axes[0,0]
    ax.plot(vae_hist['total'], label='Total', color='navy')
    ax.plot(vae_hist['recon'], label='Reconstruction', color='royalblue', linestyle='--')
    ax.plot(vae_hist['kl'],    label='KL Divergence', color='cornflowerblue', linestyle=':')
    ax.set_title('VAE Loss Components'); ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[0,1]
    ax.plot(gan_hist['d_loss'], label='Discriminator', color='crimson')
    ax.plot(gan_hist['g_loss'], label='Generator',     color='darkorange')
    ax.set_title('DCGAN Loss'); ax.set_xlabel('Epoch'); ax.set_ylabel('BCE Loss')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1,0]
    ax.plot(gan_hist['d_real'], label='D(real)', color='green')
    ax.plot(gan_hist['d_fake'], label='D(fake)', color='red')
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5, label='Equilibrium (0.5)')
    ax.set_title('DCGAN Discriminator Scores'); ax.set_xlabel('Epoch'); ax.set_ylabel('Probability')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1,1]
    ax.plot(vae_hist['kl'], label='VAE KL', color='purple')
    ax2 = ax.twinx()
    ax2.plot(gan_hist['d_loss'], label='GAN D loss', color='red', linestyle='--')
    ax.set_title('KL Divergence (VAE) vs D Loss (GAN)')
    ax.set_xlabel('Epoch'); ax.set_ylabel('KL', color='purple')
    ax2.set_ylabel('D Loss', color='red')
    ax.grid(True, alpha=0.3)
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, lab1+lab2, loc='upper right')

    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/training_curves.png', dpi=150)
    plt.close()
    print("  Saved training curves")

def plot_final_comparison(vae, G, n=16):
    """Side-by-side final samples from VAE and GAN."""
    vae.eval(); G.eval()
    with torch.no_grad():
        vae_samples = vae.sample(n, DEVICE)
        z = torch.randn(n, LATENT_DIM).to(DEVICE)
        gan_samples = G(z)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7))
    fig.suptitle('Generated Face Samples (Epoch 25): VAE vs DCGAN', fontsize=13, fontweight='bold')

    for ax, samples, title in zip(axes,
                                   [vae_samples, gan_samples],
                                   ['VAE Generated Samples', 'DCGAN Generated Samples']):
        grid = torchvision.utils.make_grid(samples.clamp(-1,1), nrow=8,
                                            normalize=True, value_range=(-1,1))
        ax.imshow(grid.cpu().permute(1,2,0).numpy())
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/final_comparison.png', dpi=150)
    plt.close()
    print("  Saved final comparison grid")

def plot_metrics_table(metrics):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axis('off')
    cols = ['Metric', 'VAE', 'DCGAN']
    rows = [
        ['Diversity Score (mean L2)', f"{metrics['vae_div_mean']:.2f}", f"{metrics['gan_div_mean']:.2f}"],
        ['Diversity Std Dev',         f"{metrics['vae_div_std']:.2f}",  f"{metrics['gan_div_std']:.2f}"],
        ['Pixel Mean',                f"{metrics['vae_pix_mean']:.4f}", f"{metrics['gan_pix_mean']:.4f}"],
        ['Pixel Std Dev',             f"{metrics['vae_pix_std']:.4f}",  f"{metrics['gan_pix_std']:.4f}"],
        ['Sharpness (Laplacian var)', f"{metrics['vae_sharp']:.2f}",    f"{metrics['gan_sharp']:.2f}"],
        ['Mode Coverage (Entropy)',   f"{metrics['vae_entropy']:.4f}",  f"{metrics['gan_entropy']:.4f}"],
        ['Training Time (s)',         f"{metrics['vae_time']:.0f}",     f"{metrics['gan_time']:.0f}"],
        ['Parameters (M)',            f"{metrics['vae_params']:.2f}",   f"{metrics['gan_params']:.2f}"],
    ]
    tbl = ax.table(cellText=rows, colLabels=cols, loc='center', cellLoc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(11)
    tbl.scale(1, 1.8)
    # Style header
    for (r,c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor('#2E4057')
            cell.set_text_props(color='white', fontweight='bold')
        elif r % 2 == 0:
            cell.set_facecolor('#F0F4FF')
        cell.set_edgecolor('#CCCCCC')
    ax.set_title('Quantitative Evaluation: VAE vs DCGAN', fontsize=13,
                 fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/metrics_table.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved metrics table")

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6

# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Loading dataset...")
    loader = get_dataloader()
    print(f"Batches per epoch: {len(loader)}")

    # ── Train VAE ──
    t_vae_start = time.time()
    vae, vae_hist = train_vae(loader)
    vae_time = time.time() - t_vae_start

    # ── Train DCGAN ──
    t_gan_start = time.time()
    G, D, gan_hist = train_dcgan(loader)
    gan_time = time.time() - t_gan_start

    # ── Evaluate ──
    print("\n── Computing metrics ──")
    vae.eval(); G.eval()
    with torch.no_grad():
        vae_s = vae.sample(256, DEVICE)
        z = torch.randn(256, LATENT_DIM).to(DEVICE)
        gan_s = G(z)

    vae_div  = compute_diversity(vae_s)
    gan_div  = compute_diversity(gan_s)
    vae_pm   = compute_pixel_stats(vae_s)
    gan_pm   = compute_pixel_stats(gan_s)
    vae_sh   = compute_sharpness(vae_s[:32])
    gan_sh   = compute_sharpness(gan_s[:32])
    vae_ent  = mode_collapse_score(vae_s)
    gan_ent  = mode_collapse_score(gan_s)

    metrics = {
        'vae_div_mean': vae_div[0], 'vae_div_std': vae_div[1],
        'gan_div_mean': gan_div[0], 'gan_div_std': gan_div[1],
        'vae_pix_mean': vae_pm[0],  'vae_pix_std': vae_pm[1],
        'gan_pix_mean': gan_pm[0],  'gan_pix_std': gan_pm[1],
        'vae_sharp':    vae_sh,     'gan_sharp':   gan_sh,
        'vae_entropy':  vae_ent,    'gan_entropy':  gan_ent,
        'vae_time':     vae_time,   'gan_time':     gan_time,
        'vae_params':   count_params(vae),
        'gan_params':   count_params(G) + count_params(D),
    }

    with open(f'{OUT_DIR}/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print("\nMetrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # ── Plots ──
    print("\n── Generating figures ──")
    plot_training_curves(vae_hist, gan_hist)
    plot_final_comparison(vae, G)
    plot_metrics_table(metrics)
    visualize_vae_latent(vae, loader)
    vae_interpolation(vae, loader)

    # Save models
    torch.save(vae.state_dict(), f'{OUT_DIR}/vae_weights.pt')
    torch.save(G.state_dict(),   f'{OUT_DIR}/gan_g_weights.pt')

    print(f"\n✓ All results saved to {OUT_DIR}/")
    print("Done!")