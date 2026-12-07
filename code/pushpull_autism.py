# -*- coding: utf-8 -*-
"""
Push-pull (stimulus vs response history) serial-dependence model — autism application.

Two-stage circuit:
  Sensory layer S : feedforward encoding + synaptic depression (STD)
                    -> repulsion from the prior STIMULUS (sensory adaptation)
  Decision layer M: recurrent attractor + slow RESPONSE trace T at prior response
                    -> attraction toward the prior RESPONSE

Autism mapping (two clean, dissociable lesions):
  * Feigin et al. 2021: enhanced influence of prior CHOICES, unchanged prior stimuli
        -> enhanced decision-layer response trace  (w_T up)
  * Tsujita et al. 2025: weak perceptual-stage serial dependence, intact response stage
        -> weakened sensory repulsion            (alpha_D down)

The two lesions act on opposite components with opposite net effects:
  Feigin (w_T up) -> enhanced net attraction; Tsujita (alpha_D down) -> reduced net attraction.
"""
import os
import numpy as np
from numpy import pi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

N = 128
theta = np.linspace(-pi, pi, N, endpoint=False)
dtheta = 2 * pi / N
dt = 2.0
ei = np.exp(1j * theta)

OUT = os.path.join(os.path.dirname(__file__), '..')
FIG = os.path.join(OUT, 'figures')
RES = os.path.join(OUT, 'results')
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)


def kernel(sigma, amp):
    d = np.minimum(np.arange(N), N - np.arange(N)) * dtheta
    return amp * np.exp(-d ** 2 / (2 * sigma ** 2))


def stim_field(loc, amp, sigma):
    d = np.abs((theta - loc + pi) % (2 * pi) - pi)
    return amp * np.exp(-d ** 2 / (2 * sigma ** 2))


# ---- fixed parameters (from the original push-pull model) ----
tau_s = 10.0
tau_m = 10.0
tau_D = 800.0      # depression recovery (repulsion)
tau_T = 2500.0     # response-trace decay (attraction)
w_sm = 1.0
sigma_stim = 0.25
sigma_trace = 0.25
stim_amp = 2.0
noise_amp = 0.0015
k_norm = 0.5

J_mm = kernel(0.30, 1.2) - kernel(0.70, 1.5)   # sub-threshold Mexican hat
F_mm = np.fft.fft(J_mm)

T1, T2 = 200.0, 600.0


def run(theta_stim1, theta_resp1, theta_stim2, ISI=600.0, w_T=0.45,
        alpha_D=0.0009, tau_T=2500.0, tau_D=800.0, seed=0, K=60):
    """Return decoded angles (one per noise realization) during S2."""
    rng = np.random.default_rng(seed)
    total = int((T1 + ISI + T2) / dt)
    U_s = np.zeros((K, N))
    q = np.ones((K, N))
    U_m = np.zeros((K, N))
    T = np.repeat(stim_field(theta_resp1, 1.0, sigma_trace)[None, :], K, axis=0)
    dec_accum = np.zeros(K, dtype=complex)

    for step in range(total):
        t = step * dt
        if t < T1:
            I = stim_field(theta_stim1, stim_amp, sigma_stim)
        elif t >= T1 + ISI:
            I = stim_field(theta_stim2, stim_amp, sigma_stim)
        else:
            I = np.zeros(N)
        I = I[None, :]

        pre = np.maximum(U_s, 0)
        r_s = pre * q
        U_s += (-U_s + I + noise_amp * rng.standard_normal((K, N))) / tau_s * dt
        q += ((1.0 - q) / tau_D - alpha_D * pre * q) * dt

        um = np.maximum(U_m, 0)
        r_m = um ** 2 / (1.0 + k_norm * np.sum(um ** 2, axis=1, keepdims=True) * dtheta)
        rec = np.fft.ifft(F_mm[None, :] * np.fft.fft(r_m, axis=1), axis=1).real
        U_m += (-U_m + rec + w_sm * r_s + w_T * T
                + noise_amp * rng.standard_normal((K, N))) / tau_m * dt
        T += (-T) / tau_T * dt

        if t >= T1 + ISI:
            dec_accum += np.sum(r_m * ei[None, :], axis=1)

    return np.angle(dec_accum)


def bias(theta_stim1, theta_resp1, theta_stim2, ISI=600.0, seed=0, K=60, **kw):
    d = run(theta_stim1, theta_resp1, theta_stim2, ISI=ISI, seed=seed, K=K, **kw)
    m = float(np.angle(np.mean(np.exp(1j * d))))
    return (m - theta_stim2 + pi) % (2 * pi) - pi


def curve(kind, D, K=60, **kw):
    """kind: 'stim' (response fixed), 'resp' (stimulus fixed), 'corr' (S=R)."""
    out = []
    for d in D:
        if kind == 'stim':
            b = bias(d, 0.0, 0.0, K=K, **kw)
        elif kind == 'resp':
            b = bias(0.0, d, 0.0, K=K, **kw)
        else:
            b = bias(d, d, 0.0, K=K, **kw)
        out.append(b)
    return out


def report():
    D = np.linspace(-1.2, 1.2, 25)
    print('=' * 80)
    print('Push-pull autism lesions (bias in rad)')
    print('=' * 80)
    cases = {
        'intact': {},
        'Feigin (w_T 0.45->0.90)': dict(w_T=0.90),
        'Tsujita (alpha_D -> 0)': dict(alpha_D=0.0),
    }
    rows = []
    for name, kw in cases.items():
        resp = curve('resp', D, **kw)   # attraction (response history)
        stim = curve('stim', D, **kw)   # repulsion (stimulus history)
        # attraction amplitude at delta=+0.3, repulsion at delta=+0.3 (stim is repulsive)
        a_att = resp[13]   # D[13] = ~0.0? let's index properly
        print(name)
    # better: report at specific deltas
    print('\nAttraction (response history, delta=+0.3) and Repulsion (stimulus history, delta=+0.3):')
    for name, kw in cases.items():
        att = bias(0.0, 0.3, 0.0, K=60, **kw)
        rep = bias(0.3, 0.0, 0.0, K=60, **kw)
        print(f'  {name:34s}  att@0.3={att:+.4f}  rep@0.3={rep:+.4f}')
        rows.append((name, att, rep))
    return rows


if __name__ == '__main__':
    rows = report()

    D = np.linspace(-1.2, 1.2, 25)
    # baseline curves
    resp0 = curve('resp', D)
    stim0 = curve('stim', D)
    corr0 = curve('corr', D)
    # autism lesions
    resp_feigin = curve('resp', D, w_T=0.90)
    stim_tsujita = curve('stim', D, alpha_D=0.0)
    corr_feigin = curve('corr', D, w_T=0.90)
    corr_tsujita = curve('corr', D, alpha_D=0.0)

    # ---- Fig1: baseline dissociation ----
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(D, resp0, 's-', ms=4, color='#2471a3', label='response history only (attraction)')
    ax.plot(D, stim0, 'o-', ms=4, color='#c0392b', label='stimulus history only (repulsion)')
    ax.plot(D, corr0, '^-', ms=4, color='#7d3c98', label='correlated S=R (net)')
    ax.axhline(0, color='k', lw=0.6); ax.axvline(0, color='k', lw=0.6)
    ax.set_xlabel('history − current stimulus (rad)'); ax.set_ylabel('bias (rad)')
    ax.set_title('Push–pull serial dependence (intact)'); ax.legend(fontsize=8)
    fig.tight_layout(pad=0.6)
    fig.savefig(os.path.join(FIG, 'Fig2_dissociation.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)

    # ---- Fig2: autism lesions (attraction & net) ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    ax = axes[0]
    ax.plot(D, resp0, 's-', color='#2471a3', lw=2, label='intact (attraction)')
    ax.plot(D, resp_feigin, 's--', color='#1f618d', lw=2, label='Feigin: response trace ↑ (w_T 0.90)')
    ax.axhline(0, color='k', lw=0.6); ax.axvline(0, color='k', lw=0.6)
    ax.set_xlabel('response history − current (rad)'); ax.set_ylabel('bias (rad)')
    ax.set_title('Enhanced response-history attraction'); ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(D, stim0, 'o-', color='#c0392b', lw=2, label='intact (repulsion)')
    ax.plot(D, stim_tsujita, 'o--', color='#922b21', lw=2, label='Tsujita: repulsion ↓ (α_D=0)')
    ax.axhline(0, color='k', lw=0.6); ax.axvline(0, color='k', lw=0.6)
    ax.set_xlabel('stimulus history − current (rad)'); ax.set_ylabel('bias (rad)')
    ax.set_title('Weakened stimulus-history repulsion'); ax.legend(fontsize=8)
    fig.suptitle('Two autism lesions act on opposite components with opposite net effects', fontsize=11, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(FIG, 'Fig3_autism_lesions.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)

    # ---- Fig3: net serial dependence (correlated S=R) for intact vs autism ----
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(D, corr0, '^-', color='#7d3c98', lw=2, label='intact')
    ax.plot(D, corr_feigin, '^--', color='#1f618d', lw=2, label='Feigin: response trace ↑')
    ax.plot(D, corr_tsujita, '^--', color='#922b21', lw=2, label='Tsujita: repulsion ↓')
    ax.axhline(0, color='k', lw=0.6); ax.axvline(0, color='k', lw=0.6)
    ax.set_xlabel('Δ (rad)'); ax.set_ylabel('bias (rad)')
    ax.set_title('Net serial dependence: Feigin enhances net attraction, Tsujita reduces it')
    ax.legend(fontsize=8)
    fig.tight_layout(pad=0.6)
    fig.savefig(os.path.join(FIG, 'Fig4_net_bias.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)

    # ---- Fig4: component-wise bar chart ----
    labels = ['attraction\n(response history)', 'repulsion\n(stimulus history)']
    x = np.arange(2); w = 0.25
    vals = {
        'intact': [bias(0.0, 0.3, 0.0, K=60), bias(0.3, 0.0, 0.0, K=60)],
        'Feigin (w_T↑)': [bias(0.0, 0.3, 0.0, K=60, w_T=0.90), bias(0.3, 0.0, 0.0, K=60, w_T=0.90)],
        'Tsujita (α_D↓)': [bias(0.0, 0.3, 0.0, K=60, alpha_D=0.0), bias(0.3, 0.0, 0.0, K=60, alpha_D=0.0)],
    }
    colors = {'intact': '#7d3c98', 'Feigin (w_T↑)': '#2471a3', 'Tsujita (α_D↓)': '#c0392b'}
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for i, (name, v) in enumerate(vals.items()):
        ax.bar(x + (i - 1) * w, v, w, color=colors[name], label=name)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('bias (rad)')
    ax.set_title('Partial dissociation: w_T↑ enhances attraction; α_D↓ removes repulsion')
    ax.legend(fontsize=8)
    fig.tight_layout(pad=0.6)
    fig.savefig(os.path.join(FIG, 'Fig5_double_dissociation.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)

    # ---- Fig6: delay dependence (ISI sweep) ----
    ISIs = [0, 200, 500, 1000, 2000, 4000]
    att_isi = [bias(0.0, 0.3, 0.0, ISI=isi, K=60) for isi in ISIs]
    rep_isi = [abs(bias(0.3, 0.0, 0.0, ISI=isi, K=60)) for isi in ISIs]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot(np.array(ISIs) / 1000.0, att_isi, 's-', color='#2471a3', label='attraction (response history, τ_T=2.5 s)')
    ax.plot(np.array(ISIs) / 1000.0, rep_isi, 'o-', color='#c0392b', label='repulsion magnitude (stimulus history, τ_D=0.8 s)')
    ax.set_xlabel('inter-stimulus interval (s)'); ax.set_ylabel('bias magnitude (rad)')
    ax.set_title('Delay dependence: repulsion decays faster than attraction')
    ax.legend(fontsize=9)
    fig.tight_layout(pad=0.6)
    fig.savefig(os.path.join(FIG, 'Fig6_delay_dependence.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)

    # ---- Fig7: parameter sensitivity ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    # Panel A: w_T sensitivity
    wTs = np.linspace(0.0, 1.0, 7)
    att_w = [bias(0.0, 0.3, 0.0, K=60, w_T=w) for w in wTs]
    rep_w = [bias(0.3, 0.0, 0.0, K=60, w_T=w) for w in wTs]
    net_w = [bias(0.3, 0.3, 0.0, K=60, w_T=w) for w in wTs]
    ax = axes[0]
    ax.plot(wTs, att_w, 's-', color='#2471a3', label='attraction')
    ax.plot(wTs, rep_w, 'o-', color='#c0392b', label='repulsion')
    ax.plot(wTs, net_w, '^-', color='#7d3c98', label='net')
    ax.axhline(0, color='k', lw=0.6); ax.axvline(0.45, color='gray', ls='--', lw=1)
    ax.set_xlabel('w_T (response-trace weight)'); ax.set_ylabel('bias @ Δ=0.3 (rad)')
    ax.set_title('Sensitivity to w_T (baseline 0.45)'); ax.legend(fontsize=8)
    # Panel B: alpha_D sensitivity
    aDs = np.linspace(0.0, 0.002, 7)
    att_a = [bias(0.0, 0.3, 0.0, K=60, alpha_D=a) for a in aDs]
    rep_a = [bias(0.3, 0.0, 0.0, K=60, alpha_D=a) for a in aDs]
    net_a = [bias(0.3, 0.3, 0.0, K=60, alpha_D=a) for a in aDs]
    ax = axes[1]
    ax.plot(aDs * 1000, att_a, 's-', color='#2471a3', label='attraction')
    ax.plot(aDs * 1000, rep_a, 'o-', color='#c0392b', label='repulsion')
    ax.plot(aDs * 1000, net_a, '^-', color='#7d3c98', label='net')
    ax.axhline(0, color='k', lw=0.6); ax.axvline(0.9, color='gray', ls='--', lw=1)
    ax.set_xlabel('α_D (×10⁻³)'); ax.set_ylabel('bias @ Δ=0.3 (rad)')
    ax.set_title('Sensitivity to α_D (baseline 0.0009)'); ax.legend(fontsize=8)
    fig.suptitle('Parameter sensitivity: both lesions are graded and monotonic', fontsize=11, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(FIG, 'Fig7_sensitivity.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)

    print('\nAll figures saved to', FIG)
