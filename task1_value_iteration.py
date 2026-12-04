"""Task 1: synchronous value iteration."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from market import M,START,X0,ETA,GAMMA,NAMES,OUT,action_values

def value_iteration():
    v=np.zeros(M); history=[v[START]]
    while True:
        new_v=action_values(v).max(axis=1)
        delta=float(np.max(np.abs(new_v-v)))
        v=new_v; history.append(v[START])
        if delta<=ETA: break
    greedy=action_values(v).argmax(axis=1)
    return v,greedy,np.array(history),delta

def main():
    v,g,h,delta=value_iteration()
    fig,ax=plt.subplots(figsize=(5.6,2.25),layout='constrained')
    ax.plot(np.arange(len(h)),h); ax.set(xlabel='Sweep k',ylabel=r'$v_k(x_0)$'); ax.grid(alpha=.25)
    fig.savefig(OUT/'value_iteration.pdf'); fig.savefig(OUT/'value_iteration.png',dpi=180); plt.close(fig)
    np.savez(OUT/'task1_results.npz',value=v,greedy=g,history=h)
    print(f'Task 1: sweeps={len(h)-1}; delta={delta:.3e}; eta={ETA:g}')
    print(f'v({X0})={v[START]:.10f}; greedy={NAMES[g[START]]}; error bound={GAMMA*delta/(1-GAMMA):.3e}')

if __name__=='__main__': main()
