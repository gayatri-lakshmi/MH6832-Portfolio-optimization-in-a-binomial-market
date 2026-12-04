"""Task 2: exact policy iteration."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from market import M,START,GRID,L,X0,PI_INITIAL,NAMES,OUT,TIE_TOL,AGREE_TOL,action_values,evaluate
from task1_value_iteration import value_iteration

def policy_iteration():
    greedy=PI_INITIAL.copy(); policies=[]; history=[]
    while True:
        v=evaluate(greedy); policies.append(greedy.copy()); history.append(v[START])
        q=action_values(v); best=q.argmax(axis=1)
        tied=q.max(axis=1)-q[np.arange(M),greedy]<=TIE_TOL
        improved=np.where(tied,greedy,best)
        if np.array_equal(improved,greedy): return v,greedy,np.array(history),policies
        greedy=improved

def main():
    v,g,h,policies=policy_iteration(); v1,g1,_,_=value_iteration()
    err=np.max(np.abs(v-v1)); assert err<=AGREE_TOL
    q=action_values(v); mismatch=np.flatnonzero(g!=g1)
    tie_gaps=[float(q[s].max()-q[s,g1[s]]) for s in mismatch]
    assert all(gap<=AGREE_TOL for gap in tie_gaps)
    fig,ax=plt.subplots(figsize=(5.6,2.25),layout='constrained')
    ax.plot(np.arange(len(h)),h,'o-'); ax.set(xlabel='Policy round j',ylabel=r'$v_{\pi_j}(x_0)$',xticks=np.arange(len(h))); ax.grid(alpha=.25)
    fig.savefig(OUT/'policy_iteration.pdf'); fig.savefig(OUT/'policy_iteration.png',dpi=180); plt.close(fig)
    first=policies[min(1,len(policies)-1)]
    rows=[(x,NAMES[policies[0][x-L]],NAMES[first[x-L]],NAMES[g[x-L]]) for x in (60,80,100,130)]
    with (OUT/'table1.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['Wealth','Initial','After first improvement','Final']); w.writerows(rows)
    np.savez(OUT/'task2_results.npz',value=v,greedy=g,history=h,policies=policies)
    print(f'Task 2: evaluated rounds={len(h)}; benchmark v({X0})={v[START]:.10f}; greedy={NAMES[g[START]]}')
    print(f'Max VI–PI difference={err:.3e}; agreement tolerance={AGREE_TOL:g}; tie tolerance={TIE_TOL:g}')
    print('Differing actions at wealth:',GRID[mismatch].tolist(),'VI action disadvantages:',tie_gaps)
    print('Table 1:',rows)

if __name__=='__main__': main()
