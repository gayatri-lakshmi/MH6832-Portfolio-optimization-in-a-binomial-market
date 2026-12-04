"""Task 3: first-visit MC exploring starts and epsilon-greedy."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from market import M,NA,START,INITIAL,ACTIONS,NAMES,OUT,LOW,HIGH,GAMMA,FEASIBLE,episode,evaluate
from task2_policy_iteration import policy_iteration
CHECKPOINTS=(100,500,1000,3000,10000,20000)
RUNS=[('ES',0.,42),('epsilon=0.05',.05,43),('epsilon=0.20',.20,44)]
PILOT_N,PILOT_SEED=200,100
TEST_N,TEST_SEEDS=3000,(2027,2028)

def pilot():
    for i,(label,eps,_) in enumerate(RUNS):
        rng=np.random.default_rng(PILOT_SEED+i)
        lengths=[len(episode(INITIAL,eps,rng,label=='ES')[0]) for _ in range(PILOT_N)]
        print(f'Pilot {label}: mean={np.mean(lengths):.2f}, median={np.median(lengths):.1f}, max={max(lengths)} weeks (n={PILOT_N})',flush=True)

def train(label,epsilon,seed,benchmark,checkpoints=CHECKPOINTS):
    rng=np.random.default_rng(seed); q=np.zeros((M,NA)); counts=np.zeros((M,NA),dtype=np.int64)
    greedy=INITIAL.copy(); records=[]; weeks=0
    for n in range(1,checkpoints[-1]+1):
        trajectory,_=episode(greedy,epsilon,rng,label=='ES'); weeks+=len(trajectory)
        # Backward return recursion: overwriting each pair leaves its FIRST visit.
        first_returns={}; G=0.
        for s,a,r in reversed(trajectory):
            G=r+GAMMA*G; first_returns[(s,a)]=G
        visited=set()
        for (s,a),G in first_returns.items():
            counts[s,a]+=1; q[s,a]+=(G-q[s,a])/counts[s,a]; visited.add(s)
        # Improve only visited states after all sample means are updated.
        for s in visited:
            choices=ACTIONS[s]; greedy[s]=choices[np.argmax(q[s,choices])]
        if n in checkpoints:
            # Known-law evaluation only for reporting, never used to update Q.
            value=float(evaluate(greedy,epsilon)[START]); gap=float(benchmark-value)
            assert gap>=-1e-8
            records.append((label,n,value,gap,str(NAMES[greedy[START]])))
            print(f'{label}: n={n:6d}, v={value:.8f}, gap={gap:.8f}, greedy={NAMES[greedy[START]]}',flush=True)
    print(f'{label}: training mean weeks={weeks/checkpoints[-1]:.2f}; visited pairs={np.sum((counts>0)&FEASIBLE)}/{FEASIBLE.sum()}',flush=True)
    return greedy,records

def test_policy(greedy,epsilon,seed):
    rng=np.random.default_rng(seed); lower=upper=total=0
    for _ in range(TEST_N):
        trajectory,terminal=episode(greedy,epsilon,rng)
        lower+=terminal==LOW; upper+=terminal==HIGH; total+=len(trajectory)
    assert lower+upper==TEST_N
    return lower/TEST_N,upper/TEST_N,total/TEST_N

def main():
    pilot(); benchmark=float(policy_iteration()[0][START]); all_records=[]; final=[]
    for label,eps,seed in RUNS:
        g,records=train(label,eps,seed,benchmark); final.append(g); all_records.extend(records)
    with (OUT/'mc_checkpoints.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['Policy','Episodes','Value','Gap','Greedy at x0']); w.writerows(all_records)
    fig,ax=plt.subplots(figsize=(5.6,2.45),layout='constrained')
    for label,_,_ in RUNS:
        rows=[r for r in all_records if r[0]==label]; ax.plot([r[1] for r in rows],[r[3] for r in rows],'o-',ms=3.5,label=label)
    ax.set(xscale='log',xlabel='Training episodes n (log scale)',ylabel=r'$v^*(x_0)-v_{\pi_n}(x_0)$'); ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.savefig(OUT/'exploration_sensitivity.pdf'); fig.savefig(OUT/'exploration_sensitivity.png',dpi=180); plt.close(fig)
    rows=[]
    for idx,seed in zip((0,2),TEST_SEEDS):
        label,eps,_=RUNS[idx]; rows.append((label,*test_policy(final[idx],eps,seed)))
    with (OUT/'table2.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['Policy','Lower exit fraction','Upper exit fraction','Mean weeks']); w.writerows(rows)
    np.savez(OUT/'task3_results.npz',greedy_es=final[0],greedy_eps005=final[1],greedy_eps020=final[2])
    print(f'Table 2: fresh episodes per policy={TEST_N}, seeds={TEST_SEEDS}:',rows)

if __name__=='__main__': main()
