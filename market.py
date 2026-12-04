"""Common market and finite MDP for all tasks."""
from itertools import product
from pathlib import Path
import numpy as np
L,X0,H=50,100,150
GRID=np.arange(L,H); M=len(GRID); LOW,HIGH=M,M+1; START=X0-L
ALPHA,GAMMA=.01,.95
ETA,TIE_TOL,AGREE_TOL=1e-8,1e-10,1e-6
D=10; P_UP=np.linspace(.46,.685,D); UP,DOWN=.12,-.10
# Each row gives dollar amounts, not weights, in stocks 1 through 10.
PORTFOLIOS=np.array([[4]*10,[0]*5+[10]*5,[0]*5+[14]*5,[0]*7+[30]*3])
NAMES=np.array(['A','B','C','D']); NA=len(NAMES); BUDGETS=PORTFOLIOS.sum(axis=1)
FEASIBLE=GRID[:,None]>=BUDGETS[None,:]
ACTIONS=[np.flatnonzero(row) for row in FEASIBLE]
INITIAL=np.array([a[0] for a in ACTIONS])
PI_INITIAL=np.array([a[-1] for a in ACTIONS])
PAIRS=np.argwhere(FEASIBLE)
OUT=Path(__file__).resolve().parent/'outputs'; OUT.mkdir(exist_ok=True)
# Enumerate all 1024 return vectors and their independent joint probabilities.
BITS=np.array(list(product([0,1],repeat=D)))
PROBS=np.prod(np.where(BITS,P_UP,1-P_UP),axis=1); PROBS/=PROBS.sum()
CDF=np.cumsum(PROBS); CDF[-1]=1.
# Integer cents make projection and exit comparisons exact for this market.
PNL_CENTS=PORTFOLIOS@np.where(BITS,12,-10).T
Y_CENTS=GRID[:,None,None]*100+PNL_CENTS[None,:,:]
REWARD=-np.expm1(-ALPHA*Y_CENTS/100)
NEXT=np.where(Y_CENTS<100*L,LOW,np.where(Y_CENTS>=100*H,HIGH,Y_CENTS//100-L)).astype(int)
R=REWARD@PROBS
P=np.zeros((M,NA,M+2))
for s in range(M):
    for a in ACTIONS[s]:
        P[s,a]=np.bincount(NEXT[s,a],weights=PROBS,minlength=M+2)
P_CONT=P[:,:,:M]

def action_values(v):
    return np.where(FEASIBLE,R+GAMMA*(P_CONT@v),-np.inf)

def policy_matrix(greedy,epsilon=0.):
    pi=epsilon*FEASIBLE/FEASIBLE.sum(axis=1,keepdims=True)
    pi[np.arange(M),greedy]+=1-epsilon
    return pi

def evaluate(greedy,epsilon=0.):
    """Solve the Bellman linear system under the known law."""
    pi=policy_matrix(greedy,epsilon)
    p=np.einsum('sa,sat->st',pi,P_CONT); r=(pi*R).sum(axis=1)
    v=np.linalg.solve(np.eye(M)-GAMMA*p,r)
    assert np.max(np.abs(v-r-GAMMA*p@v))<1e-9
    return v

def episode(greedy,epsilon,rng,exploring_start=False):
    """Sample weekly returns and run to exit, without truncation."""
    if exploring_start:
        s,forced=map(int,PAIRS[rng.integers(len(PAIRS))])
    else: s,forced=START,None
    trajectory=[]
    while s<M:
        if forced is not None: a,forced=forced,None
        elif epsilon>0 and rng.random()<epsilon:
            choices=ACTIONS[s]; a=int(choices[rng.integers(len(choices))])
        else: a=int(greedy[s])
        # Draw one full joint return vector; equivalent to 10 Bernoulli draws.
        o=int(CDF.searchsorted(rng.random(),side='right'))
        trajectory.append((s,a,float(REWARD[s,a,o])))
        s=int(NEXT[s,a,o])
    return trajectory,s

def validate():
    assert D>=10 and len(np.unique(P_UP))==D and np.all((P_UP>0)&(P_UP<1))
    assert -1<DOWN<0<UP and L<X0<H and X0 in GRID
    assert np.all(PORTFOLIOS>=0) and np.all(BUDGETS>0) and BUDGETS.min()<=L
    assert FEASIBLE.any(axis=1).all() and np.isclose(PROBS.sum(),1)
    assert np.allclose(P.sum(axis=2)[FEASIBLE],1)
    mu=P_UP*UP+(1-P_UP)*DOWN; var=P_UP*(1-P_UP)*(UP-DOWN)**2
    means=PORTFOLIOS@mu; variances=PORTFOLIOS.astype(float)**2@var
    assert FEASIBLE[START,0] and FEASIBLE[START,3]
    assert means[3]>means[0] and variances[3]>variances[0]
    s,weeks=START,0
    while s<M:
        assert FEASIBLE[s,0]
        s=int(NEXT[s,0,-1]); weeks+=1; assert weeks<=M
    assert s==HIGH
    for s,a in PAIRS:
        nxt=NEXT[s,a,0]; assert nxt==LOW or nxt<s
    print('Market checks passed. Outcomes:',len(PROBS),'Feasible pairs:',len(PAIRS))
    print('Up probabilities:',np.round(P_UP,3))
    for j in range(NA):
        print(f'{NAMES[j]}: allocation={PORTFOLIOS[j].tolist()}, budget={BUDGETS[j]}, mean={means[j]:.5f}, variance={variances[j]:.5f}')
    print(f'High reachable using A in {weeks} all-up weeks; probability={PROBS[-1]**weeks:.3e}')

if __name__=='__main__': validate()
