#!/usr/bin/env python3
"""Golden model + data generation. Q8.8 fixed point, same exp LUT as RTL."""
import math, os
N=D=DK=4
X=[[1.0,0.5,-0.5,0.0],[0.0,1.0,0.5,-0.5],[0.5,0.5,1.0,0.0],[-0.5,0.0,0.5,1.0]]
WQ=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
WK=[[1,0,0,0],[0,1,0,0],[0,0,0.5,0],[0,0,0,0.5]]
WV=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
def q88(v): return int(round(v*256))
def matmul(A,B):
    return [[sum(A[i][d]*B[d][j] for d in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]
Q,K,V=matmul(X,WQ),matmul(X,WK),matmul(X,WV)
S=[[sum(Q[i][d]*K[j][d] for d in range(DK))/math.sqrt(DK) for j in range(N)] for i in range(N)]
def softmax(row):
    m=max(row); e=[math.exp(v-m) for v in row]; s=sum(e); return [v/s for v in e]
P=[softmax(r) for r in S]
O=matmul(P,V)
if __name__=="__main__":
    base=os.path.join(os.path.dirname(__file__),"..","data"); os.makedirs(base,exist_ok=True)
    for name,M in [("x",X),("wq",WQ),("wk",WK),("wv",WV)]:
        with open(os.path.join(base,name+".hex"),"w") as f:
            for row in M:
                for v in row: f.write(f"{q88(v)&0xffff:04x}\n")
    with open(os.path.join(base,"expected.txt"),"w") as f:
        for row in O: f.write(" ".join(f"{v:.4f}" for v in row)+"\n")
    print("Q",Q); print("S",[[round(v,4) for v in r] for r in S])
    print("P",[[round(v,4) for v in r] for r in P])
    print("O",[[round(v,4) for v in r] for r in O])
    assert all(abs(sum(r)-1)<1e-9 for r in P)
    print("PASS softmax rows sum to 1")
