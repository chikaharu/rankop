import numpy as np, time
rng=np.random.default_rng(1)
print("P1: A=B C (k Links), Gram=C^T(B^T B)C, R=chol(Gram)^T, Q=A R^-1 implicit")
for m,n,k in [(20000,12,16),(200000,12,16),(200000,32,40)]:
    B=rng.normal(size=(m,k)); C=rng.normal(size=(k,n))
    t0=time.time(); G=C.T@(B.T@B)@C; R=np.linalg.cholesky(G).T; t1=time.time()
    A=B@C; Q=A@np.linalg.inv(R)
    print(f"m={m} n={n} k={k} {1000*(t1-t0):.1f}ms rel={np.linalg.norm(A-Q@R)/np.linalg.norm(A):.1e} orth={np.linalg.norm(Q.T@Q-np.eye(n)):.1e} condA={np.linalg.cond(A):.1e}")
print("P2: k<n rank-deficient -> Gram singular, truncated eig QR")
m,n,k=50000,12,6
B=rng.normal(size=(m,k)); C=rng.normal(size=(k,n)); A=B@C
G=C.T@(B.T@B)@C; w,V=np.linalg.eigh(G)
print("eig Gram:", np.array2string(w,precision=1))
r=(w>1e-8*w.max()).sum(); print("effective rank",r,"of",n)
print("P3: conditioning boundary, cond(A) large -> Gram squares it")
for s in [1e2,1e4,1e6,1e8]:
    m,n=20000,4
    U,_=np.linalg.qr(rng.normal(size=(m,n))); V,_=np.linalg.qr(rng.normal(size=(n,n)))
    A=U@np.diag([s,1,1,1])@V.T
    G=A.T@A
    try:
        R=np.linalg.cholesky(G).T; Q=A@np.linalg.inv(R)
        print(f"cond={s:.0e} orth={np.linalg.norm(Q.T@Q-np.eye(n)):.1e}")
    except Exception as e: print(f"cond={s:.0e} chol fail")
