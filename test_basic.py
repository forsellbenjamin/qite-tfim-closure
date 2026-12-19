import time, numpy as np
from tfim import *
# 1. ground-state energy vs thermodynamic limit (J=1): e0 = -(1/pi) int_0^pi sqrt(1+g^2-2 g cos k) dk
from scipy.integrate import quad
def e0_inf(g): return -quad(lambda k: np.sqrt(1+g*g-2*g*np.cos(k)), 0, np.pi)[0]/np.pi
for g in [2.0, 1.5]:
    t=time.time(); E,psi=ground_state(16,g); print(f"N=16 g={g}: E/N={E/16:.10f}  e0_inf={e0_inf(g):.10f}  diff={E/16-e0_inf(g):.2e}  ({time.time()-t:.1f}s)")
# 2. energy from H applied vs eigenvalue
E,psi=ground_state(12,1.5); print("check <H> == E:", abs(energy_expectation(psi,12,1.5)-E))
# 3. dense ED cross-check at N=6 against the matrix-free solver
N=6; g=1.5
H=np.zeros((64,64),dtype=complex)
for i in range(N):
    H+= -1.0*embed_full if False else 0
def full_op(ops,N):
    m=np.eye(1,dtype=complex)
    for k in range(N): m=np.kron(PAULIS[ops.get(k,'I')],m)
    return m
H=sum(-full_op({i:'Z',(i+1)%N:'Z'},N) for i in range(N)) + sum(-g*full_op({i:'X'},N) for i in range(N))
print("dense vs matrix-free E0 (N=6):", np.linalg.eigvalsh(H)[0], ground_state(6,g)[0])
# 4. correlation length
for g in [1.5,2.0,3.0]:
    E,psi=ground_state(18,g); c=[zz_correlator(psi,18,r) for r in range(1,9)]
    r=np.arange(2,7); sl=np.polyfit(r,np.log(np.abs(np.array(c)[r-1])),1)[0]
    print(f"g={g}: xi_numeric={-1/sl:.3f}  1/ln g={1/np.log(g):.3f}")
# 5. fit_term timing and sample eps
E,psi=ground_state(20,2.0); N=20
for D in [2,3,4,5]:
    for kind in ['zz','x']:
        w=2 if kind=='zz' else 1
        if D<w: continue
        sites=domain_sites(kind,D,0,N); h=term_matrix(kind,D,term_position(kind,D),2.0)
        rho=reduced_density(psi,N,sites)
        t=time.time(); a,lab,eps,d2=fit_term(rho,h,D,0.1); print(f"D={D} {kind}: eps={eps:.3e} var~{d2:.3f}  ({time.time()-t:.2f}s)")
