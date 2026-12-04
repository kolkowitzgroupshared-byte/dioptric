"""Weighted two-pi design objective; uses fixed-duration mask-search constants."""
from analysis.sc_rqs_work.sc_rqs_mask_search import *

def optimize_weighted(masks,cap,scale,spectral_weights,seed=91):
    X=np.array([tensor(masks,s) for s in SC]);S,K,J,_=X.shape
    B=np.einsum("skli,sklj->skij",X,X)/J
    P=np.diag(np.r_[0.,spectral_weights])
    weights=1/np.array(scale)**2;weights/=weights.sum()
    ridge=.003*np.eye(D);info=np.tile(ridge,(S,1,1));chosen=[]
    for k in range(cap):
        inv=np.linalg.inv(info);W=inv@P@inv
        score=np.einsum("s,skij,sji->k",weights,B,W);score[chosen]=-np.inf
        if chosen:
            q=X[0,:,:,1:].reshape(K,-1);norm=np.linalg.norm(q,axis=1)
            for i in chosen:
                diff=np.linalg.norm(q-q[i],axis=1)/np.maximum(norm,norm[i]);score[diff<.035]=-np.inf
        top=np.argsort(score)[-min(48,K):];top=top[np.isfinite(score[top])]
        if not len(top):break
        c=np.linalg.inv(info[:,None]+B[:,top])
        obj=np.einsum("s,sk->k",weights,np.sum(np.diagonal(c[:,:,1:,1:],axis1=-2,axis2=-1)*spectral_weights,axis=-1))
        ix=top[obj.argmin()];chosen.append(int(ix));info+=B[:,ix]
    bank=[masks[i] for i in chosen];Z=X[:,chosen].reshape(S,-1,D);R=Z.shape[1]
    rng=np.random.default_rng(seed);info=np.tile(ridge,(S,1,1));used=np.zeros(R,bool);picks=[]
    def gain(info):
        inv=np.linalg.inv(info);u=np.einsum("sri,sij->srj",Z,inv)
        g=np.sum(u[:,:,1:]**2*spectral_weights,axis=-1)/(1+np.sum(u*Z,axis=-1))
        return weights@g
    for step in range(128):
        g=gain(info);g[used]=-np.inf;i=int(np.argmax(g));picks.append(i);used[i]=True
        info+=np.einsum("si,sj->sij",Z[:,i],Z[:,i])
    for _ in range(6):
        changes=0
        for k in rng.permutation(128):
            old=picks[k];info-=np.einsum("si,sj->sij",Z[:,old],Z[:,old]);used[old]=False
            g=gain(info);g[used]=-np.inf;i=int(np.argmax(g));picks[k]=i;used[i]=True
            info+=np.einsum("si,sj->sij",Z[:,i],Z[:,i]);changes+=i!=old
        if changes==0:break
    p=np.array([(i//J,i%J) for i in picks]);active=np.unique(p[:,0]);remap={v:i for i,v in enumerate(active)}
    p[:,0]=[remap[i] for i in p[:,0]];p=p[np.lexsort((p[:,1],p[:,0]))]
    return [bank[i] for i in active],p

