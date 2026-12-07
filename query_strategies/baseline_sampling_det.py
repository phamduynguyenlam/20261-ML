import numpy as np
import torch
from .strategy import Strategy

def gram_red(L, L_inv, u_loc):
    n = np.shape(L_inv)[0]
    ms = np.array([False for i in range(n)])
    ms[u_loc] = True
    L_red = L[~ms][:, ~ms]
    D = L_inv[~ms][:, ~ms]
    e = L_inv[~ms][:, ms]
    f = L_inv[ms][:, ms]
    L_red_inv = D - e @ e.t() / f
    return L_red, L_red_inv

def gram_aug(L_Y, L_Y_inv, b_u, c_u):
    d_u = c_u - b_u.t() @ L_Y_inv @ b_u
    g_u = L_Y_inv @ b_u
    L_aug = torch.cat((torch.cat((L_Y, b_u), 1), torch.cat((b_u.t(), c_u), 1)), 0)
    L_aug_inv = torch.cat((torch.cat([L_Y_inv + g_u @ g_u.t() / d_u, -g_u/d_u], 1), torch.cat((-g_u.T/d_u, 1.0/d_u), 1)), 0)
    return L_aug, L_aug_inv

def sample_k_imp(Phi, k, max_iter, rng=np.random, device=None):
    n = np.shape(Phi)[0]
    Ind = rng.choice(range(n), size=k, replace=False)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    Phi = torch.as_tensor(Phi, device=device)
    if n == k: return Ind

    X = [False] * n
    for i in Ind: X[i] = True
    X = np.array(X)

    L_X = Phi[Ind, :] @ Phi[Ind, :].t()
    L_X_inv = torch.pinverse(L_X)
    for i in range(1, max_iter):

        u = rng.choice(np.arange(n)[X])
        v = rng.choice(np.arange(n)[~X])

        for j in range(len(Ind)):
            if Ind[j] == u:
                u_loc = j

        L_Y, L_Y_inv = gram_red(L_X, L_X_inv, u_loc)
        Ind_red = [i for i in Ind if i != u]
        b_u = Phi[Ind_red, :] @ Phi[[u], :].t()
        c_u = Phi[[u], :] @ Phi[[u], :].t()
        b_v = Phi[Ind_red, :] @ Phi[[v], :].t()
        c_v = Phi[[v], :] @ Phi[[v], :].t()

        p = min(1, (c_v - b_v.t() @ L_Y_inv @ b_v) / (c_u - b_u.t() @ L_Y_inv @ b_u))
        if rng.uniform() <= p:
            X[u] = False
            X[v] = True
            Ind = Ind_red + [v]
            L_X, L_X_inv = gram_aug(L_Y, L_Y_inv, b_v, c_v)

        if i % k == 0:
            print('Iter ', i)

    return Ind

class BaselineSampling(Strategy):
    def __init__(self, X, Y, idxs_lb, net, handler, args):
        super(BaselineSampling, self).__init__(X, Y, idxs_lb, net, handler, args)

    def query(self, n):
        idxs_unlabeled = np.arange(self.n_pool)[~self.idxs_lb]
        gradEmbedding = self.get_grad_embedding(self.X[idxs_unlabeled], self.Y.numpy()[idxs_unlabeled]).numpy()
        chosen = sample_k_imp(gradEmbedding, n, max_iter= int(5 * n * np.log(n)))
        return idxs_unlabeled[chosen]
