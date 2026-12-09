"""Correlation map -> tampering probability: two-component GMM, host rule, saturation, median filter."""
import cv2
import numpy as np
from scipy import ndimage
from scipy.stats import norm
from sklearn.mixture import GaussianMixture


def host_part(L, ring=2):
    """Host part of a hard split L (0/1): score s_k = area fraction + share of the frame border (outer ring of
    `ring` blocks), s_0 + s_1 = 2; the larger score is the host. Returns (host, margin |s_1 - 1|)."""
    border = np.zeros(L.shape, bool)
    border[:ring], border[-ring:], border[:, :ring], border[:, -ring:] = True, True, True, True
    s1 = L.mean() + L[border].mean()
    return int(s1 > 1), abs(s1 - 1)


def gmm_posterior(F, ring=2):
    """Posterior probability of the non-host component of a 2-component GMM of the map F, and the margin."""
    X = F.reshape(-1, 1)
    gm = GaussianMixture(n_components=2, random_state=0, means_init=[[X.min()], [X.max()]]).fit(X)
    L = gm.predict(X)
    host, margin = host_part(L.reshape(F.shape), ring)
    t = 1 - host
    pdf = [norm(gm.means_[k, 0], gm.covariances_[k].ravel()[0] ** .5).pdf for k in (0, 1)]
    ratio = np.mean(L == host) * pdf[host](F) / (np.mean(L == t) * pdf[t](F) + 1e-7)
    return 1 / (1 + ratio), margin


def neutralize_saturated(T, img, low=.02, high=.98):
    """Blocks over (near) saturated luminance carry no trace: they get the median of T."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, T.shape[::-1], interpolation=cv2.INTER_LINEAR)
    T = T.copy()
    T[(g < low) | (g > high)] = np.median(T)
    return T


def median(T, size=7):
    return ndimage.median_filter(T, size=size) if size > 1 else T
