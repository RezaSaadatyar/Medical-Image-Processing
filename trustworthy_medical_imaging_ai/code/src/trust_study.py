"""Image-level teaching audit. All training and calibration use development data."""
from pathlib import Path
import numpy as np
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize_scalar
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

def images(split, *, foreign=False):
    from medmnist import OrganAMNIST, PneumoniaMNIST
    root = Path('/content/trust_study/data')
    root.mkdir(parents=True, exist_ok=True)
    dataset = (PneumoniaMNIST if foreign else OrganAMNIST)(split=split, download=True, root=str(root))
    y = dataset.labels.ravel()
    rng = np.random.default_rng(731)
    cap = 160 if split == 'train' else 80
    ids = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), min(cap, sum(y == c)),
                                              replace=False) for c in np.unique(y)]))
    return dataset.imgs[ids].astype('float32') / 255, y[ids], ids

def grid(x):
    """Mean in disjoint 2 by 2 cells; keep coarse spatial layout."""
    return x.reshape(-1,14,2,14,2).mean(axis=(2,4)).reshape(-1,196)

def fit():
    x,y,_ = images('train')
    return make_pipeline(StandardScaler(), LogisticRegression(C=.1,max_iter=800)).fit(grid(x),y)

def validation():
    x,y,ids = images('val')
    a,b = train_test_split(np.arange(len(y)),test_size=.5,stratify=y,random_state=731)
    return (x[a],y[a],ids[a]), (x[b],y[b],ids[b])

def temperature(z,y):
    def loss(log_t):
        s = z / np.exp(log_t)
        return (logsumexp(s,axis=1)-s[np.arange(len(y)),y]).mean()
    return float(np.exp(minimize_scalar(loss,bounds=(-3,3),method='bounded').x))

def bins(p,y,n=10):
    conf = p.max(1)
    hit = p.argmax(1)==y
    ids = np.minimum((n*conf).astype(int),n-1)
    return [(k,int(sum(ids==k)),conf[ids==k].mean(),hit[ids==k].mean())
            for k in range(n) if np.any(ids==k)]

def scores(p,y):
    groups = bins(p,y)
    return dict(n=len(y), accuracy=(p.argmax(1)==y).mean(),
                nll=-np.log(np.clip(p[np.arange(len(y)),y],1e-15,1)).mean(),
                brier=((p-np.eye(p.shape[1])[y])**2).sum(1).mean(),
                ece=sum(n*abs(c-a) for _,n,c,a in groups)/len(y))

def policy(p,y,threshold):
    accepted = p.max(1)>=threshold
    wrong = p.argmax(1)!=y
    return dict(coverage=accepted.mean(),review=int(sum(~accepted)),
                accepted_errors=int(sum(wrong & accepted)),
                risk=wrong[accepted].mean() if accepted.any() else np.nan)

def context():
    model = fit()
    (x,y,_), dev = validation()
    t = temperature(model.decision_function(grid(x)), y)
    def predict(images):
        return softmax(model.decision_function(grid(images))/t,axis=1)
    threshold = float(np.quantile(predict(dev[0]).max(1),.2))
    return model,predict,t,threshold
