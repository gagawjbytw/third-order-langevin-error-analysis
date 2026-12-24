"""Exact-stage Gaussian experiments for Section 7. Run from any directory."""
import csv
from pathlib import Path
import mpmath as mp

BASE = Path(__file__).resolve().parent
SCHEMES = ("BAOAB","OBABO","BUB","UBU")


def transition(word, h, xi):
    """One-dimensional standard Gaussian, L=1, a=4. Return grid map and innovation."""
    gamma = 2 * mp.sqrt(xi)
    m = mp.matrix([[0,1,0],[0,0,gamma],[0,-gamma,-xi]])
    stage = {}
    for letter in set(word):
        t = h/word.count(letter)
        a, q = mp.eye(3), mp.zeros(3)
        if letter == "B":
            a[1,0] = -t
        elif letter == "A":
            a[0,1] = t
        elif letter == "O":
            r = mp.expm(m[1:,1:]*t)
            a[1:,1:] = r
            q[1:,1:] = mp.eye(2) - r*r.T
        elif letter == "U":
            # The off-diagonal block times exp(t M)^T integrates the noise covariance.
            block = mp.zeros(6)
            block[:3,:3], block[3:,3:], block[2,5] = m, -m.T, 2*xi
            exp = mp.expm(t*block)
            a = exp[:3,:3]
            q = exp[:3,3:]*a.T
        else:
            raise ValueError(letter)
        stage[letter] = a, q
    j, v = mp.eye(3), mp.zeros(3)
    for letter in word:
        a, q = stage[letter]
        j, v = a*j, a*v*a.T + q
    return j, v


def covariance(word, h, xi):
    j, v = transition(word,h,xi)
    mat = mp.eye(9)
    for i in range(9):
        for k in range(9):
            mat[i,k] -= j[i//3,k//3]*j[i%3,k%3]
    x = mp.lu_solve(mat,mp.matrix([v[i//3,i%3] for i in range(9)]))
    s = mp.matrix([[x[3*i+k] for k in range(3)] for i in range(3)])
    assert mp.norm(s-s.T)<mp.mpf("1e-32")
    assert mp.norm(s-j*s*j.T-v)<mp.mpf("1e-32")
    if word in ("BAOAB","OBABO"):
        f = 1-h*h/4
        exact = mp.diag([1,f,1] if word=="BAOAB" else [1/f,1,1])
        assert mp.norm(s-exact)<mp.mpf("1e-32")
    return (s+s.T)/2


def evaluate(word,h,b):
    xi = b/h
    s = covariance(word,h,xi)
    def w2(c):
        eig = mp.eigsy(c,eigvals_only=True)
        assert min(eig)>0
        return mp.sqrt(mp.fsum((mp.sqrt(x)-1)**2 for x in eig))
    full, slow = w2(s), w2(s[:2,:2])
    limit = mp.mpf(0)
    if word in ("BUB","UBU"):
        rule = (1+mp.exp(-b))/2 if word=="BUB" else mp.exp(-b/2)
        limit = 2/mp.sqrt(b)*(1/b-rule/(-mp.expm1(-b)))
    return dict(method=word,h=h,b=b,xi=xi,full=full,slow=slow,
                normalized_full=full/h**mp.mpf("1.5"), normalized_slow=slow/h**2,
                scaled_cross=s[0,2]/h**mp.mpf("1.5"), limit=limit)


def write(name,rows):
    with (BASE/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k:v if k=="method" else mp.nstr(v,18) for k,v in row.items()})


def compute():
    with mp.workdps(56):
        rows = []
        for name in SCHEMES[2:]:
            series = [evaluate(name,10**(-mp.mpf(j)/2),mp.mpf(1)) for j in range(6,13)]
            rows.extend(series)
            for key in ("full","slow"):
                print(name,key,mp.nstr(2*mp.log10(series[-2][key]/series[-1][key]),9))
        write("transition.csv",rows)
    # The block exponential contains a growing mode up to exp(100).
    with mp.workdps(112):
        rows = []
        for power in (4,5,6):
            h=mp.mpf(10)**(-power)
            for name in SCHEMES:
                series=[evaluate(name,h,mp.mpf(10)**(mp.mpf(k)/20)) for k in range(-40,41)]
                rows.extend(series)
                peak=max(series,key=lambda x:x["normalized_full"])
                print(name,power,"peak b, full/h^1.5, min/max slow/h^2, max coefficient error",
                      *[mp.nstr(x,9) for x in (peak["b"],peak["normalized_full"],
                        min(t["normalized_slow"] for t in series),max(t["normalized_slow"] for t in series),
                        max(abs(t["scaled_cross"]-t["limit"]) for t in series))],flush=True)
        write("memory_sweep.csv",rows)


if __name__ == "__main__":
    compute()
