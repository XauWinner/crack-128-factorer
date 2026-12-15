import os
import sys
from math import gcd, isqrt, prod

# (trial-division bound, packed-rho group size, batch-gcd length, primorial chunk bits)
CFG = (5000, 6, 128, 1024)


def is_prime(n):
    """Deterministic Miller-Rabin for n < 2**64.

    Caller guarantees n is odd and has no prime factor <= trial bound.
    Small n uses proven smaller base sets; large n uses Sinclair's set.
    """
    if n < 4759123141:
        bases = (2, 7, 61)
    elif n < 2152302898747:
        bases = (2, 3, 5, 7, 11)
    else:
        bases = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in bases:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _backtrack(n, x, y, c, steps):
    """Replay one batch step by step; return a nontrivial factor or 0."""
    for _ in range(steps):
        y = (y * y + c) % n
        d = gcd(x - y, n)
        if d == n:
            return 0
        if d > 1:
            return d
    return 0


def _rho_one(n, batch, c=1):
    """Pollard-Brent for a single composite n; retry with a new c on a cycle."""
    while True:
        y = 2
        r = 1
        g = 1
        x = ys = 0
        blen = 0
        while g == 1 and r <= 1 << 16:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                blen = batch if batch < r - k else r - k
                q = 1
                for _ in range(blen):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                k += blen
                g = gcd(q, n)
            r <<= 1
        if 1 < g < n:
            return g
        if g == n:
            d = _backtrack(n, x, ys, c, blen)
            if d:
                return d
        c += 2


def _rho_packed(moduli, group, batch):
    """One nontrivial factor per modulus, via CRT-packed Pollard-Brent.

    Moduli are sorted descending and processed in bounded groups.  The
    packed modulus shrinks as soon as a component splits; a component whose
    batch gcd swallows it whole is backtracked, and falls back to individual
    Brent with a different c if the packed polynomial cycles on it.
    """
    res = [0] * len(moduli)
    order = sorted(range(len(moduli)), key=moduli.__getitem__, reverse=True)
    for start in range(0, len(order), group):
        active = order[start:start + group]
        M = 1
        for i in active:
            M *= moduli[i]
        c = 1
        y = 2
        r = 1
        while active and r <= 1 << 16:
            x = y
            for _ in range(r):
                y = (y * y + c) % M
            k = 0
            while k < r and active:
                ys = y
                blen = batch if batch < r - k else r - k
                q = 1
                for _ in range(blen):
                    y = (y * y + c) % M
                    q = q * (x - y) % M
                k += blen
                g = gcd(q, M)
                if g == 1:
                    continue
                still = []
                for i in active:
                    n = moduli[i]
                    gi = gcd(g, n)
                    if gi == 1:
                        still.append(i)
                    elif gi < n:
                        res[i] = gi
                    else:
                        d = _backtrack(n, x % n, ys % n, c, blen)
                        res[i] = d if d else _rho_one(n, batch, c + 2)
                if len(still) < len(active):
                    active = still
                    if active:
                        M = 1
                        for i in active:
                            M *= moduli[i]
                        x %= M
                        y %= M
            r <<= 1
        for i in active:
            res[i] = _rho_one(moduli[i], batch, c + 2)
    return res


def solve(nums):
    bound, group, batch, chunk_bits = CFG

    # Sieve odd primes <= bound and pack them into primorial chunks.
    bs = bytearray(b"\x01") * (bound + 1)
    bs[0:2] = b"\x00\x00"
    for i in range(2, isqrt(bound) + 1):
        if bs[i]:
            bs[i * i:bound + 1:i] = b"\x00" * ((bound - i * i) // i + 1)
    chunks = []
    cur = 1
    cp = []
    for p in range(3, bound + 1, 2):
        if bs[p]:
            cur *= p
            cp.append(p)
            if cur.bit_length() >= chunk_bits:
                chunks.append((cur, cp))
                cur = 1
                cp = []
    if cp:
        chunks.append((cur, cp))
    primorial = prod(c for c, _ in chunks)
    single_chunk = len(chunks) == 1

    fac_map = {}
    pending = []  # (residual > 1 with no small factor, factor list, multiplicity)
    for x in nums:
        if x in fac_map:
            continue
        fac = []
        fac_map[x] = fac
        n = x
        if n % 2 == 0:
            tz = (n & -n).bit_length() - 1
            fac.extend([2] * tz)
            n >>= tz
        if n > 1:
            g0 = gcd(n, primorial)
            if g0 > 1:
                for chunk_prod, chunk_primes in chunks:
                    g = g0 if single_chunk else gcd(n, chunk_prod)
                    if g == 1:
                        continue
                    for p in chunk_primes:
                        if g % p == 0:
                            g //= p
                            while True:
                                n, rem = divmod(n, p)
                                if rem:
                                    n = n * p + rem
                                    break
                                fac.append(p)
                            if g == 1:
                                break
                    if n == 1:
                        break
        if n > 1:
            pending.append((n, fac, 1))

    # Rounds: exact square check, Miller-Rabin, then packed rho on the
    # remaining composites; split parts re-enter the next round.
    thresh = bound * bound
    while pending:
        pool = []
        for n, fac, mult in pending:
            while True:
                s = isqrt(n)
                if s * s != n:
                    break
                n = s
                mult *= 2
            if n <= thresh or is_prime(n):
                fac.extend([n] * mult)
            else:
                pool.append((n, fac, mult))
        if not pool:
            break
        splits = _rho_packed([n for n, _, _ in pool], group, batch)
        pending = []
        for (n, fac, mult), d in zip(pool, splits):
            pending.append((d, fac, mult))
            pending.append((n // d, fac, mult))

    cache = {}
    lines = []
    for x in nums:
        line = cache.get(x)
        if line is None:
            fac = fac_map[x]
            fac.sort()
            line = " ".join(map(str, fac))
            cache[x] = line
        lines.append(line)
    return "\n".join(lines) + ("\n" if lines else "")


def solve_bytes(data):
    parts = data.split()
    if not parts:
        return b""
    n = int(parts[0])
    nums = list(map(int, parts[1:1 + n]))
    return solve(nums).encode()


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    data = None
    name = None
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for nm in names:
        path = os.path.join(in_dir, nm)
        if os.path.isfile(path):
            name = nm
            with open(path, "rb") as f:
                data = f.read()
            break
    if data is None:
        sys.stdout.buffer.write(solve_bytes(sys.stdin.buffer.read()))
        return
    out = solve_bytes(data)
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    base = name.rsplit(".", 1)[0] if "." in name else name
    with open(os.path.join(out_dir, base + ".out"), "wb") as f:
        f.write(out)


if __name__ == "__main__":
    main()
