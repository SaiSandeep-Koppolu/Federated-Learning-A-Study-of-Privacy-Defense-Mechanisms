import secrets
import numpy as np
from typing import List, Tuple, Optional

PRIME = (1 << 61) - 1
SCALE = 10 ** 6
HEADROOM = 64


def _modinv(a: int, p: int) -> int:
    return pow(int(a), p - 2, p)


def _lagrange_weights_at_zero(xs: List[int], p: int) -> List[int]:
    weights = []
    for i in range(len(xs)):
        num, den = 1, 1
        for j in range(len(xs)):
            if i != j:
                num = (num * (-xs[j])) % p
                den = (den * (xs[i] - xs[j])) % p
        weights.append(num * _modinv(den, p) % p)
    return weights


class ShamirSMC:

    def __init__(self,
                 n_parties: int = 4,
                 threshold: int = 3,
                 prime:     int = PRIME,
                 scale:     int = SCALE):
        assert 2 <= threshold <= n_parties, "need 2 <= threshold <= n_parties"
        self.n     = n_parties
        self.t     = threshold
        self.p     = prime
        self.scale = scale

    """ Fixed-point encoding into the prime field """

    def _encode_array(self, flat: np.ndarray) -> np.ndarray:
        scaled = np.rint(flat * self.scale)
        assert np.all(np.abs(scaled) < (self.p // 2) // HEADROOM), "value outside the fixed-point range"
        return scaled.astype(np.int64).astype(object) % self.p

    def _decode_array(self, acc: np.ndarray) -> np.ndarray:
        half = self.p // 2
        out = np.empty(len(acc), dtype=np.float64)
        for i, v in enumerate(acc):
            v = int(v)
            out[i] = (v - self.p if v > half else v) / self.scale
        return out

    """ Sharing: a random polynomial of degree t-1 per value, one evaluation per party """

    def create_shares(self, weights: np.ndarray) -> Tuple[List[np.ndarray], tuple]:
        shape  = weights.shape
        secret = self._encode_array(np.asarray(weights, dtype=np.float64).flatten())
        n_elem = secret.shape[0]

        coeffs = [
            np.array([secrets.randbelow(self.p) for _ in range(n_elem)], dtype=object)
            for _ in range(self.t - 1)
        ]

        shares = []
        for x in range(1, self.n + 1):
            acc   = secret.copy()
            power = 1
            for c in coeffs:
                power *= x
                acc = (acc + c * power) % self.p
            shares.append(acc)
        return shares, shape

    """ Aggregation: every party adds the shares it holds, no party sees a plain value """

    def aggregate_shares(
        self,
        client_share_tuples: List[Tuple[List[np.ndarray], tuple]]
    ) -> Tuple[List[np.ndarray], tuple, int]:
        n_clients  = len(client_share_tuples)
        shape      = client_share_tuples[0][1]
        sum_shares = []
        for party in range(self.n):
            total = client_share_tuples[0][0][party]
            for c in range(1, n_clients):
                total = total + client_share_tuples[c][0][party]
            sum_shares.append(total % self.p)
        return sum_shares, shape, n_clients

    """ Reconstruction by Lagrange interpolation at zero """

    def _interpolate(self, shares: List[np.ndarray], parties: List[int]) -> np.ndarray:
        weights = _lagrange_weights_at_zero([i + 1 for i in parties], self.p)
        acc = None
        for w, i in zip(weights, parties):
            term = shares[i] * w
            acc = term if acc is None else acc + term
        return self._decode_array(acc % self.p)

    def reconstruct(
        self,
        sum_shares:  List[np.ndarray],
        shape:       tuple,
        n_clients:   int = 1,
        use_parties: Optional[List[int]] = None
    ) -> np.ndarray:
        if use_parties is None:
            use_parties = list(range(self.t))
        parties = list(dict.fromkeys(use_parties))
        assert len(parties) >= self.t, \
            f"Need at least {self.t} distinct parties to reconstruct, got {len(parties)}"
        values = self._interpolate(sum_shares, parties)
        return (values / n_clients).reshape(shape)

    """ What a coalition below the threshold can compute from the shares it holds """

    def adversarial_reconstruct(
        self,
        shares:  List[np.ndarray],
        shape:   tuple,
        parties: List[int]
    ) -> np.ndarray:
        parties = list(dict.fromkeys(parties))
        assert len(parties) < self.t, "a coalition of t or more parties reconstructs the secret"
        return self._interpolate(shares, parties).reshape(shape)