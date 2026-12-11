"""Agent-based transaction-world simulator with injected laundering typologies.

Why a simulator when the IBM AMLworld data exists?

* It is the *only* way to get typology-level ground truth with full control over the knobs that
  matter for a methodology comparison (camouflage, mule reuse, structuring rate).
* It runs in seconds, so the whole benchmark is reproducible on a laptop and in CI.
* The IBM adapter (``amlgraph.data.ibm``) emits the exact same schema, so every result in this
  repository can be re-run on AMLworld by switching ``data.source`` in the config.

The world is deliberately *not* easy for any single method:

Legitimate behaviour (the confounders)
    * individuals buy from merchants (heavy-tailed merchant popularity => huge legitimate fan-in),
    * pay a few billers on a monthly schedule, and transfer to a small social circle (which creates
      legitimate 2-cycles: friends paying each other back),
    * employers run payroll (legitimate fan-out with near-identical amounts),
    * companies pay suppliers (legitimate B2B wires, many of them cross-currency and above the
      reporting threshold, some just below it),
    * a small share of individuals make one-off large purchases (car, property deposit),
    * companies make self "reinvestment" transfers.

Laundering behaviour (the eight AMLworld typologies)
    fan_out, fan_in, cycle, scatter_gather, gather_scatter, bipartite, stack, layering_chain.
    Participants are drawn from a reusable *mule pool* (so schemes share accounts, as real money-mule
    networks do) or from ordinary accounts that keep their normal activity (camouflage). A share of
    schemes structure their amounts just below the reporting threshold; the rest do not.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from amlgraph.config import SimulatorConfig
from amlgraph.data.schema import (
    PAYMENT_FORMATS,
    USD_RATES,
    TransactionData,
    coerce_transactions,
    derive_account_labels,
)

logger = logging.getLogger(__name__)

DAY = 86_400.0
HOUR = 3_600.0

FIAT_WEIGHTS: dict[str, float] = {
    "US Dollar": 0.34,
    "Euro": 0.20,
    "UK Pound": 0.07,
    "Rupee": 0.06,
    "Yuan": 0.06,
    "Yen": 0.05,
    "Canadian Dollar": 0.04,
    "Australian Dollar": 0.03,
    "Swiss Franc": 0.03,
    "Mexican Peso": 0.03,
    "Brazil Real": 0.03,
    "Saudi Riyal": 0.02,
    "Shekel": 0.02,
    "Ruble": 0.02,
}

# Hourly activity profile (index = hour of day); legitimate retail activity peaks mid-day/evening.
DIURNAL = np.array(
    [0.3, 0.2, 0.15, 0.1, 0.1, 0.2, 0.5, 0.9, 1.2, 1.4, 1.5, 1.6,
     1.7, 1.6, 1.5, 1.5, 1.6, 1.8, 1.9, 1.8, 1.5, 1.1, 0.8, 0.5]
)
DIURNAL = DIURNAL / DIURNAL.sum()

FORMAT_MIX: dict[str, dict[str, float]] = {
    "purchase": {"Credit Card": 0.62, "ACH": 0.16, "Cash": 0.14, "Cheque": 0.05, "Bitcoin": 0.03},
    "p2p": {"ACH": 0.50, "Cash": 0.16, "Cheque": 0.08, "Credit Card": 0.10, "Wire": 0.12, "Bitcoin": 0.04},
    "bill": {"ACH": 0.70, "Cheque": 0.18, "Credit Card": 0.12},
    "payroll": {"ACH": 0.86, "Cheque": 0.09, "Wire": 0.05},
    "b2b": {"Wire": 0.48, "ACH": 0.36, "Cheque": 0.14, "Bitcoin": 0.02},
    "large": {"Wire": 0.55, "Cheque": 0.25, "ACH": 0.20},
    "self": {"Reinvestment": 1.0},
    "laundering": {"ACH": 0.30, "Wire": 0.22, "Cash": 0.16, "Cheque": 0.10, "Credit Card": 0.10, "Bitcoin": 0.12},
}

INDIVIDUAL, MERCHANT, COMPANY = 0, 1, 2


@dataclass
class _Buffer:
    """Column buffers for emitted transactions (concatenated once at the end)."""

    src: list[np.ndarray] = field(default_factory=list)
    dst: list[np.ndarray] = field(default_factory=list)
    t: list[np.ndarray] = field(default_factory=list)
    usd: list[np.ndarray] = field(default_factory=list)
    fmt: list[np.ndarray] = field(default_factory=list)
    typ: list[np.ndarray] = field(default_factory=list)

    def add(self, src, dst, t, usd, fmt, typology: str = "") -> None:
        src = np.atleast_1d(np.asarray(src, dtype=np.int64))
        n = len(src)
        self.src.append(src)
        self.dst.append(np.atleast_1d(np.asarray(dst, dtype=np.int64)))
        self.t.append(np.atleast_1d(np.asarray(t, dtype=np.float64)))
        self.usd.append(np.atleast_1d(np.asarray(usd, dtype=np.float64)))
        self.fmt.append(np.atleast_1d(np.asarray(fmt, dtype=object)))
        self.typ.append(np.full(n, typology, dtype=object))

    def concat(self) -> dict[str, np.ndarray]:
        return {
            "src": np.concatenate(self.src),
            "dst": np.concatenate(self.dst),
            "t": np.concatenate(self.t),
            "usd": np.concatenate(self.usd),
            "fmt": np.concatenate(self.fmt),
            "typ": np.concatenate(self.typ),
        }


class TransactionWorldSimulator:
    """Generate a synthetic transaction world. ``run()`` returns validated ``TransactionData``."""

    def __init__(self, cfg: SimulatorConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or SimulatorConfig()
        self.rng = np.random.default_rng(seed)
        self.horizon = self.cfg.n_days * DAY
        self.buf = _Buffer()
        self.scheme_log: list[dict] = []

    # ------------------------------------------------------------------ helpers
    def _times(self, n: int, lo: float = 0.0, hi: float | None = None) -> np.ndarray:
        """Diurnal timestamps: uniform day within [lo, hi), hour from the diurnal profile."""
        hi = self.horizon if hi is None else hi
        days = self.rng.integers(int(lo // DAY), max(int(lo // DAY) + 1, int(hi // DAY)), size=n)
        hours = self.rng.choice(24, size=n, p=DIURNAL)
        secs = self.rng.uniform(0, HOUR, size=n)
        return np.clip(days * DAY + hours * HOUR + secs, 0, self.horizon - 1)

    def _formats(self, kind: str, n: int) -> np.ndarray:
        mix = FORMAT_MIX[kind]
        return self.rng.choice(np.array(list(mix), dtype=object), size=n, p=np.array(list(mix.values())))

    def _lognormal(self, median: np.ndarray | float, sigma: float, size: int | None = None) -> np.ndarray:
        return np.asarray(median) * self.rng.lognormal(0.0, sigma, size=size)

    def _local_choice(
        self, src: np.ndarray, pool: np.ndarray, p_local: float, weights: np.ndarray | None = None
    ) -> np.ndarray:
        """Pick one counterparty per ``src`` from ``pool``; with probability ``p_local`` the pick is
        restricted to counterparties banking in the same currency area (most payments are domestic)."""
        rng = self.rng
        w = np.ones(len(pool)) if weights is None else np.asarray(weights, dtype=float)
        out = rng.choice(pool, size=len(src), p=w / w.sum())
        src_cur = self.acct_currency[src]
        pool_cur = self.acct_currency[pool]
        local = rng.random(len(src)) < p_local
        for cur in np.unique(src_cur[local]):
            sel = np.flatnonzero(local & (src_cur == cur))
            mask = pool_cur == cur
            if not mask.any():
                continue
            wl = w[mask]
            out[sel] = rng.choice(pool[mask], size=len(sel), p=wl / wl.sum())
        return out

    # ------------------------------------------------------------------ population
    def _build_population(self) -> None:
        c, rng = self.cfg, self.rng
        currencies = np.array(list(FIAT_WEIGHTS), dtype=object)
        cur_p = np.array(list(FIAT_WEIGHTS.values()))
        self.bank_currency = rng.choice(currencies, size=c.n_banks, p=cur_p / cur_p.sum())
        bank_size = 1.0 / np.arange(1, c.n_banks + 1) ** 1.05
        self.acct_bank = rng.choice(c.n_banks, size=c.n_accounts, p=bank_size / bank_size.sum())
        self.acct_currency = self.bank_currency[self.acct_bank]

        kind = np.full(c.n_accounts, INDIVIDUAL, dtype=np.int8)
        is_business = rng.random(c.n_accounts) < c.business_frac
        is_merchant = is_business & (rng.random(c.n_accounts) < c.merchant_frac_of_business)
        kind[is_business] = COMPANY
        kind[is_merchant] = MERCHANT
        self.kind = kind
        self.individuals = np.flatnonzero(kind == INDIVIDUAL)
        self.merchants = np.flatnonzero(kind == MERCHANT)
        self.companies = np.flatnonzero(kind == COMPANY)
        billers_mask = rng.random(len(self.companies)) < 0.12
        self.billers = self.companies[billers_mask]
        self.employers = self.companies[~billers_mask]

        # Per-account scale of typical spend and activity (heavy-tailed).
        self.spend_scale = np.where(
            kind == INDIVIDUAL,
            rng.lognormal(np.log(45.0), 0.6, c.n_accounts),
            rng.lognormal(np.log(2_500.0), 1.0, c.n_accounts),
        )
        self.activity = rng.lognormal(np.log(0.12), 0.7, c.n_accounts)
        logger.info(
            "Population: %d individuals, %d merchants, %d companies (%d billers) across %d banks",
            len(self.individuals), len(self.merchants), len(self.companies), len(self.billers), c.n_banks,
        )

    # ------------------------------------------------------------------ legitimate activity
    def _purchases(self) -> None:
        rng = self.rng
        ind = self.individuals
        counts = rng.poisson(self.activity[ind] * self.cfg.n_days)
        src = np.repeat(ind, counts)
        popularity = rng.pareto(1.2, len(self.merchants)) + 1.0
        dst = self._local_choice(src, self.merchants, 0.85, popularity)
        usd = self._lognormal(self.spend_scale[src], 0.9)
        self.buf.add(src, dst, self._times(len(src)), usd, self._formats("purchase", len(src)))

    def _p2p(self) -> None:
        rng = self.rng
        ind = self.individuals
        n_contacts = rng.integers(1, 6, size=len(ind))
        src = np.repeat(ind, n_contacts)
        # Social locality: contacts are mostly domestic and often bank at the same institution.
        same_bank = rng.random(len(src)) < 0.4
        dst = self._local_choice(src, ind, 0.9)
        by_bank = pd.Series(ind).groupby(self.acct_bank[ind]).apply(np.asarray).to_dict()
        for i in np.flatnonzero(same_bank):
            pool = by_bank[self.acct_bank[src[i]]]
            dst[i] = pool[rng.integers(len(pool))]
        keep = src != dst
        src, dst = src[keep], dst[keep]
        # Reciprocity: a share of social ties are two-way (legitimate 2-cycles).
        recip = rng.random(len(src)) < 0.4
        src, dst = np.concatenate([src, dst[recip]]), np.concatenate([dst, src[recip]])
        per_edge = rng.poisson(0.03 * self.cfg.n_days, size=len(src)) + 1
        s, d = np.repeat(src, per_edge), np.repeat(dst, per_edge)
        usd = self._lognormal(self.spend_scale[s] * 2.5, 1.0)
        self.buf.add(s, d, self._times(len(s)), usd, self._formats("p2p", len(s)))

    def _bills(self) -> None:
        rng = self.rng
        ind = self.individuals
        n_bills = rng.integers(1, 4, size=len(ind))
        src = np.repeat(ind, n_bills)
        dst = self._local_choice(src, self.billers, 0.95)
        amount = rng.lognormal(np.log(140.0), 0.6, size=len(src))
        day = rng.integers(0, 28, size=len(src))
        months = int(np.ceil(self.cfg.n_days / 30))
        for m in range(months):
            t = (m * 30 + day) * DAY + rng.uniform(6, 22, len(src)) * HOUR
            ok = t < self.horizon
            usd = amount[ok] * rng.uniform(0.97, 1.03, ok.sum())
            self.buf.add(src[ok], dst[ok], t[ok], usd, self._formats("bill", int(ok.sum())))

    def _payroll(self) -> None:
        rng = self.rng
        employed = self.individuals[rng.random(len(self.individuals)) < self.cfg.employment_rate]
        size = rng.pareto(1.1, len(self.employers)) + 1.0
        employer = self._local_choice(employed, self.employers, 0.9, size)
        salary = rng.lognormal(np.log(2_100.0), 0.55, len(employed))
        pay_offset = rng.integers(0, 14, size=len(self.employers))
        offset_of = dict(zip(self.employers, pay_offset, strict=True))
        offsets = np.array([offset_of[e] for e in employer])
        for period in range(int(np.ceil(self.cfg.n_days / 14)) + 1):
            t = (period * 14 + offsets) * DAY + rng.uniform(1, 5, len(employed)) * HOUR
            ok = t < self.horizon
            self.buf.add(employer[ok], employed[ok], t[ok], salary[ok], self._formats("payroll", int(ok.sum())))

    def _b2b(self) -> None:
        rng = self.rng
        buyers = np.concatenate([self.companies, self.merchants])
        n_sup = rng.integers(1, 6, size=len(buyers))
        src = np.repeat(buyers, n_sup)
        dst = self._local_choice(src, self.companies, 0.65)
        keep = src != dst
        src, dst = src[keep], dst[keep]
        per_edge = rng.poisson(0.04 * self.cfg.n_days, size=len(src)) + 1
        s, d = np.repeat(src, per_edge), np.repeat(dst, per_edge)
        usd = self._lognormal(self.spend_scale[s], 1.1)
        self.buf.add(s, d, self._times(len(s)), usd, self._formats("b2b", len(s)))

    def _large_one_offs(self) -> None:
        rng = self.rng
        buyers = self.individuals[rng.random(len(self.individuals)) < 0.03]
        dst = rng.choice(np.concatenate([self.companies, self.merchants]), size=len(buyers))
        usd = rng.lognormal(np.log(18_000.0), 0.6, len(buyers))
        self.buf.add(buyers, dst, self._times(len(buyers)), usd, self._formats("large", len(buyers)))

    def _reinvestment(self) -> None:
        rng = self.rng
        cos = self.companies[rng.random(len(self.companies)) < 0.3]
        per = rng.poisson(2, len(cos)) + 1
        s = np.repeat(cos, per)
        usd = self._lognormal(self.spend_scale[s] * 2, 0.8)
        self.buf.add(s, s, self._times(len(s)), usd, self._formats("self", len(s)))

    # ------------------------------------------------------------------ laundering
    def _participants(self, k: int, taken: set[int]) -> np.ndarray:
        """Draw ``k`` distinct participants, reusing the mule pool with ``mule_reuse_prob``."""
        out: list[int] = []
        while len(out) < k:
            if self.rng.random() < self.cfg.mule_reuse_prob:
                a = int(self.mule_pool[self.rng.integers(len(self.mule_pool))])
            else:
                a = int(self.rng.choice(self.launder_candidates, p=self.launder_weights))
            if a not in taken and a not in out:
                out.append(a)
        taken.update(out)
        return np.array(out, dtype=np.int64)

    def _split_amounts(self, total: float, k: int, structuring: bool) -> np.ndarray:
        threshold = self.cfg.reporting_threshold_usd
        if structuring:
            return self.rng.uniform(0.80, 0.995, k) * threshold
        weights = self.rng.dirichlet(np.full(k, 3.0))
        return total * weights

    def _emit(self, src, dst, t, usd, typology: str) -> None:
        n = len(np.atleast_1d(src))
        self.buf.add(src, dst, np.clip(t, 0, self.horizon - 1), usd, self._formats("laundering", n), typology)

    def _hop_delay(self, n: int) -> np.ndarray:
        """Delay between receiving and forwarding funds: rapid but not instantaneous."""
        return self.rng.gamma(2.0, 8.0 * HOUR, size=n)

    def _scheme(self, typology: str) -> None:
        rng, cfg = self.rng, self.cfg
        taken: set[int] = set()
        t0 = rng.uniform(0, max(self.horizon - 12 * DAY, self.horizon * 0.5))
        total = float(rng.lognormal(np.log(30_000.0), 0.9))
        structuring = rng.random() < cfg.structuring_prob
        fee = lambda x: x * rng.uniform(0.92, 0.995, np.shape(x))  # noqa: E731

        if typology == "fan_out":
            k = int(rng.integers(5, 15))
            s, m = self._participants(1, taken), self._participants(k, taken)
            amts = self._split_amounts(total, k, structuring)
            self._emit(np.repeat(s, k), m, t0 + rng.uniform(0, 3 * DAY, k), amts, typology)
            members = np.concatenate([s, m])
        elif typology == "fan_in":
            k = int(rng.integers(5, 15))
            srcs, c = self._participants(k, taken), self._participants(1, taken)
            amts = self._split_amounts(total, k, structuring)
            self._emit(srcs, np.repeat(c, k), t0 + rng.uniform(0, 3 * DAY, k), amts, typology)
            members = np.concatenate([srcs, c])
        elif typology == "cycle":
            k = int(rng.integers(3, 9))
            ring = self._participants(k, taken)
            amt, t = total / 3, t0
            for i in range(k):
                self._emit(ring[i], ring[(i + 1) % k], t, amt, typology)
                amt, t = float(fee(amt)), t + float(self._hop_delay(1)[0])
            members = ring
        elif typology == "scatter_gather":
            k = int(rng.integers(4, 11))
            s, mid, d = self._participants(1, taken), self._participants(k, taken), self._participants(1, taken)
            amts = self._split_amounts(total, k, structuring)
            t1 = t0 + rng.uniform(0, 2 * DAY, k)
            self._emit(np.repeat(s, k), mid, t1, amts, typology)
            self._emit(mid, np.repeat(d, k), t1 + self._hop_delay(k), fee(amts), typology)
            members = np.concatenate([s, mid, d])
        elif typology == "gather_scatter":
            k1, k2 = int(rng.integers(4, 9)), int(rng.integers(4, 9))
            a, hub, b = self._participants(k1, taken), self._participants(1, taken), self._participants(k2, taken)
            amts_in = self._split_amounts(total, k1, structuring)
            t1 = t0 + rng.uniform(0, 2 * DAY, k1)
            self._emit(a, np.repeat(hub, k1), t1, amts_in, typology)
            amts_out = self._split_amounts(float(fee(amts_in.sum())), k2, structuring)
            self._emit(np.repeat(hub, k2), b, t1.max() + self._hop_delay(k2), amts_out, typology)
            members = np.concatenate([a, hub, b])
        elif typology in ("bipartite", "stack"):
            layers = [self._participants(int(rng.integers(3, 6)), taken) for _ in range(2 if typology == "bipartite" else 3)]
            t = t0
            for left, right in zip(layers[:-1], layers[1:], strict=True):
                pairs = [(u, v) for u in left for v in right if rng.random() < 0.6]
                if not pairs:
                    pairs = [(left[0], right[0])]
                u, v = map(np.array, zip(*pairs, strict=True))
                amts = self._split_amounts(total / len(layers), len(u), structuring)
                t = t + rng.uniform(0, 2 * DAY, len(u))
                self._emit(u, v, t, amts, typology)
                t = t.max() + self._hop_delay(1)[0]
            members = np.concatenate(layers)
        elif typology == "layering_chain":
            k = int(rng.integers(4, 10))
            path = self._participants(k, taken)
            amt, t = total / 2, t0
            for i in range(k - 1):
                self._emit(path[i], path[i + 1], t, amt, typology)
                amt, t = float(fee(amt)), t + float(self._hop_delay(1)[0])
            members = path
        else:  # pragma: no cover - guarded by config validation
            raise ValueError(f"Unknown typology {typology}")
        self.scheme_log.append({"typology": typology, "structuring": structuring, "members": members.tolist()})

    def _launder(self) -> None:
        cfg, rng = self.cfg, self.rng
        # Blend-in: launderers favour accounts whose normal turnover can absorb the flows
        # (FATF "use of accounts with commensurate activity"); blend_in=0 picks uniformly.
        self.launder_candidates = np.concatenate([self.individuals, self.companies])
        w = self.spend_scale[self.launder_candidates] ** cfg.blend_in
        self.launder_weights = w / w.sum()
        pool_size = max(5, int(cfg.mule_pool_frac * cfg.n_accounts))
        self.mule_pool = rng.choice(self.launder_candidates, pool_size, replace=False, p=self.launder_weights)
        names = np.array(list(cfg.typology_weights))
        weights = np.array(list(cfg.typology_weights.values()), dtype=float)
        for typology in rng.choice(names, size=cfg.n_schemes, p=weights / weights.sum()):
            self._scheme(str(typology))

    # ------------------------------------------------------------------ assembly
    def run(self) -> TransactionData:
        self._build_population()
        for step in (self._purchases, self._p2p, self._bills, self._payroll, self._b2b,
                     self._large_one_offs, self._reinvestment):
            step()
        n_legit = sum(len(a) for a in self.buf.src)
        self._launder()
        cols = self.buf.concat()
        laundering = (cols["typ"] != "").astype(np.int8)

        # Dedicated shell accounts: strip ordinary activity from a share of laundering accounts.
        bad_accounts = np.unique(np.concatenate([cols["src"][laundering == 1], cols["dst"][laundering == 1]]))
        stripped = bad_accounts[self.rng.random(len(bad_accounts)) > self.cfg.camouflage_prob]
        drop = (laundering == 0) & (np.isin(cols["src"], stripped) | np.isin(cols["dst"], stripped))
        cols = {k: v[~drop] for k, v in cols.items()}
        laundering = laundering[~drop]

        tx = self._to_frame(cols, laundering)
        tx = coerce_transactions(tx)
        accounts = self._accounts_frame(tx)
        data = TransactionData(tx, accounts).validate()
        logger.info(
            "Simulated %d transactions (%d legitimate generated, %d dropped for shell accounts); "
            "%d laundering tx across %d schemes",
            data.n_transactions, n_legit, int(drop.sum()), int(tx["is_laundering"].sum()), len(self.scheme_log),
        )
        return data

    def _to_frame(self, cols: dict[str, np.ndarray], laundering: np.ndarray) -> pd.DataFrame:
        rng = self.rng
        fmt = cols["fmt"]
        cur_paid = self.bank_currency[self.acct_bank[cols["src"]]].copy()
        cur_recv = self.bank_currency[self.acct_bank[cols["dst"]]].copy()
        crypto = fmt == "Bitcoin"
        cur_paid[crypto] = "Bitcoin"
        cur_recv[crypto] = "Bitcoin"
        rate = pd.Series(USD_RATES)
        usd = np.round(cols["usd"], 2)
        spread = np.where(cur_paid != cur_recv, rng.uniform(0.990, 0.998, len(usd)), 1.0)
        paid = usd / rate[cur_paid].to_numpy()
        received = usd * spread / rate[cur_recv].to_numpy()
        start = pd.Timestamp(self.cfg.start_date)
        ts = start + pd.to_timedelta(np.floor(cols["t"] / 60.0) * 60.0, unit="s")
        assert set(np.unique(fmt)).issubset(PAYMENT_FORMATS)
        return pd.DataFrame(
            {
                "timestamp": ts,
                "src": cols["src"],
                "dst": cols["dst"],
                "amount_paid": np.where(crypto, np.round(paid, 8), np.round(paid, 2)),
                "currency_paid": cur_paid,
                "amount_received": np.where(crypto, np.round(received, 8), np.round(received, 2)),
                "currency_received": cur_recv,
                "amount_usd": usd,
                "payment_format": fmt,
                "is_laundering": laundering,
                "typology": cols["typ"],
            }
        ).assign(tx_id=lambda d: np.arange(len(d), dtype=np.int64))

    def _accounts_frame(self, tx: pd.DataFrame) -> pd.DataFrame:
        n = self.cfg.n_accounts
        ids = [f"{b}:{i:09X}" for b, i in zip(self.acct_bank, range(n), strict=True)]
        return pd.DataFrame(
            {
                "account": np.arange(n, dtype=np.int64),
                "account_id": ids,
                "bank": self.acct_bank.astype(np.int64),
                "label": derive_account_labels(tx, n),
                "entity_type": pd.Categorical.from_codes(self.kind, ["individual", "merchant", "company"]),
            }
        )


def simulate(cfg: SimulatorConfig | None = None, seed: int = 0) -> TransactionData:
    return TransactionWorldSimulator(cfg, seed).run()
