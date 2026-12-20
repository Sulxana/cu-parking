"""AI direction 3 — Uncertainty: probabilities from a driver's history.

1. Reliability (Bayesian estimation, Beta-Bernoulli).
   Before we know a driver, we assume most drivers come: prior Beta(4, 1).
   Each arrival is a success, each expired booking (no-show) a failure.
   Posterior mean  P(show) = (4 + shows) / (5 + shows + no_shows).
   The same is done for "on time" (within 5 minutes of the promised time).

2. No-show probability of an active booking (Bayes' rule).
   p0 = 1 - P(show) is the prior that this driver will not come.
   If they will come, the chance that they have NOT arrived yet after t
   minutes is S(t) = 1 - F(t), where F is the arrival-time distribution
   (centred on the promised time, or on 20 minutes if none was given).
       P(no-show | not arrived yet) = p0 / (p0 + (1 - p0) * S(t))
   The longer a driver is late, the higher this probability becomes.

3. Camera uncertainty is handled in knowledge.py: below 80% confidence,
   security must confirm the plate.
"""
import math

PRIOR_SHOW = (4.0, 1.0)
PRIOR_ONTIME = (3.0, 1.0)
ON_TIME_MIN = 5
DEFAULT_ETA = 20     # minutes, when the driver gave no arrival time
SPREAD = 6.0         # minutes: how widely real arrivals scatter around the expected time


def reliability(history):
    """history: past bookings of one driver (dicts with status, eta_at, arrived_at)."""
    shows = sum(1 for b in history if b["arrived_at"])
    no_shows = sum(1 for b in history if b["status"] == "expired")
    with_eta = [b for b in history if b["arrived_at"] and b["eta_at"]]
    on_time = sum(1 for b in with_eta if (b["arrived_at"] - b["eta_at"]) / 60 <= ON_TIME_MIN)
    late = len(with_eta) - on_time
    a, b = PRIOR_SHOW
    p_show = (a + shows) / (a + b + shows + no_shows)
    a2, b2 = PRIOR_ONTIME
    p_on_time = (a2 + on_time) / (a2 + b2 + on_time + late)
    score = round(100 * (0.7 * p_show + 0.3 * p_on_time))
    return {"p_show": p_show, "p_on_time": p_on_time, "score": score,
            "shows": shows, "no_shows": no_shows, "late": late}


def arrival_cdf(minutes, eta_minutes):
    """F(t): probability that a driver who will come has arrived by minute t (logistic)."""
    centre = eta_minutes if eta_minutes is not None else DEFAULT_ETA
    return 1 / (1 + math.exp(-(minutes - centre) / SPREAD))


def no_show_probability(p_show, minutes_since_booking, eta_minutes):
    p0 = 1 - p_show
    not_yet = 1 - arrival_cdf(minutes_since_booking, eta_minutes)
    return p0 / (p0 + (1 - p0) * not_yet)
