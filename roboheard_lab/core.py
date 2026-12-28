"""Exact-rational toy model of multi-speaker audio-visual speech
recognition on a mobile service robot: overlapping speech, the robot's
own acoustic echo, motion noise, visual occlusion, microphone-array /
camera-array redundancy, and the offline-vs-streaming latency budget.

Inspired only by the abstract of arXiv:2612.40614 (RoboHEARD).  This lab
does not reproduce the dataset, baselines or measurements of the paper;
it formalises the surrounding mechanisms with exact ``Fraction``
arithmetic so every claim can be checked to the last digit.

Frame-level model
-----------------
Each of ``K`` human speakers is active in a frame independently with
probability ``p``; the robot itself speaks (echo source) with
probability ``q``.  An audio-only recogniser has a base error ``e0``
(single clean speaker), an overlap penalty ``a`` per extra simultaneous
human speaker and an echo penalty ``b`` while the robot speaks.
Visual (lip/face) fusion removes a fraction ``g`` of the overlap
penalty when the target face is visible, which happens with probability
``1 - o`` (``o`` = occlusion); a mis-fused occluded frame instead adds
a confusion penalty ``c``.  Acoustic echo cancellation (AEC) scales
the echo penalty by a residual factor ``r``.  Motion noise adds ``m``
while the robot moves (fraction ``f`` of frames).
"""

from fractions import Fraction
from math import comb

F = Fraction


def _prob(x, name):
    x = F(x)
    if not 0 <= x <= 1:
        raise ValueError(f"{name} must be a probability, got {x}")
    return x


# ---------------------------------------------------------------- overlap

def active_distribution(k, p):
    """P(exactly j of k speakers active), j = 0..k, exact binomial."""
    p = _prob(p, "p")
    return [F(comb(k, j)) * p ** j * (1 - p) ** (k - j) for j in range(k + 1)]


def overlap_probability(k, p):
    """P(at least two humans speak at once)."""
    dist = active_distribution(k, p)
    return 1 - dist[0] - dist[1]


def speech_time_overlap_share(k, p):
    """Share of human speech time that is overlapped.

    Conditioned on at least one speaker being active, the fraction of
    frames with >= 2 active.  This is the quantity datasets report as
    "overlap rate of speech time", and it is much larger than the
    unconditional frame share.
    """
    dist = active_distribution(k, p)
    return (1 - dist[0] - dist[1]) / (1 - dist[0])


def expected_extra_speakers(k, p):
    """E[max(active - 1, 0)] -- mean number of interfering speakers."""
    dist = active_distribution(k, p)
    return sum(F(j - 1) * dist[j] for j in range(2, k + 1))


def overlap_with_robot(k, p, q):
    """P(frame has >= 2 sources counting the robot's own voice)."""
    q = _prob(q, "q")
    dist = active_distribution(k, p)
    # robot silent: need >=2 humans; robot speaking: need >=1 human
    return (1 - q) * (1 - dist[0] - dist[1]) + q * (1 - dist[0])


# ------------------------------------------------------------------ error

def audio_error(k, p, q, e0, a, b, r=F(1), f=F(0), m=F(0)):
    """Expected audio-only error per speech frame (conditioned on at
    least one human active).

    e0 base, a per extra speaker, b echo penalty scaled by AEC
    residual r, motion noise m on fraction f of frames.
    """
    q = _prob(q, "q")
    dist = active_distribution(k, p)
    speech = 1 - dist[0]
    extra = expected_extra_speakers(k, p) / speech
    return F(e0) + F(a) * extra + F(b) * F(r) * q + F(m) * _prob(f, "f")


def fusion_error(k, p, q, e0, a, b, g, o, c, r=F(1), f=F(0), m=F(0)):
    """Audio-visual fusion error.

    Visible face (prob 1-o): fraction g of the overlap penalty is
    removed.  Occluded (prob o): fusion adds confusion penalty c
    (wrong lips attached to the audio) and removes nothing.
    """
    o = _prob(o, "o")
    dist = active_distribution(k, p)
    speech = 1 - dist[0]
    extra = expected_extra_speakers(k, p) / speech
    overlap_term = F(a) * extra * (1 - F(g) * (1 - o))
    return (F(e0) + overlap_term + F(b) * F(r) * q
            + F(m) * _prob(f, "f") + F(c) * o)


def fusion_gain(k, p, a, g, o, c):
    """Audio error minus fusion error; positive means fusion helps.

    gain = a * E[extra|speech] * g * (1-o) - c * o, linear in o.
    """
    o = _prob(o, "o")
    dist = active_distribution(k, p)
    extra = expected_extra_speakers(k, p) / (1 - dist[0])
    return F(a) * extra * F(g) * (1 - o) - F(c) * o


def occlusion_breakeven(k, p, a, g, c):
    """Occlusion rate o* where fusion stops helping: gain(o*) = 0."""
    dist = active_distribution(k, p)
    extra = expected_extra_speakers(k, p) / (1 - dist[0])
    head = F(a) * extra * F(g)
    return head / (head + F(c))


def aec_floor(k, p, q, e0, a, b):
    """Error remaining with perfect AEC (r=0): human-human overlap is
    untouched, so cancelling the robot's own echo has a hard floor."""
    return audio_error(k, p, q, e0, a, b, r=F(0))


# ------------------------------------------------------------- arrays

def array_noise_variance(n, rho):
    """Variance of the mean of n sensors with unit variance and common
    pairwise correlation rho: (1 + (n-1) rho) / n.

    Independent noise (rho=0) averages down as 1/n; perfectly
    correlated noise (rho=1, e.g. the robot's own echo picked up
    identically) does not average down at all.
    """
    rho = _prob(rho, "rho")
    return (1 + (n - 1) * rho) / n


def visible_probability(n_cameras, o, rho=F(0)):
    """P(at least one of n cameras sees the face).

    With probability rho the occlusion is common-mode (speaker turned
    away from the robot: every camera occluded together); otherwise
    cameras occlude independently with rate o each.
    """
    o = _prob(o, "o")
    rho = _prob(rho, "rho")
    return (1 - rho) * (1 - o ** n_cameras)


def fov_coverage(n_cameras, fov_degrees):
    """Fraction of the full circle covered by n evenly spaced cameras
    each with the given field of view (capped at 1)."""
    return min(F(1), F(n_cameras) * F(fov_degrees) / 360)


# ------------------------------------------------------- attribution

def attributed_error(cer, attribution_accuracy, penalty):
    """tcpCER-style error: transcript error plus a penalty on the
    fraction of utterances attributed to the wrong speaker / time.
    Perfect transcripts with coin-flip attribution still score badly.
    """
    acc = _prob(attribution_accuracy, "attribution_accuracy")
    return F(cer) + F(penalty) * (1 - acc)


def attribution_accuracy(k, s):
    """P(correct speaker) when the true speaker scores 1 and each of
    the k-1 others independently out-scores them with prob s
    (soft assignment normalised): 1 / (1 + (k-1) s) is the expected
    posterior mass on the true speaker in this toy model."""
    s = _prob(s, "s")
    return 1 / (1 + (k - 1) * s)


# ------------------------------------------------------------ streaming

def streaming_error(e_offline, chunk, lookahead, decay):
    """Toy streaming error: offline error plus a context deficit that
    decays with lookahead; smaller chunks force earlier decisions.

    deficit = decay * chunk / (chunk + lookahead)
    """
    chunk, lookahead = F(chunk), F(lookahead)
    return F(e_offline) + F(decay) * chunk / (chunk + lookahead)


def streaming_latency(chunk, lookahead, compute):
    """End-to-end latency = chunk accumulation + lookahead wait +
    compute.  Every second of lookahead bought for accuracy is paid
    for one-for-one in latency."""
    return F(chunk) + F(lookahead) + F(compute)


def latency_budget_frontier(e_offline, chunk, decay, compute, budgets):
    """For each latency budget, the best (smallest) streaming error
    achievable by spending the whole budget on lookahead."""
    out = []
    for budget in budgets:
        lookahead = max(F(0), F(budget) - F(chunk) - F(compute))
        out.append((F(budget), lookahead,
                    streaming_error(e_offline, chunk, lookahead, decay)))
    return out


# -------------------------------------------------------------- census

def fusion_census(k, ps, os_, a, g, c):
    """Count grid cells where fusion helps / ties / hurts."""
    wins = ties = losses = 0
    for p in ps:
        for o in os_:
            gain = fusion_gain(k, p, a, g, o, c)
            if gain > 0:
                wins += 1
            elif gain == 0:
                ties += 1
            else:
                losses += 1
    return wins, ties, losses


# ---------------------------------------------------------- dataset scale

def session_minutes(total_hours, sessions):
    """Mean session length in minutes, exact."""
    return F(total_hours) * 60 / sessions


def hours_per_participant(total_hours, participants):
    return F(total_hours) / participants
