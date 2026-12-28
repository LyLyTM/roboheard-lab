"""Benchmark tables for roboheard-lab (exact fractions, stdlib only).

Run: python3 benchmarks/run_benchmarks.py
"""

import os
import sys
from fractions import Fraction as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from roboheard_lab.core import (  # noqa: E402
    aec_floor,
    array_noise_variance,
    attributed_error,
    attribution_accuracy,
    audio_error,
    expected_extra_speakers,
    fov_coverage,
    fusion_census,
    fusion_error,
    fusion_gain,
    hours_per_participant,
    latency_budget_frontier,
    occlusion_breakeven,
    overlap_probability,
    overlap_with_robot,
    session_minutes,
    speech_time_overlap_share,
    streaming_error,
    streaming_latency,
    visible_probability,
)

BASE = dict(k=3, p=F(1, 4), q=F(1, 5), e0=F(1, 10), a=F(1, 5), b=F(3, 10))


def pct(x):
    return f"{float(x) * 100:6.2f}%"


print("== 1. Overlap grows fast with speaker count (p=1/4 each) ==")
print(" K   P(>=2 active)  share of speech time overlapped  E[extra]")
for k in range(2, 7):
    print(f" {k}   {pct(overlap_probability(k, F(1, 4)))}        "
          f"{pct(speech_time_overlap_share(k, F(1, 4)))}"
          f"                    {expected_extra_speakers(k, F(1, 4))}")

print("\n== 2. The robot's own voice is another overlapping source ==")
for q in (F(0), F(1, 10), F(1, 5), F(2, 5)):
    print(f" q={q}: P(>=2 sources incl. robot) = "
          f"{pct(overlap_with_robot(3, F(1, 4), q))}")

print("\n== 3. Audio-only error and the perfect-AEC floor ==")
print(f" audio error (K=3,p=1/4,q=1/5): {audio_error(**BASE)} "
      f"= {pct(audio_error(**BASE))}")
print(f" perfect AEC floor (r=0):       "
      f"{aec_floor(3, F(1, 4), F(1, 5), F(1, 10), F(1, 5), F(3, 10))} "
      f"= {pct(aec_floor(3, F(1, 4), F(1, 5), F(1, 10), F(1, 5), F(3, 10)))}"
      "  (human-human overlap untouched)")
print(f" + motion noise half the time:  "
      f"{pct(audio_error(f=F(1, 2), m=F(1, 10), **BASE))}")

print("\n== 4. Visual fusion vs occlusion (g=3/4, c=1/10) ==")
for o in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
    print(f" o={o}: fusion error {pct(fusion_error(g=F(3, 4), o=o, c=F(1, 10), **BASE))}"
          f"  gain {float(fusion_gain(3, F(1, 4), F(1, 5), F(3, 4), o, F(1, 10))) * 100:+.2f} pts")
o_star = occlusion_breakeven(3, F(1, 4), F(1, 5), F(3, 4), F(1, 10))
print(f" breakeven occlusion o* = {o_star} = {pct(o_star)}")

print("\n== 5. Six-microphone array: correlation is the floor ==")
for rho in (F(0), F(1, 5), F(1, 2), F(1)):
    print(f" rho={rho}: noise variance of mean = "
          f"{array_noise_variance(6, rho)} = {float(array_noise_variance(6, rho)):.3f}")
print(f" 600 mics at rho=1/5 still > 1/5: "
      f"{float(array_noise_variance(600, F(1, 5))):.4f}")

print("\n== 6. Six cameras: common-mode occlusion caps visibility ==")
for n in (1, 2, 3, 6):
    print(f" n={n}: P(visible|o=1/2) = {pct(visible_probability(n, F(1, 2)))}"
          f"   with common-mode rho=1/4: "
          f"{pct(visible_probability(n, F(1, 2), rho=F(1, 4)))}")
for d in (30, 45, 60, 90):
    print(f" 6 cameras x {d} deg FOV cover {pct(fov_coverage(6, d))} of circle")

print("\n== 7. Attribution: who spoke is half the metric ==")
for k in (2, 3, 4, 6):
    acc = attribution_accuracy(k, F(1, 4))
    print(f" K={k}: attribution acc {acc} = {pct(acc)}, "
          f"attributed error at CER=1/5: "
          f"{pct(attributed_error(F(1, 5), acc, F(1, 2)))}")
print(f" perfect transcript, coin-flip attribution: "
      f"{pct(attributed_error(F(0), F(1, 2), F(1, 2)))}")

print("\n== 8. Streaming: lookahead buys accuracy 1-for-1 in latency ==")
for la in (F(0), F(1, 2), F(1), F(2), F(4)):
    print(f" lookahead={la}s: error {pct(streaming_error(F(3, 10), F(1), la, F(1, 5)))}"
          f"  latency {float(streaming_latency(F(1), la, F(1, 5))):.1f}s")

print("\n== 9. Latency-budget frontier (chunk=1s, compute=1/5s) ==")
for budget, la, err in latency_budget_frontier(
        F(3, 10), F(1), F(1, 5), F(1, 5), [F(6, 5), F(2), F(3), F(5)]):
    print(f" budget={float(budget):.1f}s lookahead={float(la):.1f}s "
          f"best error {pct(err)}")

print("\n== 10. Census + dataset scale ==")
wins, ties, losses = fusion_census(
    3, [F(1, 10), F(1, 5), F(1, 4), F(1, 3), F(1, 2)],
    [F(0), F(1, 4), F(1, 2), F(3, 4), F(1)], F(1, 5), F(3, 4), F(1, 10))
print(f" fusion census (p x o grid, K=3): {wins} wins / {ties} ties / "
      f"{losses} losses of 25")
print(f" RoboHEARD scale: 62.75h / 314 sessions = "
      f"{float(session_minutes(F(251, 4), 314)):.2f} min/session; "
      f"{float(hours_per_participant(F(251, 4), 91)):.3f} h/participant")
