"""Quickest detection of false-data-injection attacks: exact Bayes-optimal
detectors by dynamic programming, classical baselines, and Q-learning agents.

Modules
-------
plant   : 2-D linear-Gaussian plant, steady-state Kalman filter, attack model.
bayes   : exact dynamic programs for Shiryaev's problem (known magnitude,
          1-D belief) and for an unknown magnitude (2-D belief).
detect  : detection statistics (Shiryaev, CUSUM, Shiryaev-Roberts, GLR,
          chi-square, EWMA) and vectorised stopping-time / cost evaluation.
rl      : tabular Q-learning on discretised statistics.
common  : episode simulation, paths and json helpers.
"""
