"""Single source of truth for gain-staging defaults.

These values are referenced from the assembler, the gain utilities, and the
``dj-mix assemble``/``master`` CLI argument defaults so they cannot drift
apart. See AGENTS.md "Gain Staging and Assembly" for the rules they encode.
"""
from __future__ import annotations

# --- Assembly layer (dj-mix assemble) -----------------------------------
# Fixed scalar headroom applied to the whole mix. Never a limiter.
HEADROOM_DB: float = -2.5
# Energy-arc rider: target bar-level RMS and its bounded boost/cut range.
ARC_TARGET_DB: float = -18.0
ARC_MAX_BOOST_DB: float = 6.0
ARC_MAX_CUT_DB: float = 9.0

# --- Mastering layer (dj-mix master) ------------------------------------
MASTER_TARGET_LUFS: float = -11.0   # lossless self-distribution reference
MASTER_PEAK_CEILING_DB: float = -0.5
