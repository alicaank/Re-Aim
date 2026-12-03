# Motion gain compensation

The native adapters use `ProjectedGainFloor` from `gain_rule.py`. It accumulates translation and rotation projected along the commanded motion since the start of the video and bounds each gain below by one.
