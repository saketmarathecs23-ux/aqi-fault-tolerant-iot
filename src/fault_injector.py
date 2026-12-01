"""Fault injector: corrupts a stream of sensor messages the way real IoT sensors fail.

`rate` is the share of messages that START a fault event; each event picks one fault type at random
(uniformly among `kinds`). Everything is driven by a seeded random generator, so a run is reproducible.

  dropout    message is never sent (network or power loss)
  stuck      sensor freezes: this and the next 2 messages repeat the previous reading's values
  spike      AQI multiplied by a random factor of 3-8 (interference / bad calibration)
  delay      message arrives 1-3 messages late, so out of order (network latency)
  duplicate  message is sent twice (retransmission)
  noise      (opt-in) excess noise: for `noise_len` readings the value is multiplied by 1 + N(0, noise_sd)
  drift      (opt-in) calibration drift: for `drift_len` readings the value carries a bias that grows by
             `drift_rate` of the true value per reading
noise and drift follow the sensor-fault taxonomy of Ni et al., ACM Trans. Sensor Networks 2009 (excess noise,
calibration offset/drift). They are NOT in the default KINDS, so every earlier result is unchanged.

Spike size, the field(s) a spike can hit and the stuck length are settings, so the severity
experiment can make faults milder or harsher. `log` records every injected fault as
(date, kind, field), the ground truth for measuring how many faults the edge node detects.

Used by SensorReplay: SensorReplay(rows, injector=FaultInjector(0.1, seed=1)).
"""
import random
from collections import Counter

KINDS = ["dropout", "stuck", "spike", "delay", "duplicate"]
STUCK_LEN = 3
SPIKE_RANGE = (3.0, 8.0)
DELAY_RANGE = (1, 3)
VALUE_FIELDS = ["AQI", "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3"]


class FaultInjector:
    def __init__(self, rate, seed=0, kinds=KINDS, spike_range=SPIKE_RANGE, spike_fields=("AQI",),
                 stuck_len=STUCK_LEN, noise_sd=0.2, noise_len=7, noise_fields=("AQI",),
                 drift_rate=0.05, drift_len=14, drift_fields=("AQI",)):
        self.rate, self.seed, self.kinds = rate, seed, list(kinds)
        self.spike_range, self.spike_fields, self.stuck_len = spike_range, list(spike_fields), stuck_len
        self.noise_sd, self.noise_len, self.noise_fields = noise_sd, noise_len, list(noise_fields)
        self.drift_rate, self.drift_len, self.drift_fields = drift_rate, drift_len, list(drift_fields)
        self.stats = Counter()
        self.log = []                # (date, kind, field) for every message a fault changed

    def _episode_step(self, msg, episode, rng):
        """Corrupt `msg` according to a running noise / drift episode [kind, readings done so far, total]."""
        kind, done, _ = episode
        if kind == "noise":
            for f in self.noise_fields:
                if msg.get(f) is not None:
                    msg[f] = max(0.0, msg[f] * (1 + rng.gauss(0, self.noise_sd)))
                    self.log.append((msg["date"], "noise", f))
        else:                                                    # drift: the bias grows every reading
            for f in self.drift_fields:
                if msg.get(f) is not None:
                    msg[f] = msg[f] * (1 + self.drift_rate * (done + 1))
                    self.log.append((msg["date"], "drift", f))
        episode[1] += 1

    def apply(self, stream):
        """Yield the corrupted version of `stream` (an iterator of message dicts)."""
        rng = random.Random(self.seed)
        held = []                    # [messages left to wait, message] for delayed messages
        last_true = None             # previous reading as the sensor really measured it
        stuck_left, stuck_vals = 0, None
        episode = None               # running noise / drift episode: [kind, readings done, total readings]

        for original in stream:
            msg = dict(original)
            to_send, new_hold = [msg], None

            if stuck_left > 0:                                   # a frozen sensor keeps repeating itself
                msg.update(stuck_vals)
                stuck_left -= 1
                self.stats["stuck_messages"] += 1
                self.log.append((msg["date"], "stuck", "AQI"))
            elif episode is not None:                            # a noise / drift episode is under way
                self._episode_step(msg, episode, rng)
                if episode[1] >= episode[2]:
                    episode = None
            elif rng.random() < self.rate:
                kind = rng.choice(self.kinds)
                self.stats[kind] += 1
                if kind in ("noise", "drift"):
                    episode = [kind, 0, self.noise_len if kind == "noise" else self.drift_len]
                    self._episode_step(msg, episode, rng)
                    if episode[1] >= episode[2]:
                        episode = None
                elif kind == "dropout":
                    to_send = []
                    self.log.append((msg["date"], "dropout", None))
                elif kind == "stuck" and last_true is not None:
                    stuck_vals = {f: last_true[f] for f in VALUE_FIELDS}
                    msg.update(stuck_vals)
                    stuck_left = self.stuck_len - 1
                    self.log.append((msg["date"], "stuck", "AQI"))
                elif kind == "spike":
                    # Only draw a field when there is a choice, so the default (AQI only) keeps
                    # exactly the same random sequence as before.
                    field = rng.choice(self.spike_fields) if len(self.spike_fields) > 1 else self.spike_fields[0]
                    if msg.get(field) is not None:
                        msg[field] = msg[field] * rng.uniform(*self.spike_range)
                        self.log.append((msg["date"], "spike", field))
                elif kind == "delay":
                    new_hold = [rng.randint(*DELAY_RANGE), msg]
                    to_send = []
                    self.log.append((msg["date"], "delay", None))
                elif kind == "duplicate":
                    to_send = [msg, dict(msg)]
                    self.log.append((msg["date"], "duplicate", None))
            last_true = original

            yield from to_send
            still_held = []                                      # age earlier delayed messages
            for h in held:
                h[0] -= 1
                if h[0] <= 0:
                    yield h[1]
                else:
                    still_held.append(h)
            held = still_held
            if new_hold:
                held.append(new_hold)

        for _, m in held:                                        # deliver anything still waiting at the end
            yield m
