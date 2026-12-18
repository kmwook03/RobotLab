"""Diagnostic only. No command, observation, transition or task judge changes."""


class Attempts:
    def __init__(self):
        self.closed = self.lift = self.near = self.low = self.opened = False
        self.nclose = self.pick = self.regrip = self.release = self.dips = (
            self.entries
        ) = self.retouch = 0
        self.high = self.raise_count = self.open_count = self.touch_count = 0
        self.first_open_mm = None
        self.events = []

    def step(
        self, t, close, lifted, grasped, released, contact, h, mm, low_tip, high_tip
    ):
        def event(name):
            if len(self.events) < 36:
                self.events.append([round(float(t), 3), name, round(float(mm), 2)])

        if not self.lift:
            if low_tip and not self.near:
                self.near = True
                self.entries += 1
                event("approach")
            self.high = self.high + 1 if self.near and high_tip else 0
            if self.high >= 2:
                self.near = False
                self.high = 0
        if close and not self.closed:
            self.nclose += 1
            if not self.lift:
                self.pick += 1
                event("close")
            else:
                self.regrip += 1
                event("reclose")
        if lifted and not self.lift:
            event("lift")
            self.lift = True
        if self.lift:
            if self.closed and not close:
                self.release += 1
                event("open")
                if self.first_open_mm is None:
                    self.first_open_mm = float(mm)
            if mm <= 35 and h <= 4 and not self.low:
                self.low = True
                self.dips += 1
                event("near_floor")
            self.raise_count = (
                self.raise_count + 1
                if self.low and h >= 10 and close and grasped
                else 0
            )
            if self.raise_count >= 2:
                self.low = False
                self.raise_count = 0
                event("relift")
            self.open_count = self.open_count + 1 if released else 0
            if self.open_count >= 2:
                self.opened = True
            self.touch_count = self.touch_count + 1 if self.opened and contact else 0
            if self.touch_count >= 2:
                self.retouch += 1
                self.opened = False
                self.touch_count = 0
                event("retouch")
        self.closed = close

    def result(self, win, first):
        pick_retry = max(0, self.pick - 1, self.entries - 1)
        place_retry = max(0, self.regrip, self.release - 1, self.dips - 1, self.retouch)
        pick_once = bool(first and self.pick == 1 and not pick_retry)
        place_once = bool(win and self.release == 1 and not place_retry)
        return dict(
            close_commands=self.nclose,
            approaches=self.entries,
            pick_closes=self.pick,
            regrips=self.regrip,
            releases=self.release,
            low_entries=self.dips,
            retouches=self.retouch,
            pick_retry=pick_retry,
            place_retry=place_retry,
            first_open_mm=self.first_open_mm,
            pick_once=pick_once,
            place_once=place_once,
            one_pass=bool(pick_once and place_once),
            events=self.events,
        )


def extra(r):
    # Never favor giving up over recovery. Rewards for economy apply only on success.
    if not r["win"]:
        return 0.0
    return (
        32.0 * r["one_pass"]
        + 8.0 * r["pick_once"]
        + 10.0 * r["place_once"]
        - min(18.0, 6.0 * (r["pick_retry"] + r["place_retry"]))
        - min(5.0, max(0.0, r["seconds"] - 6.0) * 0.7)
    )


def totals(rows):
    return dict(
        protocol=2,
        **{
            k: sum(int(x[k]) for x in rows)
            for k in (
                "one_pass",
                "pick_once",
                "place_once",
                "pick_retry",
                "place_retry",
                "regrips",
                "retouches",
            )
        },
        pick_retry_episodes=sum(x["pick_retry"] > 0 for x in rows),
        place_retry_episodes=sum(x["place_retry"] > 0 for x in rows),
    )
