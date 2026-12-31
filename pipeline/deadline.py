from datetime import datetime, time
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")


def now():
    return datetime.now(IST)


class Cutoff(TimeoutError):
    pass


class Deadline:
    def __init__(self, clock="07:00", *, current=now, nightly=True):
        self.current = current
        start = current().astimezone(IST)
        end = datetime.strptime(clock, "%H:%M").time()
        if nightly and end > time(7):
            raise ValueError("Nightly cutoff cannot exceed 07:00 IST")
        self.target = datetime.combine(start.date(), end, IST)
        self.nightly = nightly

    def remaining(self):
        current = self.current().astimezone(IST)
        seconds = (self.target - current).total_seconds()
        if seconds <= 0:
            raise Cutoff("IST deadline reached")
        if self.nightly and current.hour < 2:
            raise RuntimeError("Nightly window opens at 02:00 IST")
        return seconds
