"""python run_reading.py   How long reading and shrinking the photos takes, on 2 cores: part of DASH's time in run_openmvg.py, not of OpenMVG's at 1600 pixels and half size."""
from run_openmvg import *
from concurrent.futures import ProcessPoolExecutor
def f(a): core.read_gray(PHOTOS / a[0], a[1])
if __name__ == "__main__":
    [(PHOTOS / p).read_bytes() for p in names]
    for size in (1600, 2736):
        t = time.time()
        with ProcessPoolExecutor(2) as e: list(e.map(f, [(p, size) for p in names]))
        log(kind="time", what=f"reading and shrinking to {size}", seconds=round(time.time() - t, 1))
