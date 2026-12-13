
import os
import sys
import time
import traceback
from datetime import datetime

def log(message):
    with open(r"D:\temp\python_diagnose.log", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now()} PID={os.getpid()} {message}\n")
        f.flush()

def exception_hook(exc_type, exc_value, exc_tb):
    log("UNCAUGHT EXCEPTION")
    with open(r"D:\temp\python_diagnose.log", "a", encoding="utf-8") as f:
        traceback.print_exception(exc_type, exc_value, exc_tb, file=f)
        f.flush()

sys.excepthook = exception_hook

log("START")
log(f"Python: {sys.executable}")
log(f"Version: {sys.version}")

try:
    for i in range(1, 121):
        time.sleep(1)
        log(f"ALIVE {i}")

    log("END")

except BaseException:
    log("CAUGHT EXCEPTION")
    log(traceback.format_exc())
    raise

finally:
    log("FINALLY EXECUTED")
