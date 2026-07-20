from src.alarm import start_alarm, stop_alarm
import time

print("Starting alarm...")
start_alarm()

time.sleep(5)

print("Stopping alarm...")
stop_alarm()