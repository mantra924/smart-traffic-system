import time

def countdown(seconds):
    for i in range(seconds, 0, -1):
        print(f"Time Left: {i} sec", end="\r")
        time.sleep(1)