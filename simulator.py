import random

def simulate_traffic():
    return {
        "North": random.randint(0, 40),
        "South": random.randint(0, 40),
        "East": random.randint(0, 40),
        "West": random.randint(0, 40)
    }