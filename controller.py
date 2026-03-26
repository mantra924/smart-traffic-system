def calculate_signal_time(vehicle_count):
    base_time = 10

    if vehicle_count <= 5:
        return base_time
    elif vehicle_count <= 15:
        return base_time + 5
    elif vehicle_count <= 30:
        return base_time + 10
    else:
        return base_time + 20


def select_lane(traffic_data):
    # Choose lane with maximum vehicles
    return max(traffic_data, key=traffic_data.get)