def calculate_latency(start, end):
    return (end - start) * 1000

def calculate_throughput(num_runs, total_time):
    return num_runs / total_time