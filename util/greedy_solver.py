import random

def to_index(job, operation, job_sequence):
    counter = -1
    index = 0
    for i in job_sequence:
        if i == job:
            counter += 1
        if counter == operation:
            return index
        index += 1
    return None

class GreedyFJSSPSolver:

    def __init__(self, durations, job_sequence):
        self.durations = durations
        self.job_sequence = job_sequence
        self.jobs = []
        for job in job_sequence:
            if job is None:
                continue
            if job not in self.jobs:
                self.jobs.append(job)
        if len(self.jobs) == 0:
            raise ValueError("job_sequence contains no valid job ids")
        self.counts = {job: job_sequence.count(job) for job in self.jobs}

    def determine_next(self, next_operation):
        next_durations = {job: 0 for job in self.jobs}
        min_index = float('inf')
        min_duration = float('inf')
        machine = {job: float('inf') for job in self.jobs}
        min_machine = float('inf')
        for job in self.jobs:
            if next_operation[job] >= self.counts[job]:
                continue
            index = to_index(job, next_operation[job], self.job_sequence)
            if index is None:
                continue
            operation_durations = self.durations[index]
            # for FJSSP, use this, for FJSSP-W, extract workers
            next_durations[job] = float('inf')
            for j in range(len(operation_durations)):
                if operation_durations[j] > 0 and operation_durations[j] < next_durations[job]:
                    next_durations[job] = operation_durations[j]
                    machine[job] = j
                elif operation_durations[j] > 0 and operation_durations[j] == next_durations[job] and random.random() < 0.5:
                    next_durations[job] = operation_durations[j]
                    machine[job] = j
        for job in self.jobs:
            if next_durations[job] > 0:
                if next_durations[job] < min_duration:
                    min_duration = next_durations[job]
                    min_machine = machine[job]
                    min_index = job
                elif next_durations[job] == min_duration and random.random() < 0.5:
                    min_duration = next_durations[job]
                    min_machine = machine[job]
                    min_index = job
        return min_index, min_duration, min_machine
    
    def solve(self):
        next_operation = {job: 0 for job in self.jobs}

        total_operations = sum(self.counts.values())
        sequence = []
        machines = [float('inf')] * total_operations
        for i in range(total_operations):
            index, duration, machine = self.determine_next(next_operation)
            if index == float('inf'):
                break
            op_index = to_index(index, next_operation[index], self.job_sequence)
            if op_index is None:
                break
            machines[op_index] = machine
            next_operation[index] += 1
            sequence.append(index)
        return sequence, machines


class GreedyFJSSPWSolver:

    def __init__(self, durations, job_sequence):
        self.durations = durations
        self.job_sequence = job_sequence
        self.jobs = []
        for job in job_sequence:
            if job is None:
                continue
            if job not in self.jobs:
                self.jobs.append(job)
        if len(self.jobs) == 0:
            raise ValueError("job_sequence contains no valid job ids")
        self.counts = {job: job_sequence.count(job) for job in self.jobs}

    def determine_next(self, next_operation):
        next_durations = {job: 0 for job in self.jobs}
        machine = {job: float('inf') for job in self.jobs}
        worker = {job: float('inf') for job in self.jobs}
        min_index = float('inf')
        min_duration = float('inf')

        for job in self.jobs:
            if next_operation[job] >= self.counts[job]:
                continue
            index = to_index(job, next_operation[job], self.job_sequence)
            if index is None:
                continue
            operation_durations = self.durations[index]
            
            next_durations[job] = float('inf')
            for j in range(len(operation_durations)):
                for k in range(len(operation_durations[j])):
                    value = operation_durations[j][k]
                    if value > 0 and value < next_durations[job]:
                        next_durations[job] = value
                        machine[job] = j
                        worker[job] = k
                    elif value > 0 and value == next_durations[job] and random.random() < 0.5:
                        next_durations[job] = value
                        machine[job] = j
                        worker[job] = k
        for job in self.jobs:
            if next_durations[job] > 0:
                if next_durations[job] < min_duration:
                    min_duration = next_durations[job]
                    min_index = job
                elif next_durations[job] == min_duration and random.random() < 0.5:
                    min_duration = next_durations[job]
                    min_index = job
        if min_index == float('inf'):
            return min_index, min_duration, float('inf'), float('inf')
        return min_index, min_duration, machine[min_index], worker[min_index]
    
    def solve(self):
        next_operation = {job: 0 for job in self.jobs}

        total_operations = sum(self.counts.values())
        sequence = []
        machines = [float('inf')] * total_operations
        workers = [float('inf')] * total_operations
        for i in range(total_operations):
            index, duration, machine, worker = self.determine_next(next_operation)
            if index == float('inf'):
                break
            op_index = to_index(index, next_operation[index], self.job_sequence)
            if op_index is None:
                break
            machines[op_index] = machine
            workers[op_index] = worker
            sequence.append(index)
            next_operation[index] += 1
        return sequence, machines, workers