import csv
from pathlib import Path
from .benchmark_parser import BenchmarkParser, WorkerBenchmarkParser

def filter(data, bounds : dict[str, tuple[float,float]]) -> list[str]:
    header = data[0]
    data = data[1:]
    count = dict()
    for bound in bounds:
        index = header.index(bound)
        lb = bounds[bound][0]
        ub = bounds[bound][1]
        for instance in data:
            if float(instance[index]) >= lb and float(instance[index]) <= ub:
                if instance[0] not in count:
                    count[instance[0]] = 0
                count[instance[0]] += 1
    result = [instance for instance in count if count[instance] == len(bounds)] 
    return result

def _load(path : str, bounds : dict[str, tuple[float,float]], worker : bool = False) -> dict:
    if path and Path(path).exists():
        data = []
        with open(path, 'r', newline='') as f:
            reader = csv.reader(f)
            for row in reader:
                data.append(row)
        selected_instances = filter(data, bounds)
    else:
        if worker:
            selected_instances = [p.stem for p in Path('instances/fjssp-w').glob('*.fjs')]
        else:
            selected_instances = [p.stem for p in Path('instances/fjssp').glob('*.fjs')]
    result = dict()
    for instance in selected_instances:
        if worker:
            parser = WorkerBenchmarkParser()
            instance_path = f'instances/fjssp-w/{instance}.fjs'
        else:
            parser = BenchmarkParser()
            instance_path = f'instances/fjssp/{instance}.fjs'
        encoding = parser.parse_benchmark(instance_path)
        result[instance] = encoding
    return result


def load_fjssp_w(bounds: dict[str, tuple[float, float]] | None = None) -> dict:
    if bounds is None:
        bounds = {}
    fjssp_w = 'instances/InstanceData/FJSSP-W/data.csv'
    return _load(fjssp_w, bounds, True)


def load_fjssp(bounds: dict[str, tuple[float, float]] | None = None) -> dict:
    if bounds is None:
        bounds = {}
    fjssp = 'instances/InstanceData/FJSSP/data.csv'
    return _load(fjssp, bounds)