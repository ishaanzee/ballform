"""Which device Core ML would run each op on.  plan.py model.mlpackage [NE|ALL|GPU]"""
import sys, collections, warnings
warnings.filterwarnings("ignore")
import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan

def main():
    path, units = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "NE")
    cu = {"NE": ct.ComputeUnit.CPU_AND_NE, "ALL": ct.ComputeUnit.ALL, "GPU": ct.ComputeUnit.CPU_AND_GPU}[units]
    keep = ct.models.MLModel(path, compute_units=cu); compiled = keep.get_compiled_model_path()
    plan = MLComputePlan.load_from_path(compiled, compute_units=cu)
    fn = plan.model_structure.program.functions["main"]
    by, cost, runs, last = collections.Counter(), collections.Counter(), 0, None
    for op in fn.block.operations:
        if op.operator_name == "const":
            continue
        use = plan.get_compute_device_usage_for_mlprogram_operation(op)
        dev = type(use.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "") if use else "none"
        by[(dev, op.operator_name)] += 1
        c = plan.get_estimated_cost_for_mlprogram_operation(op)
        cost[dev] += c.weight if c else 0
        if dev != last:
            runs += 1; last = dev
    devs = collections.Counter()
    for (dev, _), n in by.items():
        devs[dev] += n
    print(path, units, "ops by device:", dict(devs), "cost share:", {k: round(v, 3) for k, v in cost.items()}, "device switches:", runs - 1)
    for dev in devs:
        if dev != "NeuralEngine":
            print("  ", dev, sorted(((n, o) for (d, o), n in by.items() if d == dev), reverse=True))

if __name__ == "__main__":
    main()
