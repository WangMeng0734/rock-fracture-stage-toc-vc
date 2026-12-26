import config
import sys
import time

STEPS = {
    "1": "main1_data_audit_and_plots",
    "2": "main2_scaling_and_bounds",
    "3": "main3_ensemble_and_stats",
    "4": "main4_toc_vs_optimizers",
    "5": "main5_opening_validation",
    "5b": "main5b_precursor_comparison",
    "6": "main6_shap_analysis",
}


def main():
    args = [x.lower() for x in sys.argv[1:] if x.lower() in STEPS]
    selected = args if args else ["1", "2", "3", "4", "5", "5b", "6"]

    t_all = time.time()
    for step_id in selected:
        mod_name = STEPS[step_id]
        t0 = time.time()
        print(f"Running {mod_name}...")
        mod = __import__(mod_name)
        mod.main()
        print(f"Finished {mod_name} ({time.time() - t0:.1f}s)")

    print(f"All selected steps finished ({time.time() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
